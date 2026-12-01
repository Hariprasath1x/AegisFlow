"""Phase 4: Redis fencing, Cluster-safe hash-tagged keys, and STAGE_PENDING projection (ADR-0006 Sections 8.3–8.4, 8.7).

Preserves PostgreSQL as durable truth and implements:
- Hash-tagged `{acct:<canonical_account_id>}` key layout and CRC16 slot helper
- Fenced per-account Redis lock (`af:{acct:<id>}:lock`, 30s TTL, 10s renewal, compare-and-delete)
- Monotonic PG fencing_generation allocation + `INSTALL_FENCE` Lua
- Validate-before-mutate `STAGE_PENDING` Lua (`seen:<txn_id>` 8d EX, `gen:<g>:pending`, `gen:<g>:pending_txns`)
- Advisory `PENDING_PROJECTION -> STAGED_PENDING` PG ack and PG-authoritative reconciliation
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence
from uuid import UUID
from uuid import uuid4

from sqlalchemy import Engine, text

from ingestion.commit_groups import mark_ledger_staged_pending
from ingestion.locks import (
    AccountLease,
    AccountLockLostError,
    AccountLockTimeout,
    _release_compare_and_delete,
)


DEFAULT_ACCOUNT_LOCK_TTL_MS = 30_000
DEFAULT_ACCOUNT_LOCK_RENEW_S = 10.0
SEEN_TXN_TTL_S = 8 * 86_400
DEFAULT_MAX_PENDING_GROUP = 10_000


class RedisFenceError(Exception):
    """Raised when a Redis fenced Lua operation fails precondition or fence validation."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        self.code = code
        super().__init__(detail or f"Redis fence rejected operation: {code}")


@dataclass(frozen=True)
class StagePendingResult:
    """Result of staging a PG-committed PENDING_PROJECTION transaction into Redis."""

    status: str  # "staged" | "duplicate"
    txn_id: UUID
    gen_id: str
    advisory_ack_updated: int = 0


def _canon_acct(account_id: UUID | str) -> str:
    return str(account_id).lower()


def account_tag(account_id: UUID | str) -> str:
    return f"acct:{_canon_acct(account_id)}"


def account_lock_key(account_id: UUID | str) -> str:
    return f"af:{{{account_tag(account_id)}}}:lock"


def account_ptr_key(account_id: UUID | str) -> str:
    return f"af:{{{account_tag(account_id)}}}:ptr"


def seen_txn_key(account_id: UUID | str, txn_id: UUID | str) -> str:
    return f"af:{{{account_tag(account_id)}}}:seen:{str(txn_id).lower()}"


def gen_meta_key(account_id: UUID | str, gen_id: str) -> str:
    return f"af:{{{account_tag(account_id)}}}:gen:{gen_id}:meta"


def gen_pending_key(account_id: UUID | str, gen_id: str) -> str:
    return f"af:{{{account_tag(account_id)}}}:gen:{gen_id}:pending"


def gen_pending_txns_key(account_id: UUID | str, gen_id: str) -> str:
    return f"af:{{{account_tag(account_id)}}}:gen:{gen_id}:pending_txns"


def redis_hash_slot(key: str) -> int:
    """Compute the Redis Cluster hash slot (CRC16-CCITT mod 16384) for key."""
    s = key.find("{")
    if s != -1:
        e = key.find("}", s + 1)
        if e != -1 and e != s + 1:
            key = key[s + 1 : e]
    crc = 0
    for byte in key.encode("utf-8"):
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc % 16384


# ============================================================================
# Validate-Before-Mutate Redis Lua Scripts (ADR-0006 Section 8.7)
# ============================================================================

INSTALL_FENCE_LUA: str = """
local lock_key = KEYS[1]
local ptr_key = KEYS[2]

local lock_token = ARGV[1]
local new_gen = tonumber(ARGV[2])

if not lock_token or lock_token == '' then
    return {'err', 'INVALID_LOCK_TOKEN'}
end
if not new_gen or new_gen <= 0 then
    return {'err', 'INVALID_FENCING_GEN'}
end

if redis.call('GET', lock_key) ~= lock_token then
    return {'err', 'LOCK_LOST'}
end

if redis.call('EXISTS', ptr_key) == 1 then
    local ptype = redis.call('TYPE', ptr_key).ok
    if ptype ~= 'hash' then
        return {'err', 'INVALID_PTR_TYPE'}
    end
    local cur_raw = redis.call('HGET', ptr_key, 'fencing_gen')
    if cur_raw then
        local cur_gen = tonumber(cur_raw)
        if not cur_gen then
            return {'err', 'CORRUPT_FENCING_GEN'}
        end
        if new_gen <= cur_gen then
            return {'err', 'STALE_FENCING_GEN'}
        end
    end
end

redis.call('HSET', ptr_key, 'fencing_gen', tostring(new_gen), 'owner_token', lock_token)
return {'ok', tostring(new_gen)}
"""


STAGE_PENDING_LUA: str = """
local lock_key = KEYS[1]
local ptr_key = KEYS[2]
local seen_key = KEYS[3]
local meta_key = KEYS[4]
local pending_key = KEYS[5]
local pending_txns_key = KEYS[6]

local lock_token = ARGV[1]
local expected_fencing_gen = tonumber(ARGV[2])
local gen_id = ARGV[3]
local txn_id = ARGV[4]
local payload = ARGV[5]
local seen_ttl_s = tonumber(ARGV[6])
local max_pending_group = tonumber(ARGV[7])

-- 1. Validate all arguments before any key access or write
if not lock_token or lock_token == '' then
    return {'err', 'INVALID_LOCK_TOKEN'}
end
if not expected_fencing_gen or expected_fencing_gen <= 0 then
    return {'err', 'INVALID_FENCING_GEN'}
end
if not gen_id or gen_id == '' or not txn_id or txn_id == '' or not payload or payload == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end
if not seen_ttl_s or seen_ttl_s <= 0 or not max_pending_group or max_pending_group <= 0 then
    return {'err', 'INVALID_BOUNDS'}
end

-- 2. Lock-token & ptr validation
if redis.call('GET', lock_key) ~= lock_token then
    return {'err', 'LOCK_LOST'}
end
if redis.call('EXISTS', ptr_key) ~= 1 or redis.call('TYPE', ptr_key).ok ~= 'hash' then
    return {'err', 'MISSING_OR_INVALID_PTR'}
end
local ptr_fencing = tonumber(redis.call('HGET', ptr_key, 'fencing_gen') or '')
if not ptr_fencing or ptr_fencing ~= expected_fencing_gen then
    return {'err', 'STALE_FENCING_GEN'}
end
if redis.call('HGET', ptr_key, 'active_gen') ~= gen_id then
    return {'err', 'INACTIVE_GENERATION'}
end

-- 3. Generation metadata & key-type validation
if redis.call('EXISTS', meta_key) ~= 1 or redis.call('TYPE', meta_key).ok ~= 'hash' then
    return {'err', 'MISSING_OR_INVALID_META'}
end
if redis.call('HGET', meta_key, 'build_status') ~= 'ACTIVE' then
    return {'err', 'GENERATION_NOT_ACTIVE'}
end
if redis.call('EXISTS', pending_key) == 1 and redis.call('TYPE', pending_key).ok ~= 'hash' then
    return {'err', 'INVALID_PENDING_TYPE'}
end
if redis.call('EXISTS', pending_txns_key) == 1 and redis.call('TYPE', pending_txns_key).ok ~= 'set' then
    return {'err', 'INVALID_PENDING_TXNS_TYPE'}
end

-- 4. Idempotency / deduplication check before mutation
if redis.call('SISMEMBER', pending_txns_key, txn_id) == 1 or redis.call('EXISTS', seen_key) == 1 then
    return {'dup', txn_id}
end
if redis.call('SCARD', pending_txns_key) >= max_pending_group then
    return {'err', 'MAX_PENDING_EXCEEDED'}
end

-- 5. Ordered mutations (advisory pending structures, then seen TTL)
redis.call('HSET', pending_key, txn_id, payload)
redis.call('SADD', pending_txns_key, txn_id)
redis.call('SET', seen_key, '1', 'EX', seen_ttl_s)
return {'ok', txn_id}
"""


@contextmanager
def fenced_account_lock(
    r: Any,
    account_id: UUID | str,
    *,
    ttl_ms: int = DEFAULT_ACCOUNT_LOCK_TTL_MS,
    wait_timeout_s: float = 3.0,
    poll_interval_s: float = 0.01,
    auto_renew: bool = True,
    renew_interval_s: float = DEFAULT_ACCOUNT_LOCK_RENEW_S,
    on_lease_lost: Callable[[], None] | None = None,
) -> Iterator[AccountLease]:
    """Acquire and renew `af:{acct:<id>}:lock` with compare-and-delete release (ADR-0006 Section 8.4)."""
    lock_key = account_lock_key(account_id)
    token = uuid4().hex
    deadline = time.monotonic() + max(0.0, wait_timeout_s)

    while True:
        acquired = r.set(lock_key, token, nx=True, px=ttl_ms)
        if acquired:
            break
        if time.monotonic() >= deadline:
            raise AccountLockTimeout(f"Timed out after {wait_timeout_s:.2f}s waiting for {lock_key}")
        time.sleep(poll_interval_s)

    lease = AccountLease(redis_client=r, key=lock_key, token=token, ttl_ms=ttl_ms)
    stop_event = threading.Event()
    renew_thread: threading.Thread | None = None

    if auto_renew and ttl_ms > 0:
        interval = renew_interval_s if renew_interval_s > 0 else max(0.01, (ttl_ms / 1000.0) / 3.0)

        def _heartbeat() -> None:
            while not stop_event.wait(interval):
                if not lease.renew():
                    if on_lease_lost is not None:
                        on_lease_lost()
                    break

        renew_thread = threading.Thread(
            target=_heartbeat,
            name=f"af-lock-renew-{_canon_acct(account_id)}",
            daemon=True,
        )
        renew_thread.start()

    try:
        yield lease
    finally:
        stop_event.set()
        if renew_thread is not None:
            renew_thread.join(timeout=1.0)
        _release_compare_and_delete(r, lock_key, token)


def allocate_fencing_generation(engine: Engine, account_id: UUID) -> int:
    """Atomically increment and return PostgreSQL account_behavioral_state.fencing_generation."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO account_behavioral_state (account_id) "
                "VALUES (:account_id) ON CONFLICT (account_id) DO NOTHING;"
            ),
            {"account_id": account_id},
        )
        new_gen = conn.execute(
            text(
                "UPDATE account_behavioral_state "
                "SET fencing_generation = fencing_generation + 1, updated_at = NOW() "
                "WHERE account_id = :account_id "
                "RETURNING fencing_generation;"
            ),
            {"account_id": account_id},
        ).scalar_one()
        return int(new_gen)


def install_fence(
    r: Any,
    account_id: UUID | str,
    *,
    lock_token: str,
    fencing_gen: int,
) -> int:
    """Execute INSTALL_FENCE_LUA to record (fencing_gen, owner_token) in af:{acct:<id>}:ptr."""
    res = r.eval(
        INSTALL_FENCE_LUA,
        2,
        account_lock_key(account_id),
        account_ptr_key(account_id),
        lock_token,
        str(fencing_gen),
    )
    if not isinstance(res, (list, tuple)) or len(res) < 2:
        raise RedisFenceError("MALFORMED_LUA_RESPONSE", f"Unexpected INSTALL_FENCE response: {res!r}")
    status = res[0].decode() if isinstance(res[0], bytes) else str(res[0])
    payload = res[1].decode() if isinstance(res[1], bytes) else str(res[1])
    if status != "ok":
        raise RedisFenceError(payload)
    return int(payload)


def stage_pending_to_redis(
    r: Any,
    *,
    account_id: UUID | str,
    lock_token: str,
    fencing_gen: int,
    gen_id: str,
    txn_id: UUID | str,
    occurred_at_us: int,
    admission_seq: int,
    amount_minor: int,
    seen_ttl_s: int = SEEN_TXN_TTL_S,
    max_pending_group: int = DEFAULT_MAX_PENDING_GROUP,
) -> str:
    """Execute STAGE_PENDING_LUA; returns 'ok' or 'dup' or raises RedisFenceError."""
    txn_str = str(txn_id).lower()
    canonical_payload = json.dumps(
        {
            "txn_id": txn_str,
            "occurred_at_us": occurred_at_us,
            "admission_seq": admission_seq,
            "amount_minor": amount_minor,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    res = r.eval(
        STAGE_PENDING_LUA,
        6,
        account_lock_key(account_id),
        account_ptr_key(account_id),
        seen_txn_key(account_id, txn_str),
        gen_meta_key(account_id, gen_id),
        gen_pending_key(account_id, gen_id),
        gen_pending_txns_key(account_id, gen_id),
        lock_token,
        str(fencing_gen),
        gen_id,
        txn_str,
        canonical_payload,
        str(seen_ttl_s),
        str(max_pending_group),
    )
    if not isinstance(res, (list, tuple)) or len(res) < 2:
        raise RedisFenceError("MALFORMED_LUA_RESPONSE", f"Unexpected STAGE_PENDING response: {res!r}")
    status = res[0].decode() if isinstance(res[0], bytes) else str(res[0])
    code = res[1].decode() if isinstance(res[1], bytes) else str(res[1])
    if status == "err":
        raise RedisFenceError(code)
    return status


def stage_pending_with_advisory_ack(
    engine: Engine,
    r: Any,
    *,
    account_id: UUID,
    lease: AccountLease,
    fencing_gen: int,
    gen_id: str,
    txn_id: UUID,
    occurred_at_us: int,
    admission_seq: int,
    amount_minor: int,
    ack_fn: Callable[[Engine, UUID, Sequence[UUID]], int] = mark_ledger_staged_pending,
) -> StagePendingResult:
    """Stage a PG-committed PENDING_PROJECTION txn into Redis and issue advisory STAGED_PENDING ack."""
    lease.assert_held()
    lua_status = stage_pending_to_redis(
        r,
        account_id=account_id,
        lock_token=lease.token,
        fencing_gen=fencing_gen,
        gen_id=gen_id,
        txn_id=txn_id,
        occurred_at_us=occurred_at_us,
        admission_seq=admission_seq,
        amount_minor=amount_minor,
    )
    lease.assert_held()
    updated = ack_fn(engine, account_id, [txn_id])
    return StagePendingResult(
        status="staged" if lua_status == "ok" else "duplicate",
        txn_id=txn_id,
        gen_id=gen_id,
        advisory_ack_updated=updated,
    )


def reconcile_pending_projections(
    engine: Engine,
    r: Any,
    *,
    account_id: UUID,
    lease: AccountLease,
    fencing_gen: int,
    gen_id: str,
) -> list[StagePendingResult]:
    """Reconcile PG PENDING_PROJECTION / STAGED_PENDING rows into Redis active generation."""
    lease.assert_held()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT txn_id, occurred_at, admission_seq, amount_minor "
                "FROM behavioral_projection_ledger "
                "WHERE account_id = :account_id "
                "  AND projection_status IN ('PENDING_PROJECTION', 'STAGED_PENDING') "
                "ORDER BY occurred_at ASC, admission_seq ASC, txn_id ASC;"
            ),
            {"account_id": account_id},
        ).mappings().all()

    results: list[StagePendingResult] = []
    for row in rows:
        ts = row["occurred_at"]
        ts_us = int(ts.timestamp() * 1_000_000)
        res = stage_pending_with_advisory_ack(
            engine,
            r,
            account_id=account_id,
            lease=lease,
            fencing_gen=fencing_gen,
            gen_id=gen_id,
            txn_id=row["txn_id"],
            occurred_at_us=ts_us,
            admission_seq=int(row["admission_seq"]),
            amount_minor=int(row["amount_minor"]),
        )
        results.append(res)
    return results
