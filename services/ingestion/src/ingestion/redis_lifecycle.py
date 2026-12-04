"""Phase 6: Reader leases, safe generation cleanup, and PG-authoritative recovery (ADR-0006 Sections 8.4–8.7).

Implements:
- Multi-step reader pinning (`ACQUIRE_READ_GEN_LUA`, `RENEW_READ_GEN_LUA`, `RELEASE_READ_GEN_LUA`)
  using Redis server `TIME` and local monotonic deadlines (`5s` TTL, `1.5s` renew, `500ms` safety margin).
- Fenced conservative generation cleanup (`CLEANUP_GENERATION_LUA`) with explicit 12-key `KEYS[]`,
  `cleanup_lock:<g>` (`30s` NX PX), `10s` retirement grace period, expired-reader pruning, and
  atomic deletion of only `cleanup_lock:<g>` + 10 generation-owned keys when `ZCARD == 0`.
- Abandoned `ALLOCATED`/`BUILDING`/`VERIFYING` retirement (`RETIRE_ABANDONED_GENERATION_LUA`),
  dangling `ptr.active_gen` healing (`CLEAR_DANGLING_ACTIVE_PTR_LUA`), and idempotent
  PG-authoritative recovery (`recover_account_generation`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence
from uuid import UUID, uuid4

from sqlalchemy import Engine

from ingestion.locks import AccountLease, _release_compare_and_delete
from ingestion.redis_fencing import (
    DEFAULT_ACCOUNT_LOCK_TTL_MS,
    RedisFenceError,
    account_lock_key,
    account_ptr_key,
    account_tag,
    allocate_fencing_generation,
    fenced_account_lock,
    gen_meta_key,
    gen_pending_key,
    gen_pending_txns_key,
    install_fence,
)
from ingestion.redis_generations import (
    build_and_verify_generation,
    gen_feat_key,
    gen_readers_key,
    gen_vel_key,
    publish_generation,
)


READER_LEASE_TTL_MS = 5_000
READER_RENEW_INTERVAL_S = 1.5
READER_SAFETY_MARGIN_MS = 500
CLEANUP_GRACE_MS = 10_000
CLEANUP_LOCK_TTL_MS = 30_000


class ReaderLeaseError(Exception):
    """Raised when reader lease acquisition, validation, renewal, or release fails."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        self.code = code
        super().__init__(detail or f"Reader lease error: {code}")


class ReaderLeaseExpiredError(ReaderLeaseError):
    """Raised when a reader's local monotonic deadline or server lease has expired."""


def cleanup_lock_key(account_id: UUID | str, gen_id: str) -> str:
    """Return Cluster-safe key for the per-generation cleanup lock."""
    return f"af:{{{account_tag(account_id)}}}:cleanup_lock:{gen_id}"


# ============================================================================
# Validate-Before-Mutate Reader Lease Lua Scripts (ADR-0006 Section 8.6, 8.7)
# ============================================================================

ACQUIRE_READ_GEN_LUA: str = """
local ptr_key = KEYS[1]
local meta_key = KEYS[2]
local readers_key = KEYS[3]

local expected_gen_id = ARGV[1]
local reader_id = ARGV[2]
local ttl_ms = tonumber(ARGV[3])

if not expected_gen_id or expected_gen_id == '' or not reader_id or reader_id == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end
if not ttl_ms or ttl_ms <= 0 then
    return {'err', 'INVALID_TTL'}
end

if redis.call('EXISTS', ptr_key) ~= 1 or redis.call('TYPE', ptr_key).ok ~= 'hash' then
    return {'err', 'MISSING_OR_INVALID_PTR'}
end
local active_gen = redis.call('HGET', ptr_key, 'active_gen') or ''
if active_gen == '' or active_gen ~= expected_gen_id then
    return {'err', 'RETRY_PTR_CHANGED'}
end

if redis.call('EXISTS', meta_key) ~= 1 or redis.call('TYPE', meta_key).ok ~= 'hash' then
    return {'err', 'MISSING_META'}
end
if redis.call('HGET', meta_key, 'build_status') ~= 'ACTIVE' then
    return {'err', 'GENERATION_NOT_ACTIVE'}
end
if redis.call('EXISTS', readers_key) == 1 and redis.call('TYPE', readers_key).ok ~= 'zset' then
    return {'err', 'INVALID_READERS_KEY'}
end

local t = redis.call('TIME')
local srv_now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local expires_at_ms = srv_now_ms + ttl_ms

redis.call('ZADD', readers_key, expires_at_ms, reader_id)
return {'ok', expected_gen_id, tostring(expires_at_ms), tostring(srv_now_ms)}
"""

RENEW_READ_GEN_LUA: str = """
local ptr_key = KEYS[1]
local meta_key = KEYS[2]
local readers_key = KEYS[3]

local gen_id = ARGV[1]
local reader_id = ARGV[2]
local ttl_ms = tonumber(ARGV[3])
local grace_ms = tonumber(ARGV[4])

if not gen_id or gen_id == '' or not reader_id or reader_id == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end
if not ttl_ms or ttl_ms <= 0 or not grace_ms or grace_ms < 0 then
    return {'err', 'INVALID_TTL_OR_GRACE'}
end

if redis.call('EXISTS', meta_key) ~= 1 or redis.call('TYPE', meta_key).ok ~= 'hash' then
    return {'err', 'MISSING_META'}
end
if redis.call('EXISTS', readers_key) ~= 1 or redis.call('TYPE', readers_key).ok ~= 'zset' then
    return {'err', 'READER_LEASE_LOST'}
end

local t = redis.call('TIME')
local srv_now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

local cur_score = tonumber(redis.call('ZSCORE', readers_key, reader_id) or '')
if not cur_score or cur_score < srv_now_ms then
    return {'err', 'READER_LEASE_EXPIRED'}
end

local status = redis.call('HGET', meta_key, 'build_status') or ''
if status == 'ACTIVE' then
    -- Active generation: renewal allowed
elseif status == 'RETIRED' then
    local retired_at = tonumber(redis.call('HGET', meta_key, 'retired_at') or '')
    if not retired_at or (srv_now_ms - retired_at) >= grace_ms then
        return {'err', 'GENERATION_RETIRED_GRACE_EXPIRED'}
    end
else
    return {'err', 'INVALID_GENERATION_STATUS'}
end

local new_expires_ms = srv_now_ms + ttl_ms
redis.call('ZADD', readers_key, new_expires_ms, reader_id)
return {'ok', tostring(new_expires_ms), tostring(srv_now_ms)}
"""

RELEASE_READ_GEN_LUA: str = """
local readers_key = KEYS[3]
local gen_id = ARGV[1]
local reader_id = ARGV[2]

if not gen_id or gen_id == '' or not reader_id or reader_id == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end
if redis.call('EXISTS', readers_key) == 0 then
    return {'ok', '0'}
end
if redis.call('TYPE', readers_key).ok ~= 'zset' then
    return {'err', 'INVALID_READERS_KEY'}
end
local removed = redis.call('ZREM', readers_key, reader_id)
return {'ok', tostring(removed)}
"""


# ============================================================================
# Validate-Before-Mutate Cleanup & Recovery Lua Scripts (ADR-0006 §8.6, §8.7)
# ============================================================================

CLEANUP_GENERATION_LUA: str = """
local cleanup_lock = KEYS[1]
local ptr_key = KEYS[2]
local meta_key = KEYS[3]
local readers_key = KEYS[4]
-- KEYS[5..12]: feat, pending, pending_txns, vel:1m, vel:1h, vel:24h, vel:7d, vel:30d

local cleanup_token = ARGV[1]
local gen_id = ARGV[2]
local grace_ms = tonumber(ARGV[3])

if not cleanup_token or cleanup_token == '' or not gen_id or gen_id == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end
if not grace_ms or grace_ms < 0 then
    return {'err', 'INVALID_GRACE_MS'}
end

-- 1. Validate cleanup lock ownership
if redis.call('GET', cleanup_lock) ~= cleanup_token then
    return {'err', 'CLEANUP_LOCK_LOST'}
end

-- 2. Validate ptr does not point to gen_id
if redis.call('EXISTS', ptr_key) == 1 then
    if redis.call('TYPE', ptr_key).ok ~= 'hash' then
        return {'err', 'INVALID_PTR'}
    end
    local active_gen = redis.call('HGET', ptr_key, 'active_gen') or ''
    if active_gen == gen_id then
        return {'err', 'CANNOT_CLEANUP_ACTIVE_GEN'}
    end
end

-- 3. Validate meta lifecycle and retirement grace period
if redis.call('EXISTS', meta_key) ~= 1 or redis.call('TYPE', meta_key).ok ~= 'hash' then
    return {'err', 'MISSING_OR_INVALID_META'}
end
if redis.call('HGET', meta_key, 'generation_id') ~= gen_id then
    return {'err', 'GEN_ID_MISMATCH'}
end
if redis.call('HGET', meta_key, 'build_status') ~= 'RETIRED' then
    return {'err', 'GENERATION_NOT_RETIRED'}
end
local retired_at = tonumber(redis.call('HGET', meta_key, 'retired_at') or '')
if not retired_at then
    return {'err', 'MISSING_RETIRED_AT'}
end

local t = redis.call('TIME')
local srv_now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
if (srv_now_ms - retired_at) < grace_ms then
    return {'err', 'GRACE_PERIOD_NOT_ELAPSED'}
end

-- 4. Validate readers:<g> type and check for any live readers BEFORE mutating
if redis.call('EXISTS', readers_key) == 1 then
    if redis.call('TYPE', readers_key).ok ~= 'zset' then
        return {'err', 'INVALID_READERS_KEY'}
    end
    local live_count = redis.call('ZCOUNT', readers_key, tostring(srv_now_ms), '+inf')
    if live_count > 0 then
        return {'err', 'READERS_STILL_ACTIVE'}
    end
    redis.call('ZREMRANGEBYSCORE', readers_key, '-inf', '(' .. tostring(srv_now_ms))
    if redis.call('ZCARD', readers_key) ~= 0 then
        return {'err', 'READERS_STILL_ACTIVE'}
    end
end

-- 5. Atomically delete cleanup_lock:<g> + all 10 generation-owned keys (ptr/lock/seen untouched)
local deleted = redis.call(
    'DEL',
    cleanup_lock,
    KEYS[3], KEYS[4], KEYS[5], KEYS[6], KEYS[7],
    KEYS[8], KEYS[9], KEYS[10], KEYS[11], KEYS[12]
)
return {'ok', tostring(deleted)}
"""

RETIRE_ABANDONED_GENERATION_LUA: str = """
local lock_key = KEYS[1]
local ptr_key = KEYS[2]
local meta_key = KEYS[3]
local readers_key = KEYS[4]

local lock_token = ARGV[1]
local expected_fencing_gen = tonumber(ARGV[2])
local gen_id = ARGV[3]
local reason = ARGV[4]

if not lock_token or lock_token == '' or not gen_id or gen_id == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end
if not expected_fencing_gen or expected_fencing_gen <= 0 then
    return {'err', 'INVALID_FENCING_GEN'}
end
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
if (redis.call('HGET', ptr_key, 'active_gen') or '') == gen_id then
    return {'err', 'CANNOT_RETIRE_ACTIVE_GEN'}
end
if redis.call('EXISTS', meta_key) ~= 1 or redis.call('TYPE', meta_key).ok ~= 'hash' then
    return {'err', 'MISSING_META'}
end
if redis.call('HGET', meta_key, 'generation_id') ~= gen_id then
    return {'err', 'GEN_ID_MISMATCH'}
end

local status = redis.call('HGET', meta_key, 'build_status') or ''
if status == 'RETIRED' then
    return {'ok', 'ALREADY_RETIRED'}
end

local src_fence = tonumber(redis.call('HGET', meta_key, 'source_fencing_gen') or '')
local owner = redis.call('HGET', meta_key, 'owner_token') or ''
if not src_fence or (src_fence >= expected_fencing_gen and owner == lock_token) then
    return {'err', 'GENERATION_OWNED_BY_CURRENT_WORKER'}
end

if status == 'ACTIVE' then
    -- Only allow retiring an unreferenced ACTIVE generation from a stale fence when zero readers exist
    if src_fence >= expected_fencing_gen then
        return {'err', 'CANNOT_RETIRE_ACTIVE_GEN'}
    end
    if redis.call('EXISTS', readers_key) == 1 then
        if redis.call('TYPE', readers_key).ok ~= 'zset' then
            return {'err', 'INVALID_READERS_KEY'}
        end
        if redis.call('ZCARD', readers_key) ~= 0 then
            return {'err', 'READERS_STILL_ACTIVE'}
        end
    end
elseif status ~= 'ALLOCATED' and status ~= 'BUILDING' and status ~= 'VERIFYING' and status ~= 'READY' then
    return {'err', 'INVALID_GENERATION_STATUS'}
end

local t = redis.call('TIME')
local srv_now_ms = tostring(tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000))
redis.call(
    'HSET', meta_key,
    'build_status', 'RETIRED',
    'retired_at', srv_now_ms,
    'failure_reason', reason ~= '' and reason or 'abandoned_recovery'
)
return {'ok', 'RETIRED'}
"""

CLEAR_DANGLING_ACTIVE_PTR_LUA: str = """
local lock_key = KEYS[1]
local ptr_key = KEYS[2]
local old_meta_key = KEYS[3]

local lock_token = ARGV[1]
local expected_fencing_gen = tonumber(ARGV[2])
local expected_prior_gen = ARGV[3]

if not lock_token or lock_token == '' or not expected_prior_gen or expected_prior_gen == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end
if not expected_fencing_gen or expected_fencing_gen <= 0 then
    return {'err', 'INVALID_FENCING_GEN'}
end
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
if (redis.call('HGET', ptr_key, 'active_gen') or '') ~= expected_prior_gen then
    return {'err', 'PTR_ACTIVE_GEN_MISMATCH'}
end
if redis.call('EXISTS', old_meta_key) == 1 and redis.call('TYPE', old_meta_key).ok == 'hash' then
    return {'err', 'OLD_META_STILL_EXISTS'}
end

redis.call('HSET', ptr_key, 'active_gen', '')
return {'ok', expected_prior_gen}
"""


def _decode_lua_pair(res: Any, op_name: str) -> tuple[str, list[str]]:
    if not isinstance(res, (list, tuple)) or len(res) < 2:
        raise RedisFenceError("MALFORMED_LUA_RESPONSE", f"Unexpected {op_name} response: {res!r}")
    parts = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in res]
    return parts[0], parts[1:]


@dataclass
class ReaderLease:
    """Renewable multi-step reader lease anchored to local monotonic time and Redis server TIME."""

    redis_client: Any
    account_id: UUID
    generation_id: str
    reader_id: str
    ttl_ms: int
    local_deadline_ms: int
    server_expires_at_ms: int
    grace_ms: int = CLEANUP_GRACE_MS
    _released: bool = False
    _tainted: bool = False

    def assert_valid(self, safety_margin_ms: int = READER_SAFETY_MARGIN_MS) -> None:
        """Validate local monotonic deadline before any generation-dependent read."""
        if self._released:
            raise ReaderLeaseExpiredError("READER_RELEASED", f"Reader {self.reader_id} already released")
        if self._tainted:
            raise ReaderLeaseExpiredError("READER_TAINTED", f"Reader {self.reader_id} lease tainted")
        now_mono_ms = int(time.monotonic() * 1000)
        if now_mono_ms >= self.local_deadline_ms - safety_margin_ms:
            self._tainted = True
            raise ReaderLeaseExpiredError(
                "LOCAL_DEADLINE_EXPIRED",
                f"Reader {self.reader_id} local deadline expired (now={now_mono_ms}, deadline={self.local_deadline_ms})",
            )

    def renew(self) -> int:
        """Renew the reader lease in Redis using server TIME and advance local monotonic deadline."""
        if self._released:
            raise ReaderLeaseExpiredError("READER_RELEASED", f"Reader {self.reader_id} already released")
        if self._tainted:
            raise ReaderLeaseExpiredError("READER_TAINTED", f"Reader {self.reader_id} lease tainted")

        mono_start_ms = int(time.monotonic() * 1000)
        res = self.redis_client.eval(
            RENEW_READ_GEN_LUA,
            3,
            account_ptr_key(self.account_id),
            gen_meta_key(self.account_id, self.generation_id),
            gen_readers_key(self.account_id, self.generation_id),
            self.generation_id,
            self.reader_id,
            str(self.ttl_ms),
            str(self.grace_ms),
        )
        status, payload = _decode_lua_pair(res, "RENEW_READ_GEN")
        if status != "ok":
            self._tainted = True
            raise ReaderLeaseExpiredError(payload[0], f"Reader renewal rejected: {payload[0]}")

        self.server_expires_at_ms = int(payload[0])
        self.local_deadline_ms = mono_start_ms + self.ttl_ms
        return self.server_expires_at_ms

    def release(self) -> bool:
        """Idempotently remove this reader's pin from readers:<g>."""
        if self._released:
            return False
        res = self.redis_client.eval(
            RELEASE_READ_GEN_LUA,
            3,
            account_ptr_key(self.account_id),
            gen_meta_key(self.account_id, self.generation_id),
            gen_readers_key(self.account_id, self.generation_id),
            self.generation_id,
            self.reader_id,
        )
        status, payload = _decode_lua_pair(res, "RELEASE_READ_GEN")
        if status != "ok":
            raise ReaderLeaseError(payload[0])
        self._released = True
        return int(payload[0]) > 0


@dataclass(frozen=True)
class CleanupResult:
    """Result of fenced CLEANUP_GENERATION execution."""

    account_id: UUID
    generation_id: str
    deleted_keys_count: int


@dataclass(frozen=True)
class RecoveryResult:
    """Result of PG-authoritative account generation recovery."""

    account_id: UUID
    fencing_gen: int
    generation_id: str
    retired_prior_gen: str | None
    retired_abandoned_gens: tuple[str, ...]
    checkpoint_seq: int
    canonical_digest: str


def acquire_read_gen(
    r: Any,
    account_id: UUID,
    *,
    reader_id: str | None = None,
    ttl_ms: int = READER_LEASE_TTL_MS,
    grace_ms: int = CLEANUP_GRACE_MS,
    max_retries: int = 5,
) -> ReaderLease:
    """Atomically pin the current ACTIVE generation in readers:<g> using Redis server TIME."""
    if reader_id is not None and (not isinstance(reader_id, str) or not reader_id or reader_id.strip() != reader_id):
        raise ValueError(f"Invalid reader_id: {reader_id!r}")
    if ttl_ms <= 0:
        raise ValueError(f"ttl_ms must be > 0, got {ttl_ms}")
    rid = reader_id or f"r-{uuid4().hex[:12]}"
    ptr_k = account_ptr_key(account_id)

    for _ in range(max_retries):
        active_gen_raw = r.hget(ptr_k, "active_gen")
        if not active_gen_raw:
            raise ReaderLeaseError("NO_ACTIVE_GENERATION", f"No active generation for account {account_id}")
        active_gen = active_gen_raw.decode("utf-8") if isinstance(active_gen_raw, bytes) else str(active_gen_raw)
        mono_start_ms = int(time.monotonic() * 1000)
        res = r.eval(
            ACQUIRE_READ_GEN_LUA,
            3,
            ptr_k,
            gen_meta_key(account_id, active_gen),
            gen_readers_key(account_id, active_gen),
            active_gen,
            rid,
            str(ttl_ms),
        )
        status, payload = _decode_lua_pair(res, "ACQUIRE_READ_GEN")
        if status == "ok":
            return ReaderLease(
                redis_client=r,
                account_id=account_id,
                generation_id=payload[0],
                reader_id=rid,
                ttl_ms=ttl_ms,
                local_deadline_ms=mono_start_ms + ttl_ms,
                server_expires_at_ms=int(payload[1]),
                grace_ms=grace_ms,
            )
        if payload[0] == "RETRY_PTR_CHANGED":
            continue
        raise ReaderLeaseError(payload[0], f"ACQUIRE_READ_GEN failed: {payload[0]}")

    raise ReaderLeaseError("RETRY_EXHAUSTED", f"Active generation swapped repeatedly for account {account_id}")


def cleanup_generation(
    r: Any,
    account_id: UUID,
    gen_id: str,
    *,
    grace_ms: int = CLEANUP_GRACE_MS,
    lock_ttl_ms: int = CLEANUP_LOCK_TTL_MS,
) -> CleanupResult:
    """Safely delete a RETIRED generation after grace expiry when ZCARD(readers:<g>) == 0."""
    if not gen_id or gen_id.strip() != gen_id:
        raise ValueError(f"Invalid gen_id: {gen_id!r}")
    c_lock_k = cleanup_lock_key(account_id, gen_id)
    c_token = f"cln-{uuid4().hex}"
    acquired = r.set(c_lock_k, c_token, nx=True, px=lock_ttl_ms)
    if not acquired:
        raise RedisFenceError("CLEANUP_LOCK_CONTENDED", f"cleanup_lock held for {account_id}/{gen_id}")

    deleted_lock_in_lua = False
    try:
        res = r.eval(
            CLEANUP_GENERATION_LUA,
            12,
            c_lock_k,
            account_ptr_key(account_id),
            gen_meta_key(account_id, gen_id),
            gen_readers_key(account_id, gen_id),
            gen_feat_key(account_id, gen_id),
            gen_pending_key(account_id, gen_id),
            gen_pending_txns_key(account_id, gen_id),
            *(gen_vel_key(account_id, gen_id, w) for w in ("1m", "1h", "24h", "7d", "30d")),
            c_token,
            gen_id,
            str(grace_ms),
        )
        status, payload = _decode_lua_pair(res, "CLEANUP_GENERATION")
        if status != "ok":
            raise RedisFenceError(payload[0], f"CLEANUP_GENERATION rejected: {payload[0]}")
        deleted_lock_in_lua = True
        return CleanupResult(account_id=account_id, generation_id=gen_id, deleted_keys_count=int(payload[0]))
    finally:
        if not deleted_lock_in_lua:
            _release_compare_and_delete(r, c_lock_k, c_token)


def retire_abandoned_generation(
    r: Any,
    *,
    account_id: UUID,
    lease: AccountLease,
    fencing_gen: int,
    gen_id: str,
    reason: str = "abandoned_recovery",
) -> str:
    """Fenced transition of an abandoned ALLOCATED/BUILDING/VERIFYING/READY generation to RETIRED."""
    lease.assert_held()
    res = r.eval(
        RETIRE_ABANDONED_GENERATION_LUA,
        4,
        account_lock_key(account_id),
        account_ptr_key(account_id),
        gen_meta_key(account_id, gen_id),
        gen_readers_key(account_id, gen_id),
        lease.token,
        str(fencing_gen),
        gen_id,
        reason,
    )
    status, payload = _decode_lua_pair(res, "RETIRE_ABANDONED_GENERATION")
    if status != "ok":
        raise RedisFenceError(payload[0], f"RETIRE_ABANDONED_GENERATION rejected: {payload[0]}")
    return payload[0]


def recover_account_generation(
    engine: Engine,
    r: Any,
    account_id: UUID,
    *,
    lock_ttl_ms: int = DEFAULT_ACCOUNT_LOCK_TTL_MS,
    abandoned_gen_ids: Sequence[str] = (),
) -> RecoveryResult:
    """Idempotently recover an account's active Redis generation from authoritative PostgreSQL state."""
    with fenced_account_lock(r, account_id, ttl_ms=lock_ttl_ms) as lease:
        fencing_gen = allocate_fencing_generation(engine, account_id)
        install_fence(r, account_id, lock_token=lease.token, fencing_gen=fencing_gen)

        ptr_k = account_ptr_key(account_id)
        raw_prior = r.hget(ptr_k, "active_gen")
        prior_gen = (
            raw_prior.decode("utf-8") if isinstance(raw_prior, bytes) else (str(raw_prior) if raw_prior else "")
        )

        # Heal dangling ptr.active_gen if its meta hash was evicted/missing
        if prior_gen:
            old_meta_k = gen_meta_key(account_id, prior_gen)
            if r.exists(old_meta_k) != 1 or r.type(old_meta_k) != "hash":
                res = r.eval(
                    CLEAR_DANGLING_ACTIVE_PTR_LUA,
                    3,
                    account_lock_key(account_id),
                    ptr_k,
                    old_meta_k,
                    lease.token,
                    str(fencing_gen),
                    prior_gen,
                )
                status, payload = _decode_lua_pair(res, "CLEAR_DANGLING_ACTIVE_PTR")
                if status != "ok":
                    raise RedisFenceError(payload[0], f"Failed to clear dangling active_gen: {payload[0]}")
                prior_gen = ""

        retired_abandoned: list[str] = []
        for ab_gid in abandoned_gen_ids:
            if ab_gid and ab_gid != prior_gen:
                retire_abandoned_generation(
                    r,
                    account_id=account_id,
                    lease=lease,
                    fencing_gen=fencing_gen,
                    gen_id=ab_gid,
                    reason="abandoned_recovery",
                )
                retired_abandoned.append(ab_gid)

        build_res = build_and_verify_generation(
            engine,
            r,
            account_id=account_id,
            lease=lease,
            fencing_gen=fencing_gen,
        )
        pub_res = publish_generation(
            r,
            account_id=account_id,
            lease=lease,
            build_result=build_res,
            expected_prior_gen=prior_gen,
        )

    return RecoveryResult(
        account_id=account_id,
        fencing_gen=fencing_gen,
        generation_id=pub_res.generation_id,
        retired_prior_gen=pub_res.retired_generation_id,
        retired_abandoned_gens=tuple(retired_abandoned),
        checkpoint_seq=pub_res.checkpoint_seq,
        canonical_digest=pub_res.canonical_digest,
    )
