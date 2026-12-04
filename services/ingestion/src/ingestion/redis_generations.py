"""Phase 5: Generation materialization, 9-key canonical digest verification, and atomic publication (ADR-0006 Sections 8.4–8.5, 8.7).

Preserves PostgreSQL as authoritative source of truth and implements:
- Generation-scoped key builders (`feat`, `vel:1m/1h/24h/7d/30d`, `readers:<g>`)
- Exact integer epoch-microsecond conversion (`timedelta` arithmetic, no float timestamp multiplication)
- Byte-level 9-key SHA-256 `canonical_digest` (UTF-8, uint32 big-endian length-prefixed JSON, -0.0 -> 0.0)
- PG-authoritative materialization (`ALLOCATED -> BUILDING -> VERIFYING -> READY`)
- Validate-before-mutate `PUBLISH_GENERATION_LUA` (`READY -> ACTIVE`, prior gen -> `RETIRED` via Redis server `TIME`)
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence
from uuid import UUID, uuid4

from sqlalchemy import Engine, text

from ingestion.locks import AccountLease
from ingestion.redis_fencing import (
    SEEN_TXN_TTL_S,
    RedisFenceError,
    _canon_acct,
    account_lock_key,
    account_ptr_key,
    account_tag,
    gen_meta_key,
    gen_pending_key,
    gen_pending_txns_key,
)


FEAT_TTL_S = 31 * 86_400
VEL_WINDOWS_S: dict[str, int] = {
    "1m": 60,
    "1h": 3_600,
    "24h": 86_400,
    "7d": 604_800,
    "30d": 2_592_000,
}
VEL_TTLS_S: dict[str, int] = {
    "1m": SEEN_TXN_TTL_S,
    "1h": SEEN_TXN_TTL_S,
    "24h": SEEN_TXN_TTL_S,
    "7d": SEEN_TXN_TTL_S,
    "30d": FEAT_TTL_S,
}
MATERIALIZE_BATCH_SIZE = 500
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class GenerationVerificationError(Exception):
    """Raised when a generation fails count, type, readers, checkpoint, or digest verification."""


@dataclass(frozen=True)
class GenerationBuildResult:
    """Result of building and verifying a Redis generation from PostgreSQL."""

    account_id: UUID
    generation_id: str
    source_checkpoint_seq: int
    source_fencing_gen: int
    canonical_digest: str
    expected_pending_count: int
    expected_zset_counts: dict[str, int]
    build_status: str  # "READY"


@dataclass(frozen=True)
class GenerationPublishResult:
    """Result of atomically publishing a READY generation to ACTIVE."""

    account_id: UUID
    generation_id: str
    retired_generation_id: str | None
    checkpoint_seq: int
    fencing_gen: int
    canonical_digest: str


def gen_feat_key(account_id: UUID | str, gen_id: str) -> str:
    return f"af:{{{account_tag(account_id)}}}:gen:{gen_id}:feat"


def gen_vel_key(account_id: UUID | str, gen_id: str, window: str) -> str:
    if window not in VEL_WINDOWS_S:
        raise ValueError(f"Unsupported velocity window: {window!r}")
    return f"af:{{{account_tag(account_id)}}}:gen:{gen_id}:vel:{window}"


def gen_readers_key(account_id: UUID | str, gen_id: str) -> str:
    return f"af:{{{account_tag(account_id)}}}:readers:{gen_id}"


def gen_key_family(account_id: UUID | str, gen_id: str) -> str:
    return f"af:{{{account_tag(account_id)}}}:gen:{gen_id}"


def datetime_to_epoch_us(ts: datetime) -> int:
    """Exact integer conversion from timezone-aware datetime to UTC epoch microseconds."""
    ts_utc = ts.astimezone(timezone.utc) if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
    return (ts_utc - _UTC_EPOCH) // timedelta(microseconds=1)


def _norm_float(val: float) -> float:
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float value is forbidden in canonical digest: {val!r}")
    return 0.0 if val == 0.0 else float(val)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_canonical_digest(
    *,
    account_id: UUID | str,
    generation_id: str,
    source_checkpoint_seq: int,
    source_fencing_gen: int,
    committed_ts_us: int | None,
    w_count: int,
    w_mean_minor: float,
    w_m2_minor: float,
    max_amt_minor: int,
    pending_items: Sequence[dict[str, Any]],
    pending_txns: Sequence[str],
    vel_items: dict[str, Sequence[dict[str, Any]]],
) -> str:
    """Compute ADR-0006 9-key SHA-256 canonical_digest (UTF-8, uint32 BE length-prefixed JSON)."""
    if source_checkpoint_seq == 0 and committed_ts_us is not None:
        raise ValueError("committed_ts_us must be None when source_checkpoint_seq == 0")

    sorted_pending = sorted(
        (
            {
                "txn_id": str(item["txn_id"]).lower(),
                "occurred_at_us": int(item["occurred_at_us"]),
                "admission_seq": int(item["admission_seq"]),
                "amount_minor": int(item["amount_minor"]),
            }
            for item in pending_items
        ),
        key=lambda x: (x["occurred_at_us"], x["admission_seq"], x["txn_id"]),
    )
    sorted_pending_txns = sorted(str(t).lower() for t in pending_txns)

    components: list[Any] = [
        # 1. meta immutable identity
        {
            "account_id": _canon_acct(account_id),
            "expected_key_family": gen_key_family(account_id, generation_id),
            "generation_id": generation_id,
            "source_checkpoint_seq": int(source_checkpoint_seq),
            "source_fencing_gen": int(source_fencing_gen),
        },
        # 2. feat
        {
            "checkpoint_seq": int(source_checkpoint_seq),
            "committed_ts_us": committed_ts_us,
            "max_amt_minor": int(max_amt_minor),
            "w_count": int(w_count),
            "w_m2_minor": f"{_norm_float(w_m2_minor):.17g}",
            "w_mean_minor": f"{_norm_float(w_mean_minor):.17g}",
        },
        # 3. pending
        sorted_pending,
        # 4. pending_txns
        sorted_pending_txns,
    ]

    # 5–9. vel:1m, vel:1h, vel:24h, vel:7d, vel:30d
    for win in ("1m", "1h", "24h", "7d", "30d"):
        items = vel_items.get(win, ())
        sorted_vel = sorted(
            (
                {
                    "txn_id": str(v["txn_id"]).lower(),
                    "ts_us": int(v["ts_us"]),
                    "amount_minor": int(v["amount_minor"]),
                }
                for v in items
            ),
            key=lambda x: (x["ts_us"], x["txn_id"]),
        )
        components.append(sorted_vel)

    hasher = hashlib.sha256()
    for comp in components:
        encoded = _canonical_json_bytes(comp)
        hasher.update(struct.pack(">I", len(encoded)))
        hasher.update(encoded)
    return hasher.hexdigest()


# ============================================================================
# Atomic Generation Reservation & Validate-Before-Mutate Publication Lua
# ============================================================================

RESERVE_GENERATION_LUA: str = """
local lock_key = KEYS[1]
local ptr_key = KEYS[2]
local meta_key = KEYS[3]
-- KEYS[4..12]: feat, pending, pending_txns, readers, vel:1m, vel:1h, vel:24h, vel:7d, vel:30d

local lock_token = ARGV[1]
local expected_fencing_gen = tonumber(ARGV[2])
local account_id = ARGV[3]
local gen_id = ARGV[4]
local source_ckpt_seq = ARGV[5]
local expected_key_family = ARGV[6]
local expected_pending_count = ARGV[7]
local c1m = ARGV[8]
local c1h = ARGV[9]
local c24h = ARGV[10]
local c7d = ARGV[11]
local c30d = ARGV[12]
local canonical_digest = ARGV[13]

if not lock_token or lock_token == '' then
    return {'err', 'INVALID_LOCK_TOKEN'}
end
if not expected_fencing_gen or expected_fencing_gen <= 0 then
    return {'err', 'INVALID_FENCING_GEN'}
end
if not gen_id or gen_id == '' or not canonical_digest or canonical_digest == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end

if redis.call('GET', lock_key) ~= lock_token then
    return {'err', 'LOCK_LOST'}
end

if redis.call('EXISTS', ptr_key) == 1 then
    if redis.call('TYPE', ptr_key).ok ~= 'hash' then
        return {'err', 'MISSING_OR_INVALID_PTR'}
    end
    local ptr_fencing = tonumber(redis.call('HGET', ptr_key, 'fencing_gen') or '')
    if not ptr_fencing or ptr_fencing ~= expected_fencing_gen then
        return {'err', 'STALE_FENCING_GEN'}
    end
    local cur_active = redis.call('HGET', ptr_key, 'active_gen') or ''
    if cur_active == gen_id then
        return {'err', 'GENERATION_ID_COLLISION'}
    end
end

for i = 3, 12 do
    if redis.call('EXISTS', KEYS[i]) == 1 then
        return {'err', 'GENERATION_ID_COLLISION'}
    end
end

local t = redis.call('TIME')
local srv_now_ms = tostring(tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000))

redis.call(
    'HSET', meta_key,
    'account_id', account_id,
    'generation_id', gen_id,
    'build_status', 'ALLOCATED',
    'source_checkpoint_seq', source_ckpt_seq,
    'source_fencing_gen', tostring(expected_fencing_gen),
    'owner_token', lock_token,
    'expected_key_family', expected_key_family,
    'expected_pending_count', expected_pending_count,
    'expected_zset_1m_count', c1m,
    'expected_zset_1h_count', c1h,
    'expected_zset_24h_count', c24h,
    'expected_zset_7d_count', c7d,
    'expected_zset_30d_count', c30d,
    'canonical_digest', canonical_digest,
    'created_at', srv_now_ms
)
return {'ok', gen_id}
"""

PUBLISH_GENERATION_LUA: str = """
local lock_key = KEYS[1]
local ptr_key = KEYS[2]
local new_meta_key = KEYS[3]
local old_meta_key = KEYS[4]

local lock_token = ARGV[1]
local expected_fencing_gen = tonumber(ARGV[2])
local new_gen_id = ARGV[3]
local expected_prior_gen = ARGV[4]
local expected_ckpt_seq = tonumber(ARGV[5])
local expected_digest = ARGV[6]

-- 1. Validate all arguments
if not lock_token or lock_token == '' then
    return {'err', 'INVALID_LOCK_TOKEN'}
end
if not expected_fencing_gen or expected_fencing_gen <= 0 then
    return {'err', 'INVALID_FENCING_GEN'}
end
if not new_gen_id or new_gen_id == '' or not expected_digest or expected_digest == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end
if not expected_ckpt_seq or expected_ckpt_seq < 0 then
    return {'err', 'INVALID_CHECKPOINT_SEQ'}
end
if expected_prior_gen == new_gen_id then
    return {'err', 'INVALID_PRIOR_GEN'}
end

-- 2. Lock & ptr preconditions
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
local ptr_owner = redis.call('HGET', ptr_key, 'owner_token') or ''
if ptr_owner ~= '' and ptr_owner ~= lock_token then
    return {'err', 'OWNER_TOKEN_MISMATCH'}
end
local cur_active = redis.call('HGET', ptr_key, 'active_gen') or ''

-- 3. New generation identity, fence, checkpoint & digest preconditions
if redis.call('EXISTS', new_meta_key) ~= 1 or redis.call('TYPE', new_meta_key).ok ~= 'hash' then
    return {'err', 'MISSING_NEW_META'}
end
if (redis.call('HGET', new_meta_key, 'generation_id') or '') ~= new_gen_id then
    return {'err', 'GEN_ID_MISMATCH'}
end
local meta_ckpt = tonumber(redis.call('HGET', new_meta_key, 'source_checkpoint_seq') or '')
if not meta_ckpt or meta_ckpt ~= expected_ckpt_seq then
    return {'err', 'CHECKPOINT_MISMATCH'}
end
local meta_fence = tonumber(redis.call('HGET', new_meta_key, 'source_fencing_gen') or '')
if not meta_fence or meta_fence ~= expected_fencing_gen then
    return {'err', 'FENCE_MISMATCH'}
end
local meta_owner = redis.call('HGET', new_meta_key, 'owner_token') or ''
if meta_owner ~= '' and meta_owner ~= lock_token then
    return {'err', 'OWNER_TOKEN_MISMATCH'}
end
if redis.call('HGET', new_meta_key, 'canonical_digest') ~= expected_digest then
    return {'err', 'DIGEST_MISMATCH'}
end

local new_status = redis.call('HGET', new_meta_key, 'build_status') or ''
local old_status = ''
if expected_prior_gen ~= '' then
    if redis.call('EXISTS', old_meta_key) ~= 1 or redis.call('TYPE', old_meta_key).ok ~= 'hash' then
        return {'err', 'MISSING_OLD_META'}
    end
    if (redis.call('HGET', old_meta_key, 'generation_id') or '') ~= expected_prior_gen then
        return {'err', 'OLD_GEN_ID_MISMATCH'}
    end
    old_status = redis.call('HGET', old_meta_key, 'build_status') or ''
end

-- 4. Server-side timestamp via Redis TIME
local t = redis.call('TIME')
local srv_now_ms = tostring(tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000))

-- 5. Idempotency & intermediate-state reconciliation when ptr already references new_gen_id
if cur_active == new_gen_id then
    if new_status == 'READY' then
        return {'err', 'INCONSISTENT_PTR_STATE'}
    end
    if new_status ~= 'ACTIVE' then
        return {'err', 'GENERATION_NOT_READY'}
    end
    if expected_prior_gen == '' then
        return {'ok', new_gen_id}
    end
    if old_status == 'RETIRED' then
        return {'ok', new_gen_id}
    end
    if old_status == 'ACTIVE' then
        redis.call('HSET', old_meta_key, 'build_status', 'RETIRED', 'retired_at', srv_now_ms)
        return {'ok', new_gen_id}
    end
    return {'err', 'INVALID_OLD_META_STATUS'}
end

-- 6. Verify expected_prior_gen & old_meta ACTIVE status before mutating
if cur_active ~= expected_prior_gen then
    return {'err', 'PTR_ACTIVE_GEN_MISMATCH'}
end
if expected_prior_gen ~= '' and old_status ~= 'ACTIVE' then
    return {'err', 'INVALID_OLD_META_STATUS'}
end
if new_status ~= 'READY' and new_status ~= 'ACTIVE' then
    return {'err', 'GENERATION_NOT_READY'}
end

-- 7. Safe publication ordering:
--    (a) new_meta = ACTIVE -> (b) ptr.active_gen = new_gen_id -> (c) old_meta = RETIRED
--    Never retire old_meta before ptr.active_gen has switched to new_gen_id.
if new_status == 'READY' then
    redis.call('HSET', new_meta_key, 'build_status', 'ACTIVE', 'activated_at', srv_now_ms)
elseif not redis.call('HGET', new_meta_key, 'activated_at') then
    redis.call('HSET', new_meta_key, 'activated_at', srv_now_ms)
end
redis.call('HSET', ptr_key, 'active_gen', new_gen_id)
if expected_prior_gen ~= '' then
    redis.call('HSET', old_meta_key, 'build_status', 'RETIRED', 'retired_at', srv_now_ms)
end
return {'ok', new_gen_id}
"""


def _server_time_ms(r: Any) -> int:
    sec, usec = r.time()
    return int(sec) * 1000 + int(usec) // 1000


def _mark_generation_retired(r: Any, account_id: UUID, gen_id: str, reason: str) -> None:
    r.hset(
        gen_meta_key(account_id, gen_id),
        mapping={
            "build_status": "RETIRED",
            "retired_at": str(_server_time_ms(r)),
            "failure_reason": reason,
        },
    )


def _fetch_pg_generation_snapshot(
    engine: Engine,
    account_id: UUID,
    expected_fencing_gen: int,
) -> dict[str, Any]:
    """Read authoritative PostgreSQL state for generation materialization under REPEATABLE READ."""
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
        with conn.begin():
            state = conn.execute(
                text(
                    "SELECT fencing_generation, checkpoint_seq, committed_ts, "
                    "       w_count, w_mean_minor, w_m2_minor, max_amt_minor "
                    "FROM account_behavioral_state "
                    "WHERE account_id = :account_id;"
                ),
                {"account_id": account_id},
            ).mappings().one_or_none()
            if state is None:
                raise GenerationVerificationError(f"Missing account_behavioral_state for {account_id}")
            if int(state["fencing_generation"]) != expected_fencing_gen:
                raise RedisFenceError(
                    "STALE_FENCING_GEN",
                    f"PG fencing_generation={state['fencing_generation']} != expected={expected_fencing_gen}",
                )

            ckpt_seq = int(state["checkpoint_seq"])
            committed_ts = state["committed_ts"]
            committed_ts_us = datetime_to_epoch_us(committed_ts) if (ckpt_seq > 0 and committed_ts is not None) else None

            # Only PENDING_PROJECTION / STAGED_PENDING belonging to OPEN or SEALING groups
            pending_rows = conn.execute(
                text(
                    "SELECT l.txn_id, l.occurred_at, l.admission_seq, l.amount_minor "
                    "FROM behavioral_projection_ledger l "
                    "JOIN behavioral_commit_groups g ON g.group_id = l.group_id "
                    "WHERE l.account_id = :account_id "
                    "  AND g.group_status IN ('OPEN', 'SEALING') "
                    "  AND l.projection_status IN ('PENDING_PROJECTION', 'STAGED_PENDING') "
                    "ORDER BY l.occurred_at ASC, l.admission_seq ASC, l.txn_id ASC;"
                ),
                {"account_id": account_id},
            ).mappings().all()

            pending_items = [
                {
                    "txn_id": str(r["txn_id"]).lower(),
                    "occurred_at_us": datetime_to_epoch_us(r["occurred_at"]),
                    "admission_seq": int(r["admission_seq"]),
                    "amount_minor": int(r["amount_minor"]),
                }
                for r in pending_rows
            ]

            vel_items: dict[str, list[dict[str, Any]]] = {w: [] for w in VEL_WINDOWS_S}
            if committed_ts is not None and ckpt_seq > 0:
                cutoff_30d = committed_ts - timedelta(seconds=VEL_WINDOWS_S["30d"])
                committed_rows = conn.execute(
                    text(
                        "SELECT txn_id, occurred_at, amount_minor "
                        "FROM behavioral_projection_ledger "
                        "WHERE account_id = :account_id "
                        "  AND projection_status = 'COMMITTED' "
                        "  AND occurred_at > :cutoff_30d "
                        "  AND occurred_at <= :committed_ts "
                        "ORDER BY occurred_at ASC, txn_id ASC;"
                    ),
                    {"account_id": account_id, "cutoff_30d": cutoff_30d, "committed_ts": committed_ts},
                ).mappings().all()

                for cr in committed_rows:
                    ts_us = datetime_to_epoch_us(cr["occurred_at"])
                    item = {
                        "txn_id": str(cr["txn_id"]).lower(),
                        "ts_us": ts_us,
                        "amount_minor": int(cr["amount_minor"]),
                    }
                    for win, win_s in VEL_WINDOWS_S.items():
                        if ts_us > committed_ts_us - (win_s * 1_000_000):
                            vel_items[win].append(item)

    return {
        "fencing_generation": int(state["fencing_generation"]),
        "checkpoint_seq": ckpt_seq,
        "committed_ts_us": committed_ts_us,
        "w_count": int(state["w_count"]),
        "w_mean_minor": _norm_float(float(state["w_mean_minor"])),
        "w_m2_minor": _norm_float(float(state["w_m2_minor"])),
        "max_amt_minor": int(state["max_amt_minor"]),
        "pending_items": pending_items,
        "vel_items": vel_items,
    }


def _verify_materialized_generation_in_redis(
    engine: Engine,
    r: Any,
    *,
    account_id: UUID,
    gen_id: str,
    fencing_gen: int,
    expected_ckpt_seq: int,
    expected_digest: str,
    expected_pending_count: int,
    expected_zset_counts: dict[str, int],
) -> None:
    """Read back all 10 generation keys from Redis and verify types, counts, readers==0, digest, and PG fence."""
    meta_k = gen_meta_key(account_id, gen_id)
    feat_k = gen_feat_key(account_id, gen_id)
    pending_k = gen_pending_key(account_id, gen_id)
    pending_txns_k = gen_pending_txns_key(account_id, gen_id)
    readers_k = gen_readers_key(account_id, gen_id)

    if r.type(meta_k) != "hash" or r.type(feat_k) != "hash":
        raise GenerationVerificationError("Missing or wrong-type meta/feat hash key in Redis")

    # Verify readers:<g> is empty
    if r.exists(readers_k) == 1:
        if r.type(readers_k) != "zset" or r.zcard(readers_k) != 0:
            raise GenerationVerificationError("readers:<g> must be empty before READY")

    meta_map = r.hgetall(meta_k)
    if (
        meta_map.get("account_id") != _canon_acct(account_id)
        or meta_map.get("generation_id") != gen_id
        or int(meta_map.get("source_checkpoint_seq", -1)) != expected_ckpt_seq
        or int(meta_map.get("source_fencing_gen", -1)) != fencing_gen
    ):
        raise GenerationVerificationError("Generation metadata mismatch")

    feat_map = r.hgetall(feat_k)
    required_feat = {"checkpoint_seq", "w_count", "w_mean_minor", "w_m2_minor", "max_amt_minor"}
    if not required_feat.issubset(feat_map.keys()):
        raise GenerationVerificationError("Incomplete feat hash in Redis")
    if int(feat_map["checkpoint_seq"]) != expected_ckpt_seq:
        raise GenerationVerificationError("feat.checkpoint_seq mismatch")

    committed_raw = feat_map.get("committed_ts_us", "")
    committed_ts_us = int(committed_raw) if committed_raw != "" else None

    # Verify pending & pending_txns
    if expected_pending_count > 0:
        if r.type(pending_k) != "hash" or r.type(pending_txns_k) != "set":
            raise GenerationVerificationError("Missing or wrong-type pending/pending_txns key")
    else:
        if r.exists(pending_k) == 1 and r.type(pending_k) != "hash":
            raise GenerationVerificationError("Wrong-type pending key")
        if r.exists(pending_txns_k) == 1 and r.type(pending_txns_k) != "set":
            raise GenerationVerificationError("Wrong-type pending_txns key")

    pending_raw = r.hgetall(pending_k)
    pending_txns_members = list(r.smembers(pending_txns_k))
    if len(pending_raw) != expected_pending_count or len(pending_txns_members) != expected_pending_count:
        raise GenerationVerificationError("Pending member count mismatch")
    if set(pending_raw.keys()) != set(pending_txns_members):
        raise GenerationVerificationError("pending and pending_txns key sets differ")

    pending_items = [json.loads(v) for v in pending_raw.values()]

    # Verify vel:1m..30d
    vel_items: dict[str, list[dict[str, Any]]] = {}
    for win in ("1m", "1h", "24h", "7d", "30d"):
        vk = gen_vel_key(account_id, gen_id, win)
        exp_cnt = expected_zset_counts[win]
        if exp_cnt > 0:
            if r.type(vk) != "zset":
                raise GenerationVerificationError(f"Missing or wrong-type vel:{win} zset")
        elif r.exists(vk) == 1 and r.type(vk) != "zset":
            raise GenerationVerificationError(f"Wrong-type vel:{win} key")

        members = r.zrange(vk, 0, -1)
        if len(members) != exp_cnt:
            raise GenerationVerificationError(f"vel:{win} count mismatch: expected {exp_cnt}, got {len(members)}")
        parsed: list[dict[str, Any]] = []
        for mem in members:
            txn_s, ts_s, amt_s = mem.split("|", 2)
            parsed.append({"txn_id": txn_s, "ts_us": int(ts_s), "amount_minor": int(amt_s)})
        vel_items[win] = parsed

    redis_digest = compute_canonical_digest(
        account_id=account_id,
        generation_id=gen_id,
        source_checkpoint_seq=expected_ckpt_seq,
        source_fencing_gen=fencing_gen,
        committed_ts_us=committed_ts_us,
        w_count=int(feat_map["w_count"]),
        w_mean_minor=float(feat_map["w_mean_minor"]),
        w_m2_minor=float(feat_map["w_m2_minor"]),
        max_amt_minor=int(feat_map["max_amt_minor"]),
        pending_items=pending_items,
        pending_txns=pending_txns_members,
        vel_items=vel_items,
    )
    if redis_digest != expected_digest:
        raise GenerationVerificationError(f"Digest mismatch: redis={redis_digest} != pg={expected_digest}")

    # Re-verify PG checkpoint_seq & fencing_generation did not advance during build
    with engine.connect() as conn:
        pg_now = conn.execute(
            text(
                "SELECT checkpoint_seq, fencing_generation FROM account_behavioral_state "
                "WHERE account_id = :account_id;"
            ),
            {"account_id": account_id},
        ).mappings().one()
    if int(pg_now["checkpoint_seq"]) != expected_ckpt_seq or int(pg_now["fencing_generation"]) != fencing_gen:
        raise GenerationVerificationError("PostgreSQL checkpoint_seq or fencing_generation advanced during build")


def build_and_verify_generation(
    engine: Engine,
    r: Any,
    *,
    account_id: UUID,
    lease: AccountLease,
    fencing_gen: int,
    gen_id: str | None = None,
) -> GenerationBuildResult:
    """Materialize a new Redis generation from PG authoritative state and verify before READY."""
    lease.assert_held()
    if gen_id is not None and (not isinstance(gen_id, str) or not gen_id or gen_id.strip() != gen_id or ":" in gen_id):
        raise ValueError(f"Invalid generation_id: {gen_id!r}")
    gid = gen_id or f"g-{uuid4().hex[:12]}"
    snap = _fetch_pg_generation_snapshot(engine, account_id, fencing_gen)

    expected_zset_counts = {w: len(snap["vel_items"][w]) for w in ("1m", "1h", "24h", "7d", "30d")}
    expected_digest = compute_canonical_digest(
        account_id=account_id,
        generation_id=gid,
        source_checkpoint_seq=snap["checkpoint_seq"],
        source_fencing_gen=fencing_gen,
        committed_ts_us=snap["committed_ts_us"],
        w_count=snap["w_count"],
        w_mean_minor=snap["w_mean_minor"],
        w_m2_minor=snap["w_m2_minor"],
        max_amt_minor=snap["max_amt_minor"],
        pending_items=snap["pending_items"],
        pending_txns=[p["txn_id"] for p in snap["pending_items"]],
        vel_items=snap["vel_items"],
    )

    meta_k = gen_meta_key(account_id, gid)
    feat_k = gen_feat_key(account_id, gid)
    pending_k = gen_pending_key(account_id, gid)
    pending_txns_k = gen_pending_txns_key(account_id, gid)
    readers_k = gen_readers_key(account_id, gid)

    # 1. Atomic ALLOCATED reservation (rejects collisions before any mutation) -> BUILDING
    lease.assert_held()
    res = r.eval(
        RESERVE_GENERATION_LUA,
        12,
        account_lock_key(account_id),
        account_ptr_key(account_id),
        meta_k,
        feat_k,
        pending_k,
        pending_txns_k,
        readers_k,
        *(gen_vel_key(account_id, gid, w) for w in ("1m", "1h", "24h", "7d", "30d")),
        lease.token,
        str(fencing_gen),
        _canon_acct(account_id),
        gid,
        str(snap["checkpoint_seq"]),
        gen_key_family(account_id, gid),
        str(len(snap["pending_items"])),
        str(expected_zset_counts["1m"]),
        str(expected_zset_counts["1h"]),
        str(expected_zset_counts["24h"]),
        str(expected_zset_counts["7d"]),
        str(expected_zset_counts["30d"]),
        expected_digest,
    )
    if not isinstance(res, (list, tuple)) or len(res) < 2:
        raise RedisFenceError("MALFORMED_LUA_RESPONSE", f"Unexpected RESERVE_GENERATION response: {res!r}")
    res_status = res[0].decode() if isinstance(res[0], bytes) else str(res[0])
    res_payload = res[1].decode() if isinstance(res[1], bytes) else str(res[1])
    if res_status != "ok":
        if res_payload == "GENERATION_ID_COLLISION":
            raise GenerationVerificationError(f"Generation ID collision for {gid!r}")
        raise RedisFenceError(res_payload)
    r.hset(meta_k, "build_status", "BUILDING")

    # 2. Materialize feat
    r.hset(
        feat_k,
        mapping={
            "checkpoint_seq": str(snap["checkpoint_seq"]),
            "committed_ts_us": "" if snap["committed_ts_us"] is None else str(snap["committed_ts_us"]),
            "w_count": str(snap["w_count"]),
            "w_mean_minor": f"{snap['w_mean_minor']:.17g}",
            "w_m2_minor": f"{snap['w_m2_minor']:.17g}",
            "max_amt_minor": str(snap["max_amt_minor"]),
        },
    )
    r.expire(feat_k, FEAT_TTL_S)

    # 3. Materialize pending & pending_txns in bounded 500-item batches
    pending_items = snap["pending_items"]
    for i in range(0, len(pending_items), MATERIALIZE_BATCH_SIZE):
        lease.assert_held()
        batch = pending_items[i : i + MATERIALIZE_BATCH_SIZE]
        mapping = {item["txn_id"]: _canonical_json_bytes(item).decode("utf-8") for item in batch}
        r.hset(pending_k, mapping=mapping)
        r.sadd(pending_txns_k, *mapping.keys())

    # 4. Materialize vel:1m..30d in bounded 500-item batches
    for win in ("1m", "1h", "24h", "7d", "30d"):
        vk = gen_vel_key(account_id, gid, win)
        vitems = snap["vel_items"][win]
        for i in range(0, len(vitems), MATERIALIZE_BATCH_SIZE):
            lease.assert_held()
            batch = vitems[i : i + MATERIALIZE_BATCH_SIZE]
            zmapping = {f"{it['txn_id']}|{it['ts_us']}|{it['amount_minor']}": float(it["ts_us"]) for it in batch}
            r.zadd(vk, zmapping)
        if vitems:
            r.expire(vk, VEL_TTLS_S[win])

    # 5. BUILDING -> VERIFYING -> READY (or RETIRED on failure)
    r.hset(meta_k, "build_status", "VERIFYING")
    try:
        lease.assert_held()
        _verify_materialized_generation_in_redis(
            engine,
            r,
            account_id=account_id,
            gen_id=gid,
            fencing_gen=fencing_gen,
            expected_ckpt_seq=snap["checkpoint_seq"],
            expected_digest=expected_digest,
            expected_pending_count=len(pending_items),
            expected_zset_counts=expected_zset_counts,
        )
    except Exception as exc:
        _mark_generation_retired(r, account_id, gid, str(exc))
        raise

    r.hset(meta_k, mapping={"build_status": "READY", "verified_at": str(_server_time_ms(r))})
    return GenerationBuildResult(
        account_id=account_id,
        generation_id=gid,
        source_checkpoint_seq=snap["checkpoint_seq"],
        source_fencing_gen=fencing_gen,
        canonical_digest=expected_digest,
        expected_pending_count=len(pending_items),
        expected_zset_counts=expected_zset_counts,
        build_status="READY",
    )


def publish_generation(
    r: Any,
    *,
    account_id: UUID,
    lease: AccountLease,
    build_result: GenerationBuildResult,
    expected_prior_gen: str = "",
) -> GenerationPublishResult:
    """Atomically publish a READY generation via PUBLISH_GENERATION_LUA."""
    lease.assert_held()
    old_meta = (
        gen_meta_key(account_id, expected_prior_gen)
        if expected_prior_gen
        else gen_meta_key(account_id, "__none__")
    )
    res = r.eval(
        PUBLISH_GENERATION_LUA,
        4,
        account_lock_key(account_id),
        account_ptr_key(account_id),
        gen_meta_key(account_id, build_result.generation_id),
        old_meta,
        lease.token,
        str(build_result.source_fencing_gen),
        build_result.generation_id,
        expected_prior_gen,
        str(build_result.source_checkpoint_seq),
        build_result.canonical_digest,
    )
    if not isinstance(res, (list, tuple)) or len(res) < 2:
        raise RedisFenceError("MALFORMED_LUA_RESPONSE", f"Unexpected PUBLISH_GENERATION response: {res!r}")
    status = res[0].decode() if isinstance(res[0], bytes) else str(res[0])
    payload = res[1].decode() if isinstance(res[1], bytes) else str(res[1])
    if status != "ok":
        raise RedisFenceError(payload)

    return GenerationPublishResult(
        account_id=account_id,
        generation_id=payload,
        retired_generation_id=expected_prior_gen or None,
        checkpoint_seq=build_result.source_checkpoint_seq,
        fencing_gen=build_result.source_fencing_gen,
        canonical_digest=build_result.canonical_digest,
    )
