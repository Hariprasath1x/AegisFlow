"""Phase 8: Mandatory M4 active-generation reader (`READ_ACTIVE_FEATURES` Lua) (ADR-0006 §§8.6–8.7, 11).

Reads the currently ACTIVE generation's `feat` hash and score-bounded `vel:1m..30d`
ZSETs in a single atomic Redis Lua execution, retrying on `RETRY_PTR_CHANGED` if a
concurrent publication swapped `ptr.active_gen`. Never mixes generations and never
falls back to stale keys.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping
from uuid import UUID

from ingestion.redis_fencing import account_ptr_key, gen_meta_key
from ingestion.redis_generations import (
    VEL_WINDOWS_S,
    datetime_to_epoch_us,
    gen_feat_key,
    gen_vel_key,
)


class ActiveGenerationError(Exception):
    """Raised when the active generation cannot be read safely."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        self.code = code
        super().__init__(detail or f"Active generation read failed: {code}")


# Explicit 8-key fixed KEYS[] list, all tagged {acct:<canonical_account_id>} (ADR-0006 §8.7)
READ_ACTIVE_FEATURES_LUA: str = """
local ptr_key = KEYS[1]
local meta_key = KEYS[2]
local feat_key = KEYS[3]
local vel_1m = KEYS[4]
local vel_1h = KEYS[5]
local vel_24h = KEYS[6]
local vel_7d = KEYS[7]
local vel_30d = KEYS[8]

local expected_gen_id = ARGV[1]
local current_ts_us = tonumber(ARGV[2])
local w_1m_us = tonumber(ARGV[3])
local w_1h_us = tonumber(ARGV[4])
local w_24h_us = tonumber(ARGV[5])
local w_7d_us = tonumber(ARGV[6])
local w_30d_us = tonumber(ARGV[7])

if not expected_gen_id or expected_gen_id == '' then
    return {'err', 'INVALID_ARGUMENTS'}
end
if not current_ts_us then
    return {'err', 'INVALID_TIMESTAMP'}
end

-- 1. Validate ptr.active_gen matches expected_gen_id
if redis.call('EXISTS', ptr_key) ~= 1 or redis.call('TYPE', ptr_key).ok ~= 'hash' then
    return {'err', 'MISSING_ACTIVE_GEN'}
end
local active_gen = redis.call('HGET', ptr_key, 'active_gen') or ''
if active_gen == '' then
    return {'err', 'MISSING_ACTIVE_GEN'}
end
if active_gen ~= expected_gen_id then
    return {'err', 'RETRY_PTR_CHANGED'}
end

-- 2. Validate meta.build_status == 'ACTIVE'
if redis.call('EXISTS', meta_key) ~= 1 or redis.call('TYPE', meta_key).ok ~= 'hash' then
    return {'err', 'MISSING_META'}
end
if redis.call('HGET', meta_key, 'build_status') ~= 'ACTIVE' then
    if (redis.call('HGET', ptr_key, 'active_gen') or '') ~= expected_gen_id then
        return {'err', 'RETRY_PTR_CHANGED'}
    end
    return {'err', 'GENERATION_NOT_ACTIVE'}
end

-- 3. Validate feat hash exists
if redis.call('EXISTS', feat_key) ~= 1 or redis.call('TYPE', feat_key).ok ~= 'hash' then
    return {'err', 'MISSING_FEAT_KEY'}
end

-- 4. Validate vel:* key types before reading
local vel_keys = {vel_1m, vel_1h, vel_24h, vel_7d, vel_30d}
local win_us = {w_1m_us, w_1h_us, w_24h_us, w_7d_us, w_30d_us}
for i = 1, 5 do
    if redis.call('EXISTS', vel_keys[i]) == 1 and redis.call('TYPE', vel_keys[i]).ok ~= 'zset' then
        return {'err', 'INVALID_VEL_KEY'}
    end
end

-- 5. Single atomic snapshot read: feat + strictly-prior score-bounded ZRANGEBYSCORE (ts - window, ts)
local feat_flat = redis.call('HGETALL', feat_key)
local upper_bound = '(' .. tostring(current_ts_us)
local vel_results = {}
for i = 1, 5 do
    if redis.call('EXISTS', vel_keys[i]) == 1 then
        local lower_bound = '(' .. tostring(current_ts_us - win_us[i])
        vel_results[i] = redis.call('ZRANGEBYSCORE', vel_keys[i], lower_bound, upper_bound)
    else
        vel_results[i] = {}
    end
end

return {'ok', expected_gen_id, feat_flat, vel_results[1], vel_results[2], vel_results[3], vel_results[4], vel_results[5]}
"""


@dataclass(frozen=True)
class ActiveGenerationSnapshot:
    """Atomic behavioral snapshot read from Redis ACTIVE generation via READ_ACTIVE_FEATURES."""

    account_id: UUID
    generation_id: str
    checkpoint_seq: int
    committed_ts_us: int | None
    w_count: int
    w_mean_minor: float
    w_m2_minor: float
    max_amt_minor: int
    vel_counts: dict[str, int]
    prior_txn_count_30d: int = 0
    prior_amount_sum_minor_30d: int = 0
    prior_amount_mean_30d: float = float("nan")

    def committed_state(self) -> dict[str, Any]:
        """Return committed Welford state dictionary for Phase 7 core feature computation."""
        return {
            "w_count": self.w_count,
            "w_mean_minor": self.w_mean_minor,
            "w_m2_minor": self.w_m2_minor,
            "max_amt_minor": self.max_amt_minor,
        }


def _decode_str(v: Any) -> str:
    return v.decode("utf-8") if isinstance(v, bytes) else str(v)


def _parse_hgetall(flat: Any) -> dict[str, str]:
    if isinstance(flat, dict):
        return {_decode_str(k): _decode_str(v) for k, v in flat.items()}
    items = list(flat)
    return {_decode_str(items[i]): _decode_str(items[i + 1]) for i in range(0, len(items) - 1, 2)}


def _parse_vel_30d_members(raw_members: Any) -> tuple[int, int, float]:
    """Parse canonical `{txn_id}|{ts_us}|{amount_minor}` members from `vel:30d` fail-closed."""
    seen_txns: set[str] = set()
    sum_minor = 0
    for raw in raw_members or ():
        member = _decode_str(raw)
        parts = member.split("|")
        if len(parts) != 3 or not parts[0] or not parts[1] or not parts[2]:
            raise ActiveGenerationError(
                "MALFORMED_VEL_MEMBER",
                f"Malformed vel:30d member {member!r}: expected 'txn_id|ts_us|amount_minor'",
            )
        txn_id_s, ts_s, amt_s = parts
        try:
            int(ts_s)
            amt_minor = int(amt_s)
        except ValueError as exc:
            raise ActiveGenerationError(
                "MALFORMED_VEL_MEMBER",
                f"Non-integer timestamp or amount_minor in vel:30d member {member!r}",
            ) from exc
        if amt_minor <= 0:
            raise ActiveGenerationError(
                "MALFORMED_VEL_MEMBER",
                f"Non-positive amount_minor in vel:30d member {member!r}",
            )
        if txn_id_s in seen_txns:
            continue
        seen_txns.add(txn_id_s)
        sum_minor += amt_minor

    count = len(seen_txns)
    mean_major = float((sum_minor / 100.0) / count) if count > 0 else float("nan")
    return count, sum_minor, mean_major


def read_active_features(
    r: Any,
    account_id: UUID,
    *,
    current_ts: datetime,
    max_retries: int = 5,
) -> ActiveGenerationSnapshot:
    """Atomically read the ACTIVE generation snapshot via READ_ACTIVE_FEATURES_LUA."""
    if current_ts.tzinfo is None:
        current_ts = current_ts.replace(tzinfo=timezone.utc)
    ts_us = datetime_to_epoch_us(current_ts)
    ptr_k = account_ptr_key(account_id)

    for _ in range(max_retries):
        raw_gen = r.hget(ptr_k, "active_gen")
        if not raw_gen:
            raise ActiveGenerationError("MISSING_ACTIVE_GEN", f"No active generation for account {account_id}")
        gen_id = _decode_str(raw_gen)
        if not gen_id:
            raise ActiveGenerationError("MISSING_ACTIVE_GEN", f"Empty active_gen for account {account_id}")

        res = r.eval(
            READ_ACTIVE_FEATURES_LUA,
            8,
            ptr_k,
            gen_meta_key(account_id, gen_id),
            gen_feat_key(account_id, gen_id),
            *(gen_vel_key(account_id, gen_id, w) for w in ("1m", "1h", "24h", "7d", "30d")),
            gen_id,
            str(ts_us),
            *(str(VEL_WINDOWS_S[w] * 1_000_000) for w in ("1m", "1h", "24h", "7d", "30d")),
        )
        if not isinstance(res, (list, tuple)) or len(res) < 2:
            raise ActiveGenerationError("MALFORMED_LUA_RESPONSE", f"Unexpected READ_ACTIVE_FEATURES response: {res!r}")
        status = _decode_str(res[0])
        if status != "ok":
            code = _decode_str(res[1])
            if code == "RETRY_PTR_CHANGED":
                continue
            raise ActiveGenerationError(code, f"READ_ACTIVE_FEATURES rejected: {code}")

        feat_map = _parse_hgetall(res[2])
        required = {"checkpoint_seq", "w_count", "w_mean_minor", "w_m2_minor", "max_amt_minor"}
        if not required.issubset(feat_map.keys()):
            raise ActiveGenerationError("INCOMPLETE_FEAT_HASH", f"Missing fields in feat hash: {required - feat_map.keys()}")

        committed_raw = feat_map.get("committed_ts_us", "")
        committed_ts_us = int(committed_raw) if committed_raw != "" else None
        vel_windows = ("1m", "1h", "24h", "7d", "30d")
        vel_counts = {w: len(res[3 + idx]) for idx, w in enumerate(vel_windows)}
        cnt_30d, sum_minor_30d, mean_30d = _parse_vel_30d_members(res[7])

        return ActiveGenerationSnapshot(
            account_id=account_id,
            generation_id=_decode_str(res[1]),
            checkpoint_seq=int(feat_map["checkpoint_seq"]),
            committed_ts_us=committed_ts_us,
            w_count=int(feat_map["w_count"]),
            w_mean_minor=float(feat_map["w_mean_minor"]),
            w_m2_minor=float(feat_map["w_m2_minor"]),
            max_amt_minor=int(feat_map["max_amt_minor"]),
            vel_counts=vel_counts,
            prior_txn_count_30d=cnt_30d,
            prior_amount_sum_minor_30d=sum_minor_30d,
            prior_amount_mean_30d=mean_30d,
        )

    raise ActiveGenerationError("RETRY_EXHAUSTED", f"Active generation swapped repeatedly for account {account_id}")


def _read_readonly_m2_features(r: Any, txn: Any) -> dict[str, float]:
    """Read-only M2 feature reconstruction on duplicate retries; fails closed if feat state is missing."""
    from aegis_ml.features import definitions as D

    dt_utc = txn.ts.astimezone(timezone.utc) if txn.ts.tzinfo is not None else txn.ts.replace(tzinfo=timezone.utc)
    ts_sec = D.epoch_seconds(dt_utc)
    acct = str(txn.account_id)
    dev = str(txn.device_id) if getattr(txn, "device_id", None) else None

    raw_feat = r.hgetall(f"feat:acct:{acct}")
    if not raw_feat:
        raise ActiveGenerationError(
            "MISSING_M2_FEAT_STATE",
            f"Cannot reconstruct duplicate-retry M2 features for account {acct}: feat:acct:{acct} missing",
        )
    feat_map = _parse_hgetall(raw_feat)

    out: dict[str, float] = {}
    for w_name, w_sec in D.WINDOWS.items():
        zkey = f"vel:acct:{acct}:{w_name}"
        members = r.zrangebyscore(zkey, ts_sec - w_sec, ts_sec)
        total_minor = 0.0
        for m in members:
            s = m.decode("utf-8") if isinstance(m, bytes) else str(m)
            if ":" in s:
                total_minor += float(s.split(":", 1)[1])
        out[f"txn_count_{w_name}"] = float(len(members))
        out[f"amount_sum_minor_{w_name}"] = float(total_minor)

    out["distinct_devices_24h"] = float(r.zcount(f"dist:acct:{acct}:dev", ts_sec - D.DISTINCT_WINDOW_S, ts_sec))
    out["device_accounts_7d"] = float(r.zcount(f"share:dev:{dev}", ts_sec - D.SHARE_WINDOW_S, ts_sec)) if dev else 0.0

    amt_minor = float(D.amount_minor(txn.amount))
    wc = int(float(feat_map.get("w_count", "0")))
    w_mean = float(feat_map.get("w_mean", "0.0"))
    w_m2 = float(feat_map.get("w_m2", "0.0"))
    if wc >= 2:
        variance = w_m2 / (wc - 1)
        out["amount_zscore"] = float((amt_minor - w_mean) / math.sqrt(variance)) if variance > 0 else 0.0
    else:
        out["amount_zscore"] = 0.0

    last_ts_raw = feat_map.get("last_ts")
    if last_ts_raw is not None:
        lts = float(last_ts_raw)
        out["seconds_since_prev"] = max(0.0, ts_sec - lts)
    else:
        out["seconds_since_prev"] = -1.0
    cal = D.calendar(dt_utc)
    out["hour_of_day"] = float(cal["hour_of_day"])
    out["day_of_week"] = float(cal["day_of_week"])
    return out


def assemble_online_core_vector(
    r: Any,
    txn: Any,
    *,
    m2_feats: Mapping[str, float] | None = None,
    is_duplicate: bool = False,
    channel_mapping: Mapping[str, float] | None = None,
    max_retries: int = 5,
    feature_schema_version: str = "mvp_prod_v2_core",
) -> tuple[dict[str, int | float | None], ActiveGenerationSnapshot]:
    """Build `mvp_prod_v2_core` (23) or `mvp_prod_v2_extended` (26) vector from READ_ACTIVE_FEATURES + online_features.

    Converts `NaN` values to `None` (`null` on JSON wire) per ADR-0006 §12.
    """
    from aegis_ml.features import definitions as D
    from aegis_ml.features.prod_contract import (
        EXTENDED_FEATURE_SCHEMA_VERSION,
        FEATURE_SCHEMA_VERSION,
        MVP_PROD_V2_CORE_FEATURES,
    )
    from ingestion import online_features

    if feature_schema_version not in (FEATURE_SCHEMA_VERSION, EXTENDED_FEATURE_SCHEMA_VERSION):
        raise ValueError(f"Unsupported feature_schema_version {feature_schema_version!r}")

    snap = read_active_features(r, txn.account_id, current_ts=txn.ts, max_retries=max_retries)
    if m2_feats is not None:
        base_m2 = dict(m2_feats)
    elif is_duplicate:
        base_m2 = _read_readonly_m2_features(r, txn)
    else:
        payload = txn.feature_input() if hasattr(txn, "feature_input") else (txn.model_dump() if hasattr(txn, "model_dump") else dict(txn))
        updated = online_features.update(r, payload)
        base_m2 = dict(updated) if updated is not None else _read_readonly_m2_features(r, txn)
    amt_minor = D.amount_minor(txn.amount)
    amt_float = float(txn.amount)

    wc = snap.w_count
    prior_mean_ratio = (
        float(amt_minor / snap.w_mean_minor) if (wc > 0 and snap.w_mean_minor > 0.0) else float("nan")
    )
    p_1h = snap.vel_counts["1h"]
    p_7d = snap.vel_counts["7d"]
    prior_vel_ratio = float(p_1h / p_7d) if p_7d > 0 else 0.0
    prior_std = float(math.sqrt(max(snap.w_m2_minor / (wc - 1), 0.0)) / 100.0) if wc >= 2 else float("nan")
    prior_max_ratio = (
        float(amt_minor / snap.max_amt_minor) if (wc > 0 and snap.max_amt_minor > 0) else float("nan")
    )

    raw_feats: dict[str, int | float] = {
        **{k: float(base_m2[k]) for k in MVP_PROD_V2_CORE_FEATURES[:14]},
        "amount": amt_float,
        "log_amount": float(math.log1p(amt_float)),
        "amount_cents": float(amt_minor % 100),
        "cat__channel": float(channel_mapping[str(txn.channel)]) if (channel_mapping is not None and str(txn.channel) in channel_mapping) else (0.0 if channel_mapping is not None else float("nan")),
        "prior_txn_count": float(wc),
        "amount_to_prior_mean_ratio": prior_mean_ratio,
        "prior_velocity_ratio_1h_to_7d": prior_vel_ratio,
        "prior_amount_std": prior_std,
        "amount_to_prior_max_ratio": prior_max_ratio,
    }
    if feature_schema_version == EXTENDED_FEATURE_SCHEMA_VERSION:
        raw_feats["prior_txn_count_30d"] = int(snap.prior_txn_count_30d)
        raw_feats["prior_amount_sum_minor_30d"] = int(snap.prior_amount_sum_minor_30d)
        raw_feats["prior_amount_mean_30d"] = float(snap.prior_amount_mean_30d)

    wire_feats: dict[str, int | float | None] = {
        k: (
            int(v)
            if isinstance(v, int) and not isinstance(v, bool)
            else (None if isinstance(v, float) and math.isnan(v) else float(v))
        )
        for k, v in raw_feats.items()
    }
    return wire_feats, snap
