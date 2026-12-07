# AegisFlow M3 — B2 Feature Parity & Device Missingness Audit

**Status:** Audit Complete (`VERIFIED` on existing PG/Redis `vel:30d` infrastructure & online/offline B2 parity via test-local reader; `PARTIALLY VERIFIED` on production online reader because `read_active_features()` does not yet aggregate `vel:30d` amounts; `VERIFIED` on `device_id` missingness semantics & conflation)  
**Scope:** Strictly read-only technical audit + isolated parity test suite (`tests/m3/unit/test_m3_b2_parity_and_device_audit.py`). No production code (`services/`, `ml/src/`), ADRs, `mvp_prod_v2_core`, frozen M2, promotion gates, or MLflow aliases were modified.

---

## 1. Repository & Safety Verification

| Check | Expected | Observed | Status |
|---|---|---|---|
| Main Repo Path | `/Users/hariprasathc/Projects/aegisflow` | `/Users/hariprasathc/Projects/aegisflow` | `VERIFIED` |
| Main Branch / HEAD | `feature/m3-fraud-models` / `6e235602d1dd84723cc378d2df8553255bfd52da` | `feature/m3-fraud-models` / `6e235602d1dd84723cc378d2df8553255bfd52da` | `VERIFIED` |
| Frozen M2 Path | `/Users/hariprasathc/Projects/aegisflow-release-m2` | `/Users/hariprasathc/Projects/aegisflow-release-m2` | `VERIFIED` |
| Frozen M2 Branch / HEAD | `release/m2` / `db30d9fc8c457016bb64b39d13797453d8bb74a6` | `release/m2` / `db30d9fc8c457016bb64b39d13797453d8bb74a6` | `VERIFIED` |
| Production Code / ADR / Manifest Edits | None | Zero modifications to `services/`, `ml/src/`, `docs/adr/`, or `mvp_prod_v2_core` | `VERIFIED` |

---

## 2. Executive Summary

1. **PostgreSQL & Redis `vel:30d` Infrastructure (`VERIFIED`):** `redis_generations.py` already projects `COMMITTED` rows from `behavioral_projection_ledger` (`L446-452`) into a generation-scoped Redis ZSET (`vel:30d`) with member format `{txn_id}|{ts_us}|{amount_minor}` and score `float(ts_us)` (`L698`), with TTL `VEL_TTLS_S["30d"] = 31 * 86_400` (`L701`). `READ_ACTIVE_FEATURES_LUA` in `redis_reader.py` (`L89-110`) already queries `vel:30d` using `ZRANGEBYSCORE` with strict open bounds `'(' .. (current_ts_us - win_us[5])` to `'(' .. current_ts_us` and returns the matching member list in `res[7]`.
2. **Production Reader Gap (`PARTIALLY VERIFIED`):** `read_active_features()` (`redis_reader.py` `L198`) currently only computes `vel_counts[w] = len(res[3 + idx])` and discards the `amount_minor` suffix in `res[7]`. Thus, **deriving B2 (`prior_txn_count_30d`, `prior_amount_sum_minor_30d`, `prior_amount_mean_30d`) from existing `vel:30d` is feasible with zero PG/Redis schema or generation-builder changes**, requiring only parsing the `|{amount_minor}` suffix from `res[7]` in the reader path (when authorized).
3. **B2 Feature Naming & Units (`VERIFIED`):** Authoritative ADR-0006 (`L89, L94`) and `ml/src/aegis_ml/features/stage_3_4_2_features.py` (`L159-163`) define the 30-day mean feature as **`prior_amount_mean_30d`** in **major** currency units (`(sum_minor / 100.0) / count` when `count > 0`, else `NaN`), while `prior_amount_sum_minor_30d` is in integer **minor** units (`float(sum_minor)`).
4. **Precision & Window Subtleties (`VERIFIED`):**
   - `stage_3_4_2_features.py` (`L140-143`) evaluates 30-day cutoffs in integer seconds (`_epoch_s`), whereas `redis_generations.py` and `READ_ACTIVE_FEATURES_LUA` evaluate in integer microseconds (`ts_us`).
   - `build_and_verify_generation()` prunes `vel:30d` relative to `committed_ts` (`occurred_at > committed_ts - 30d`). Historical events older than `committed_ts - 30d` are not retained in `vel:30d`, so retro-querying at an earlier `current_ts < committed_ts` only sees events within `(committed_ts - 30d, current_ts)`.
   - `admit_with_group_lifecycle()` (`commit_groups.py` `L309-314`) marks out-of-order arrivals with `ts_utc < active_frontier_ts` (or equal to `committed_ts`/`sealing_ts`) as `SKIPPED_LATE`, excluding them from `vel:30d`.
5. **`device_id` Missingness (`VERIFIED`):** Both offline (`offline.py` `L223-227`, `L520-539`) and online (`online_features.py` `L137-153`, `L300-324`; `redis_reader.py` `L244-245`) emit `device_accounts_7d = 0.0` when `device_id=None`, `1.0` for a valid first-seen `device_id`, and `2.0` when shared across 2 accounts. However, `distinct_devices_24h = 0.0` conflates `device_id=None` with `0` prior devices in the last 24h.

---

## 3. Existing 30-Day Behavioural Generation Pipeline (PostgreSQL -> Redis)

- **Source Table & Filter:** `services/ingestion/src/ingestion/redis_generations.py` (`L440-452`):
  - Computes `cutoff_30d = committed_ts - timedelta(seconds=VEL_WINDOWS_S["30d"])`.
  - Queries `behavioral_projection_ledger` with:
    `WHERE account_id = :account_id AND projection_status = 'COMMITTED' AND occurred_at > :cutoff_30d AND occurred_at <= :committed_ts ORDER BY occurred_at ASC, txn_id ASC`.
- **Redis Generation ZSET Encoding:** `redis_generations.py` (`L692-701`):
  - Key: generation-scoped `vel:30d` (`gen_vel_key(account_id, gen_id, "30d")`).
  - Member: `f"{it['txn_id']}|{it['ts_us']}|{it['amount_minor']}"` (pipe `|` delimiter; note M2 `vel:acct:*` uses colon `:`).
  - Score: `float(it["ts_us"])` (epoch microseconds).
  - TTL: `r.expire(vk, VEL_TTLS_S["30d"])` (`FEAT_TTL_S = 31 * 86_400` seconds).
- **Atomic Generation Reader:** `services/ingestion/src/ingestion/redis_reader.py` (`L89-110`, `L170-211`):
  - `READ_ACTIVE_FEATURES_LUA` calls `ZRANGEBYSCORE` on `KEYS[8]` (`vel_30d`) with strict open bounds `'(' .. tostring(current_ts_us - win_us[5])` and `'(' .. tostring(current_ts_us)` and returns matching members in `res[7]`.
  - `read_active_features()` (`L198`) currently extracts `vel_counts = {w: len(res[3 + idx]) ...}` and discards `amount_minor`.

---

## 4. Authoritative B2 Feature Contract & Units

| Feature Name | Authoritative Source | Units | Empty History (`count == 0`) | Parity Status |
|---|---|---|---|---|
| `prior_txn_count_30d` | ADR-0006, `stage_3_4_2_features.py` (`L161`) | Integer count (`float`) | `0.0` | `VERIFIED` |
| `prior_amount_sum_minor_30d` | ADR-0006, `stage_3_4_2_features.py` (`L162`) | Integer minor units (`float`) | `0.0` | `VERIFIED` |
| `prior_amount_mean_30d` | ADR-0006 (`L89, L94`), `stage_3_4_2_features.py` (`L163`) | **Major** currency units (`(sum_minor / 100.0) / count`) | `NaN` | `VERIFIED` |

> [!IMPORTANT]
> The 30-day mean feature is named `prior_amount_mean_30d` (in major currency units, `/ 100.0`), **not** `prior_amount_mean_minor_30d`. Any future B2 implementation must preserve `sum_minor / 100.0 / count` to maintain exact parity with `stage_3_4_2_features.py`.

---

## 5. Offline Reference Implementation & Parity Test Matrix

An isolated, read-only test suite was created at `tests/m3/unit/test_m3_b2_parity_and_device_audit.py` with:
- `independent_b2_reference(txns, *, account_id, currency, current_ts)` implementing exact integer-microsecond strict-prior `(current_ts - 30d, current_ts)` windowing, currency validation, `txn_id` deduplication, integer minor-unit summation, and major-unit mean (`NaN` when empty).
- `_read_online_b2_from_redis(r, account_id, current_ts)` reading `vel:30d` via `READ_ACTIVE_FEATURES_LUA` (`ZRANGEBYSCORE` strict open bounds) and parsing `{txn_id}|{ts_us}|{amount_minor}` without modifying production `redis_reader.py`.

### 16-Scenario Verification Results (`test_b2_online_offline_parity_all_boundary_currency_and_recovery_cases`)

| # | Scenario | Expected Behaviour | Observed Online vs Offline | Status |
|---|---|---|---|---|
| 1 | Empty account history | `count=0`, `sum=0`, `mean=NaN` | `(0, 0, NaN) == (0, 0, NaN)` | `VERIFIED` |
| 2 | Zero amount (`0.00`) | Rejected by `TransactionIn` (`>0` enforced) | `ValidationError` raised | `VERIFIED` |
| 3 | Exact 30d lower boundary (`t_now - 30d`) | Strictly excluded (`t > t_now - 30d`) | Excluded online & offline | `VERIFIED` |
| 4 | 1 us outside 30d (`t_now - 30d - 1us`) | Excluded | Excluded online & offline | `VERIFIED` |
| 5 | 1 us inside 30d (`t_now - 30d + 1us`) | Included (`amount=0.01` -> `1` minor) | Included (`1` minor) online & offline | `VERIFIED` |
| 6 | Decimal-to-minor conversion (`0.01`, `9999999999.99`) | Exact integer minor units (`1`, `999999999999`) | Exact match (`sum = 1_000_000_000_000`) | `VERIFIED` |
| 7 | Large amount (`9999999999.99`) | No float precision loss in sum | Exact integer sum `1_000_000_000_000` | `VERIFIED` |
| 8 | Duplicate `txn_id` | Deduplicated (counted once) | Counted once online & offline | `VERIFIED` |
| 9 | Out-of-order offline input | Offline sorts/filters independently of list order | Unsorted `hist_1` matches chronological online | `VERIFIED` |
| 10 | Out-of-order online arrival (`ts < active_frontier_ts`) | Marked `SKIPPED_LATE` in PG, excluded from `vel:30d` | `late_res.projection_status == "SKIPPED_LATE"` | `VERIFIED` |
| 11 | Account isolation (`acc_2` txn) | `acc_2` excluded from `acc_1` | `acc_1` unaffected by `acc_2` | `VERIFIED` |
| 12 | Same-timestamp (`ts == t_now`) | Strictly excluded (`t < t_now`) | Excluded online & offline | `VERIFIED` |
| 13 | Future-timestamp (`ts > t_now`) | Excluded at `t_now` | Excluded online & offline | `VERIFIED` |
| 14 | Currency mismatch (`USD` on `INR` account) | Rejected fail-closed | `CurrencyMismatchError` raised | `VERIFIED` |
| 15 | Redis generation recovery after key deletion | Delete `vel:30d` & `feat`, rebuild from PG, republish | Exact parity `(rec_c, rec_s, rec_m) == (on_c2, on_s2, on_m2)` | `VERIFIED` |
| 16 | Mean precision (`(sum_minor / 100.0) / count`) | `pytest.approx(rel=1e-12, abs=1e-9)` | Exact parity | `VERIFIED` |

---

## 6. Sub-Second vs. Second Boundary Analysis

- `ml/src/aegis_ml/features/stage_3_4_2_features.py` (`L140-143`) truncates timestamps to integer seconds (`_epoch_s`) and evicts events where `t_s - WINDOW_30D_S >= event_s`.
- `redis_generations.py` (`L698`) and `READ_ACTIVE_FEATURES_LUA` (`redis_reader.py` `L89-110`) store and query scores in integer microseconds (`ts_us`).
- **Implication:** For transactions within 1 second of the 30-day boundary (`t_now - 30d +/- <1s`), `stage_3_4_2_features.py` operates at 1-second resolution whereas Redis `vel:30d` operates at 1-microsecond resolution.

---

## 7. Point-in-Time (PIT) & Generation Frontier Semantics

- `build_and_verify_generation()` builds `vel:30d` with `occurred_at > committed_ts - 30d`.
- When a newer transaction advances `committed_ts` (e.g., to `t_now + 10s`), older transactions near `t_now - 30d` (such as `t_now - 30d + 1us`) are pruned from `vel:30d` because `t_now - 30d + 1us <= (t_now + 10s) - 30d`.
- Therefore, online `vel:30d` is PIT-exact for `current_ts >= committed_ts` (live authorization), while historical retro-queries at `current_ts < committed_ts` only reflect events within `(committed_ts - 30d, current_ts)`.

---

## 8. `device_id` Missingness & Conflation Audit

| Case | `device_id` | `device_accounts_7d` (Online) | `device_accounts_7d` (Offline) | `distinct_devices_24h` (Online & Offline) | Status |
|---|---|---|---|---|---|
| Missing device | `None` | `0.0` (`redis_reader.py:244-245`, `online_features.py:137-153`) | `0.0` (`offline.py:223-227`) | `0.0` | `VERIFIED` |
| Valid first-seen device | `dev_valid` (1st txn) | `1.0` | `1.0` | `0.0` (0 *prior* devices in 24h) | `VERIFIED` |
| Valid shared device | `dev_valid` (2nd acct) | `2.0` | `2.0` | `0.0` | `VERIFIED` |

- **Semantic Conflation Finding:**
  1. `device_accounts_7d` cleanly distinguishes `device_id=None` (`0.0`) from a valid first-seen device (`1.0`).
  2. `distinct_devices_24h` emits `0.0` both when `device_id=None` AND when a valid `device_id` is present on an account's first transaction in 24h, conflating missingness with zero prior device diversity.

---

## 9. Regression & Audit Test Execution Evidence

**Command:**
```bash
DATABASE_URL=postgresql+psycopg://aegis:aegis@localhost:5432/aegisflow \
REDIS_URL=redis://localhost:6379/0 \
PYTHONPATH=ml/src:services/ingestion/src \
.venv-m2/bin/pytest \
  tests/m3/unit/test_m3_b2_parity_and_device_audit.py \
  tests/m3/unit/test_m3_stage_3_4_2_features.py \
  tests/m3/unit/test_m3_phase7_parity.py \
  tests/m3/unit/test_m3_phase8_m4_integration.py \
  tests/m3/integration/test_m4_live_e2e.py \
  tests/m2/api -v
```

**Observed Result:**
- `31 passed, 937 warnings in 39.71s` (exit code `0`)
  - `tests/m3/unit/test_m3_b2_parity_and_device_audit.py`: `2 passed`
  - `tests/m3/unit/test_m3_stage_3_4_2_features.py`: `6 passed`
  - `tests/m3/unit/test_m3_phase7_parity.py`: `4 passed`
  - `tests/m3/unit/test_m3_phase8_m4_integration.py`: `6 passed`
  - `tests/m3/integration/test_m4_live_e2e.py`: `3 passed`
  - `tests/m2/api`: `10 passed`

---

## 10. Recommendations (Non-Implementing Audit Output)

1. **B2 Online Reader Extension (when authorized):** Extend `read_active_features()` in `redis_reader.py` to parse `amount_minor` from `res[7]` (`vel:30d` ZSET members `{txn_id}|{ts_us}|{amount_minor}`) and return `prior_txn_count_30d`, `prior_amount_sum_minor_30d`, and `prior_amount_mean_30d` (`/ 100.0`).
2. **Sub-Second Alignment:** Align offline `stage_3_4_2_features.py` 30-day window comparison to microsecond precision (`ts_us`) or document the 1-second vs. 1-microsecond tolerance if B2 is promoted.
3. **Device Missingness Indicator:** If `device_id` signals are used in a future manifest, consider an explicit `has_device_id` indicator so models do not conflate `device_id=None` with `0` prior devices in `distinct_devices_24h=0.0`.
