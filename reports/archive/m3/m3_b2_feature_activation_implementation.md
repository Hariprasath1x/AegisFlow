# AegisFlow — M3 B2 Feature Activation & Online/Offline Parity Implementation Report

**Status:** Complete & Verified (`65 passed` across B2 activation, parity, training, M4 scoring, and M2 regression suites; exit code `0`)  
**Branch / HEAD:** `feature/m3-fraud-models` @ `6e235602d1dd84723cc378d2df8553255bfd52da` (no Git commit/push/stage operations performed)  
**Frozen M2:** `/Users/hariprasathc/Projects/aegisflow-release-m2` (`release/m2` @ `db30d9fc8c457016bb64b39d13797453d8bb74a6`, untouched)

---

## 1. Implementation Summary

Activated the 30-day rolling behavioural **B2** features (`prior_txn_count_30d`, `prior_amount_sum_minor_30d`, `prior_amount_mean_30d`) under the separately versioned **`mvp_prod_v2_extended`** (`26` features, `extended_train`) contract while preserving **`mvp_prod_v2_core`** (`23` features, `core_train`) unchanged. Both online (`vel:30d` via `READ_ACTIVE_FEATURES_LUA` + `_parse_vel_30d_members()`) and offline (`stage_3_4_2_features.py` + `build_extended_matrix()`) now evaluate the strict open interval $(t - 30\text{d}, t)$ at exact microsecond (`ts_us`) resolution with zero Redis schema changes and zero PostgreSQL hot-path queries.

---

## 2. ADR-0006 §16 Changes

- Updated [docs/adr/0006-m3-production-feature-identity-contract.md](file:///Users/hariprasathc/Projects/aegisflow/docs/adr/0006-m3-production-feature-identity-contract.md#L414-L421) (§16):
  - Documented owner approval (`2026-12-04`) to retain `mvp_prod_v2_core` (`23` features) unchanged and activate `mvp_prod_v2_extended` (`26` features, `extended_train`) appending `prior_txn_count_30d`, `prior_amount_sum_minor_30d`, and `prior_amount_mean_30d` (major units, `NaN` on empty history).
  - Documented canonical microsecond `(t - 30d, t)` window semantics across online and offline paths.
  - Preserved `device_id=None` -> `0.0` missingness semantics unchanged, deferring missing-device vs. zero-prior-device disambiguation as a separate future modelling/contract decision.

---

## 3. Exact Core and Extended Manifest Definitions

Defined in [ml/src/aegis_ml/features/prod_contract.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/features/prod_contract.py#L27-L85):

- **`mvp_prod_v2_core` (`23` ordered features, `training_manifest = "core_train"`):**
  1–14: `txn_count_1m`, `amount_sum_minor_1m`, `txn_count_1h`, `amount_sum_minor_1h`, `txn_count_24h`, `amount_sum_minor_24h`, `txn_count_7d`, `amount_sum_minor_7d`, `distinct_devices_24h`, `device_accounts_7d`, `amount_zscore`, `seconds_since_prev`, `hour_of_day`, `day_of_week`  
  15–18: `amount`, `log_amount`, `amount_cents`, `cat__channel`  
  19–23: `prior_txn_count`, `amount_to_prior_mean_ratio`, `prior_velocity_ratio_1h_to_7d`, `prior_amount_std`, `amount_to_prior_max_ratio`
- **`mvp_prod_v2_extended` (`26` ordered features, `training_manifest = "extended_train"`):**
  Features 1–23 above, followed by:  
  24. `prior_txn_count_30d` (integer transaction count)  
  25. `prior_amount_sum_minor_30d` (integer minor currency units)  
  26. `prior_amount_mean_30d` (major currency units `(sum_minor / 100.0) / count`, `NaN` offline / `null` on JSON wire when `prior_txn_count_30d == 0`)

---

## 4. Source Files Changed and Why

| File | Purpose of Change |
|---|---|
| [docs/adr/0006-m3-production-feature-identity-contract.md](file:///Users/hariprasathc/Projects/aegisflow/docs/adr/0006-m3-production-feature-identity-contract.md#L414-L421) | Record approved `mvp_prod_v2_extended` activation, microsecond `(t - 30d, t)` semantics, and unchanged device missingness in §16. |
| [ml/src/aegis_ml/features/stage_3_4_2_features.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/features/stage_3_4_2_features.py#L53-L195) | Upgrade 1h/7d/30d window eviction from `_epoch_s` (integer seconds) to `_ts_us = ts_ns // 1_000` (microseconds) for exact online/offline sub-second parity. |
| [ml/src/aegis_ml/features/prod_contract.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/features/prod_contract.py#L27-L348) | Add `EXTENDED_FEATURE_SCHEMA_VERSION`, `MVP_PROD_V2_EXTENDED_FEATURES`, `SUPPORTED_PROD_MANIFESTS`, `get_prod_manifest()`, `build_extended_matrix()`, and `feature_schema_version` support in `build_core_matrix()` / `compute_online_core_features()`. |
| [services/ingestion/src/ingestion/redis_reader.py](file:///Users/hariprasathc/Projects/aegisflow/services/ingestion/src/ingestion/redis_reader.py#L124-L378) | Add fail-closed `_parse_vel_30d_members()` on `res[7]`, populate B2 fields on `ActiveGenerationSnapshot`, and support `feature_schema_version` (`mvp_prod_v2_core` / `mvp_prod_v2_extended`) in `assemble_online_core_vector()`. |
| [services/ingestion/src/ingestion/config.py](file:///Users/hariprasathc/Projects/aegisflow/services/ingestion/src/ingestion/config.py#L44-L47) | Add `FEATURE_SCHEMA_VERSION` setting (defaults to `"mvp_prod_v2_core"`). |
| [services/ingestion/src/ingestion/api/routes.py](file:///Users/hariprasathc/Projects/aegisflow/services/ingestion/src/ingestion/api/routes.py#L234-L240) | Pass `feature_schema_version=config.FEATURE_SCHEMA_VERSION` to `assemble_online_core_vector()`. |
| [ml/src/aegis_ml/training/train_fraud.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/training/train_fraud.py#L32-L276) | Support `--manifest mvp_prod_v2_extended` and `SUPPORTED_PROD_MANIFESTS` in `prepare()` and `main()`. |
| [services/transaction_scorer/src/registry_loader.py](file:///Users/hariprasathc/Projects/aegisflow/services/transaction_scorer/src/registry_loader.py#L5-L70) | Use `get_prod_manifest(os.getenv("SERVING_FEATURE_SCHEMA_VERSION", FEATURE_SCHEMA_VERSION))` when loading/validating MLflow bundles. |
| [services/transaction_scorer/src/schemas.py](file:///Users/hariprasathc/Projects/aegisflow/services/transaction_scorer/src/schemas.py#L34-L74) | Preserve Python `int` in `ScoreRequest.features` (`dict[str, int \| float \| None]`) and `np.int64` in `validate_and_build_feature_df()` for `prior_txn_count_30d` and `prior_amount_sum_minor_30d`. |
| [tests/m3/unit/test_m3_b2_activation.py](file:///Users/hariprasathc/Projects/aegisflow/tests/m3/unit/test_m3_b2_activation.py) | New test suite covering 23/26 manifest gates, integer types & $>2^{53}$ minor-sum precision, malformed `vel:30d` fail-closed checks, sub-second boundaries, parity, and recovery. |

---

## 5. Online B2 Calculation Details

- `READ_ACTIVE_FEATURES_LUA` in [redis_reader.py](file:///Users/hariprasathc/Projects/aegisflow/services/ingestion/src/ingestion/redis_reader.py#L89-L110) queries `vel:30d` via `ZRANGEBYSCORE` with strict open bounds `'(' .. (current_ts_us - 2_592_000_000_000)` to `'(' .. current_ts_us` and returns matching `{txn_id}|{ts_us}|{amount_minor}` members in `res[7]`.
- `_parse_vel_30d_members()` ([redis_reader.py](file:///Users/hariprasathc/Projects/aegisflow/services/ingestion/src/ingestion/redis_reader.py#L152-L185)) splits each member on `|`, validates 3 non-empty fields, integer `ts_us`, and positive integer `amount_minor > 0` (raising `ActiveGenerationError("MALFORMED_VEL_MEMBER")` fail-closed otherwise), deduplicates by `txn_id`, sums integer `amount_minor`, and computes `(sum_minor / 100.0) / count` (`float("nan")` when `count == 0`).
- `assemble_online_core_vector()` converts `NaN` to `None` (`null` on JSON wire) per ADR-0006 §12 when `feature_schema_version == "mvp_prod_v2_extended"`.

---

## 6. Offline B2 Calculation Details

- `compute_stage_3_4_2_behavioral_features()` ([stage_3_4_2_features.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/features/stage_3_4_2_features.py#L76-L195)) processes transactions sorted by `(_ts_ns, _pos)` in two passes per timestamp group (scoring from strictly prior state before updating state):
  - Evicts entries where `event_ts_us <= current_ts_us - WINDOW_30D_US`.
  - Computes `prior_txn_count_30d = int(c30)` (`np.int64`), `prior_amount_sum_minor_30d = int(s30)` (`np.int64`), and `prior_amount_mean_30d = float((s30 / 100.0) / c30)` (`np.float64`, `NaN` when `c30 == 0`).
- `build_extended_matrix()` / `build_core_matrix(..., manifest_name="mvp_prod_v2_extended")` ([prod_contract.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/features/prod_contract.py#L149-L270)) returns the exact 26 ordered columns with `np.int64` for `prior_txn_count_30d` and `prior_amount_sum_minor_30d`, and `np.float64` for `prior_amount_mean_30d` and all 23 core columns.

---

## 7. Canonical Timestamp and Window-Boundary Semantics

1. **Canonical 30-day rule:** Strict open interval $(t_{\mu s} - 30 \times 86{,}400 \times 10^6,\ t_{\mu s})$ in UTC microseconds.
2. **Lower 30d boundary ($t_e = t - 30\text{d}$):** Strictly excluded online (`ZRANGEBYSCORE` `'(' ..`) and offline (`<= cutoff_30d_us` eviction).
3. **Equal timestamp ($t_e = t$):** Strictly excluded online (`'(' .. ts_us`) and offline (Pass 1 before Pass 2).
4. **Sub-second timestamps:** Evaluated at exact microsecond precision (`ts_us`) in both online Redis and offline `stage_3_4_2_features.py` without second truncation.
5. **Late arrivals & active frontier:** `admit_with_group_lifecycle()` preserves `SKIPPED_LATE` for `ts < active_frontier_ts` or `ts == committed_ts` / `sealing_ts`; `build_and_verify_generation()` prunes `vel:30d` relative to `committed_ts`.

---

## 8. Runtime Type & Online/Offline Parity Evidence

| Stage / Component | `prior_txn_count_30d` | `prior_amount_sum_minor_30d` | `prior_amount_mean_30d` |
|---|---|---|---|
| `stage_3_4_2_features.py` | `np.int64` | `np.int64` | `np.float64` (`NaN` if empty) |
| `prod_contract.py` (`build_core_matrix` / `build_extended_matrix`) | `np.int64` | `np.int64` | `np.float64` (`NaN` if empty) |
| `redis_reader.py` (`ActiveGenerationSnapshot` / `_parse_vel_30d_members`) | `int` | `int` | `float` (`NaN` if empty) |
| `redis_reader.py` (`assemble_online_core_vector` wire) | `int` | `int` | `float` (`None` if empty) |
| `schemas.py` (`ScoreRequest` / `validate_and_build_feature_df`) | `int` / `np.int64` | `int` / `np.int64` | `float` / `np.float64` (`NaN` if `None`) |

Verified in [test_m3_b2_activation.py](file:///Users/hariprasathc/Projects/aegisflow/tests/m3/unit/test_m3_b2_activation.py#L265-L410):
- Empty history: `count=0` (`int` / `np.int64`), `sum=0` (`int` / `np.int64`), `mean=None` (wire) / `NaN` (snapshot & offline).
- Large minor-unit sum trace (`9_007_199_254_740_993 = 2^53 + 1`, `test_b2_large_minor_unit_sum_beyond_float53_not_rounded`):

| Stage | Observed Value | Runtime Type / Dtype | Float Conversion? |
|---|---|---|---|
| 1. Redis member parsing (`_parse_vel_30d_members`) | `9007199254740993` | `int` | No (exact) |
| 2. `ActiveGenerationSnapshot` | `9007199254740993` | `int` | No (exact) |
| 3. Online vector + JSON round-trip (`assemble_online_core_vector`) | `9007199254740993` | `int` | No (exact) |
| 4. `ScoreRequest` parsing | `9007199254740993` | `int` | No (exact) |
| 5. `validate_and_build_feature_df()` (`df["prior_amount_sum_minor_30d"].iloc[0]`) | `9007199254740993` | `np.int64` (`int64`) | No (exact) |
| 6. Model-input conversion (`predict_proba(df)` inside XGBoost / LightGBM) | `9007199254740992.0` (`float64`) / `9007199000000000.0` (`float32`) | `np.float64` / `np.float32` | Yes (library-internal quantization $> 2^{53}$ / $> 2^{24}$) |

  - **Assessment:** Exact integer precision (`9_007_199_254_740_993`) is preserved across all application-level structures (Stages 1–5). Quantization occurs only inside the tree-booster C/array conversion at Stage 6, which is acceptable for the model contract because production `transactions.amount` (`max_digits=14, decimal_places=2`) requires $> 9{,}007$ maximum-size transactions in 30 days to exceed $2^{53}$ and tree splits bin continuous values far coarser than 1 minor unit at that scale. *(Note: pandas `df.iloc[0]["col"]` row-wise slicing upcasts mixed-dtype DataFrames to `float64`; column-first indexing `df["col"].iloc[0]` preserves `np.int64`.)*
- Sub-second boundary (`t_now = 12:00:00.200000`, `tx_subsec_in = t_now - 30d + 600ms`, `tx_exact = t_now - 30d`, `tx_out = t_now - 30d - 1us`), duplicate `txn_id`, account isolation (`acc_2`), `SKIPPED_LATE`, and `CurrencyMismatchError`: online and offline both return `prior_txn_count_30d == 2` (`int` / `np.int64`), `prior_amount_sum_minor_30d == 10000` (`int` / `np.int64`), `prior_amount_mean_30d == 50.0` (`float` / `np.float64`, `pytest.approx(rel=1e-12, abs=1e-9)`).
- Generation recovery after deleting `vel:30d` and `feat` in Redis: rebuilt generation matches pre-loss B2 values identically.

---

## 9. Training and Scoring Integration Evidence

Verified in `test_extended_manifest_contract_and_model_compatibility_gates` ([test_m3_b2_activation.py](file:///Users/hariprasathc/Projects/aegisflow/tests/m3/unit/test_m3_b2_activation.py#L134-L240)):
- `mvp_prod_v2_core` (`23` features) and `mvp_prod_v2_extended` (`26` features) have distinct `manifest_sha256` and ordered feature lists.
- `validate_model_manifest_compatibility()` and `load_model_bundle()` fail closed when a `core` model is loaded against `extended` serving manifest or vice versa.
- `validate_and_build_feature_df()` fails closed when a 23-feature vector is passed to a 26-feature model or vice versa.
- `train_fraud.prepare({"feature_manifest": "mvp_prod_v2_extended", ...})` produces exact 26-column `X_fit` and `X_test`.

---

## 10. Device-Missingness Behavior Confirmation

- Unchanged: `device_id=None` continues to produce `0.0` for `device_accounts_7d` and `distinct_devices_24h` online and offline (confirmed by `test_m3_b2_parity_and_device_audit.py::test_device_missingness_online_offline_parity_and_conflation`).
- Missing-device vs. zero-prior-device disambiguation remains a separate future modelling/contract decision.

---

## 11. Test Commands and Complete Results

### Focused B2 Suites
```bash
DATABASE_URL=postgresql+psycopg://aegis:aegis@localhost:5432/aegisflow \
REDIS_URL=redis://localhost:6379/0 \
PYTHONPATH=ml/src:services/ingestion/src \
.venv-m2/bin/pytest \
  tests/m3/unit/test_m3_b2_activation.py \
  tests/m3/unit/test_m3_b2_parity_and_device_audit.py \
  tests/m3/unit/test_m3_stage_3_4_2_features.py -v
```
- **Result:** `12 passed, 16 warnings in 3.31s` (exit code `0`).

### Complete 8-Suite Regression
```bash
DATABASE_URL=postgresql+psycopg://aegis:aegis@localhost:5432/aegisflow \
REDIS_URL=redis://localhost:6379/0 \
PYTHONPATH=ml/src:services/ingestion/src \
.venv-m2/bin/pytest \
  tests/m3/unit/test_m3_b2_activation.py \
  tests/m3/unit/test_m3_b2_parity_and_device_audit.py \
  tests/m3/unit/test_m3_stage_3_4_2_features.py \
  tests/m3/unit/test_m3_phase7_parity.py \
  tests/m3/unit/test_m3_phase8_m4_integration.py \
  tests/m3/unit/test_m3_train_fraud.py \
  tests/m3/integration/test_m4_live_e2e.py \
  tests/m2/api -v
```

- **Result:** `65 passed, 957 warnings in 75.71s (0:01:15)` (exit code `0`).

---

## 12. Regression Results

- `tests/m3/unit/test_m3_b2_activation.py`: `4 passed`
- `tests/m3/unit/test_m3_b2_parity_and_device_audit.py`: `2 passed`
- `tests/m3/unit/test_m3_stage_3_4_2_features.py`: `6 passed`
- `tests/m3/unit/test_m3_phase7_parity.py`: `4 passed`
- `tests/m3/unit/test_m3_phase8_m4_integration.py`: `6 passed`
- `tests/m3/unit/test_m3_train_fraud.py`: `30 passed`
- `tests/m3/integration/test_m4_live_e2e.py`: `3 passed`
- `tests/m2/api`: `10 passed`
- **Aggregate:** `65 passed` (`0` failed, `0` skipped)

---

## 13. Known Limitations and Unresolved Issues

1. **Historical Retro-Query Limitation (Redis `vel:30d` Retention):** `build_and_verify_generation()` prunes `vel:30d` relative to `committed_ts` (`occurred_at > committed_ts - 30d`). Live authorization scoring (`current_ts >= committed_ts`) is exact; however, Redis `vel:30d` does **not** retain events older than `committed_ts - 30d` and cannot reconstruct arbitrary historical B2 windows for `current_ts < committed_ts` (historical/offline evaluation must use `build_extended_matrix()` against durable event history). No Redis retention redesign is part of this task.
2. **Device Missingness Conflation:** `distinct_devices_24h = 0.0` still conflates `device_id=None` with `0` prior devices in 24h (explicitly out of scope for this task).
3. **No Automatic Retraining/Promotion:** Per task scope, no production model was retrained or promoted; existing promotion gates and MLflow aliases remain unchanged.

---

## 14. Explicit Acceptance Checklist

| # | Criterion | Status |
|---|---|---|
| 1 | ADR-0006 §16 documents approved extended-manifest activation | `PASS` |
| 2 | Original 23-feature `mvp_prod_v2_core` contract unchanged | `PASS` |
| 3 | Extended `mvp_prod_v2_extended` manifest contains exact 26 ordered features | `PASS` |
| 4 | All three B2 features calculated online from `vel:30d` (`int`, `int`, `float`) | `PASS` |
| 5 | All three B2 features calculated offline (`int64`, `int64`, `float64`) | `PASS` |
| 6 | Online/offline parity demonstrated including sub-second, boundary, and $>2^{53}$ integer sum scenarios | `PASS` |
| 7 | Point-in-time correctness (`ts < t`) demonstrated | `PASS` |
| 8 | Training and scoring enforce exact manifest compatibility (23 vs 26 fail-closed) | `PASS` |
| 9 | Existing device-missingness behavior unchanged | `PASS` |
| 10 | Existing M3/M4 architecture and promotion gates intact | `PASS` |
| 11 | All 65 required unit, integration, parity, training, M4, and M2 regression tests pass | `PASS` |
| 12 | No unrelated or frozen M2 changes introduced | `PASS` |
