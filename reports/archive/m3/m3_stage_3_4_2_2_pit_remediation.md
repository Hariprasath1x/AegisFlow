# AegisFlow M3 — Stage 3.4.2.2: Equal-Timestamp Point-in-Time Remediation & Development Revalidation

**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models`  
**Baseline HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`  
**Scope:** Track A equal-timestamp point-in-time (PIT) remediation, historical calculator verification, Welford minor-unit parity proof, `F13` semantic clarification, and development-only revalidation.  
**X_test Policy:** Strictly untouched (`X_test` was never loaded, scored, or evaluated).

---

## 1. Executive Summary

Stage 3.4.2.2 remediates the equal-timestamp point-in-time (PIT) defect identified in the Stage 3.4.2.1 integrity audit across both `compute_stage_3_4_2_behavioral_features()` (`ml/src/aegis_ml/features/stage_3_4_2_features.py`) and `compute_strictly_prior_entity_stats()` (`ml/src/aegis_ml/features/stage_3_4_1_features.py`, features `F02`/`F03`). Both calculators now enforce strict `ts < t` semantics via timestamp-grouped two-pass processing: all transactions sharing an identical timestamp `t_curr` read exclusively from state committed at `ts < t_curr` before the group's transactions are committed to entity state.

All 8 Stage 3.4.2 Track A development-only experiments were revalidated under an isolated MLflow experiment (`aegisflow-m3-stage-3-4-2-2-pit-remediation`, experiment ID `4`) and isolated artifact root (`artifacts/fraud/stage_3_4_2_2/`). `A4_plus_B3_dispersion` (LightGBM, 29 features) remains the top Track A candidate and improved slightly from `0.36487` to `0.36525` validation PR-AUC (`+0.00039`), with threshold recall rising from `0.11633` to `0.14541` (`FPR = 0.00943`, `ECE = 0.00652`). All M3 mandatory acceptance gates remain strictly enforced; no model is promoted.

---

## 2. Root Cause of Equal-Timestamp Defect

Previously, both `compute_stage_3_4_2_behavioral_features()` and `compute_strictly_prior_entity_stats()` sorted rows by `(entity, ts, transaction_id)` and iterated row-by-row in a single pass, reading prior state and immediately updating entity state on each row. When two or more transactions for the same `benchmark_entity_id` shared an exact timestamp `t_curr`:
1. The first transaction in `transaction_id` tie-break order saw `ts < t_curr`.
2. Subsequent transactions at the exact same `t_curr` saw earlier same-timestamp transactions (`ts == t_curr`), violating strict `ts < t` PIT semantics and making feature values depend on arbitrary `transaction_id` tie-breaking.

---

## 3. Timestamp-Grouped Strict `ts < t` Fix (`stage_3_4_2_features.py` & `stage_3_4_1_features.py`)

Both functions were updated to sort deterministically by `["_ts_ns", "_pos"]` (using `kind="mergesort"`) and process each entity in contiguous timestamp groups `[i, j)` where all rows in `[i, j)` share `ts_ns == t_curr`:
1. **Eviction / Read (Pass 1):** Expired sliding-window entries (`1h`, `7d`, `30d`) are evicted once for `t_curr`, and every row in `[i, j)` is scored solely from the pre-group entity state (`ts < t_curr`).
2. **State Commit (Pass 2):** After all rows in `[i, j)` are scored, every row in `[i, j)` is appended to the entity's deques/counters/Welford/max accumulators.
3. **Output Order:** Results are restored to the caller's original DataFrame index order.

---

## 4. Historical Calculator Audit (`F02` / `F03` and M2 `offline.py`)

- **`compute_strictly_prior_entity_stats()` (`F02` `prior_txn_count`, `F03` `amount_to_prior_mean_ratio`):** Confirmed to have the identical single-pass equal-timestamp defect; remediated with the same timestamp-grouped two-pass algorithm (`ts < t`).
- **M2 `offline.py` (`_compute_account_stats`):** Audited and left untouched to preserve frozen M2 parity contracts.

---

## 5. Regression Test Suite & Invariants Verified (Workstream B)

Updated `tests/m3/unit/test_m3_stage_3_4_1_features.py` and `tests/m3/unit/test_m3_stage_3_4_2_features.py` to enforce strict `ts < t` equal-timestamp isolation and added `test_equal_timestamp_pit_invariants_and_permutations`, covering:
- Cold-start equal-timestamp bursts (all simultaneous rows see zero counts/sums and `NaN` ratios/stds).
- Non-cold-start equal-timestamp bursts (all simultaneous rows see identical prior state from `ts < t_curr`, never each other).
- Multi-window boundary transitions (`1h`, `7d`, `30d`) and expanding Welford/max state after `30d` expiration.
- Zero-variance handling (`prior_amount_std == 0.0` when prior amounts are identical).
- Entity isolation across concurrent entities.
- Permutation invariance under reversed `transaction_id` values and reversed DataFrame row order.
- Future-row modification invariance (no future leakage).

---

## 6. Welford Minor-Unit Parity Proof (Workstream C)

M2 `ml/src/aegis_ml/features/offline.py` (`_compute_account_stats`) computes online Welford variance `w_M2` in minor units (`amount_minor = round(amount * 100)`), whereas Stage 3.4.2 `B3` (`prior_amount_std`) reports sample standard deviation (`ddof=1`) in major units (`sqrt(w_M2 / (n - 1)) / 100.0`). Added `test_welford_minor_unit_parity_with_m2_offline` verifying that `(amount - prior_mean) / prior_amount_std` matches M2's `amount_zscore` to machine precision (`rel=1e-9, abs=1e-12`).

---

## 7. `F13` Semantic Documentation (Workstream D)

Preserved the canonical feature key `prior_velocity_ratio_1h_to_7d` (`F13`) and documented in `ml/src/aegis_ml/features/stage_3_4_2_features.py` that it represents a **short-window concentration ratio** (`prior_count_1h / prior_count_7d`, returning `0.0` when `prior_count_7d == 0`), not a rate-normalized velocity ratio.

---

## 8. Development-Only Revalidation Results (Workstream E)

All 8 Stage 3.4.2 experiments were re-run on mature development partitions only (`X_fit`: 153,068 rows / 4,087 pos; `X_val`: 20,409 rows / 796 pos; `X_cal_fit`: 20,409 rows / 815 pos; `X_thresh`: 10,205 rows / 447 pos) under `aegisflow-m3-stage-3-4-2-2-pit-remediation` (exp `4`):

| Exp ID | Model | Feats | Manifest SHA | 3.4.2 Val PR-AUC | 3.4.2.2 Val PR-AUC | Δ PR-AUC | Val ROC-AUC | Trees | Frozen Thr | Thresh Recall | Thresh FPR | Thresh ECE | MLflow Run ID |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `A4_baseline` | LightGBM | 28 | `4764f50765c132bc` | 0.33046 | 0.33046 | +0.00000 | 0.85307 | 128 | 0.37594 | 0.10738 | 0.00594 | 0.00490 | `60fcd5c9ea6d4bdeb08989130ad4cff1` |
| `A4_plus_F13_velocity_ratio` | LightGBM | 29 | `99cdbbb32e102928` | 0.35019 | 0.35019 | +0.00000 | 0.85822 | 188 | 0.43636 | 0.14318 | 0.00994 | 0.00709 | `16a127e98d904b35840115f460e7c546` |
| `A4_plus_B2_30d_rolling` | LightGBM | 31 | `5ca9c98477520da8` | 0.34162 | 0.34162 | +0.00000 | 0.85613 | 179 | 0.36364 | 0.07830 | 0.00328 | 0.00674 | `dff3931f4dd94243a1856ee04eb91cae` |
| `A4_plus_B3_dispersion` | LightGBM | 29 | `625f82995a3bfd2e` | 0.36487 | **0.36525** | +0.00039 | 0.85689 | 241 | 0.33333 | 0.14541 | 0.00943 | 0.00652 | `5efcbc1b662e4b4997ee2a8dac8d4950` |
| `A4_plus_B4_prior_max_ratio` | LightGBM | 29 | `69a89866980fd41c` | 0.34396 | 0.34396 | +0.00000 | 0.85782 | 196 | 0.29412 | 0.13423 | 0.00943 | 0.00768 | `e426cc359fbd4f60bfe9c4c5ebd7b68a` |
| `A4_v2_all_behavioral` | LightGBM | 34 | `b0ca1ff29bd78235` | 0.34080 | 0.34080 | +0.00000 | 0.85446 | 113 | 0.35443 | 0.15213 | 0.00861 | 0.00647 | `d0ddafb2b70340c0aea3db36b8017d14` |
| `A4_baseline_xgb` | XGBoost | 28 | `4764f50765c132bc` | 0.28324 | 0.28324 | +0.00000 | 0.84056 | 155 | 0.40000 | 0.04922 | 0.00215 | 0.00786 | `9cdde5d3cd7b4cad950e37ac898b7485` |
| `A4_v2_all_behavioral_xgb` | XGBoost | 34 | `b0ca1ff29bd78235` | 0.30413 | 0.31011 | +0.00598 | 0.83986 | 184 | 0.47368 | 0.04698 | 0.00133 | 0.00752 | `e7c2f2290b184333ba8b334e2239618f` |

---

## 9. Impact Assessment on Prior Conclusions

Because equal-timestamp transactions on the same `benchmark_entity_id` are rare in IEEE-CIS, removing same-timestamp leakage left 6 of 8 runs identical to 5 decimal places and slightly improved both `A4_plus_B3_dispersion` (LightGBM: `0.36487` → `0.36525`) and `A4_v2_all_behavioral_xgb` (XGBoost: `0.30413` → `0.31011`). The Stage 3.4.2 Track A conclusion is unchanged: `A4_plus_B3_dispersion` (LightGBM) is the strongest production-mappable behavioral candidate on development validation (`0.36525` PR-AUC vs `0.33046` `A4_baseline` and `0.28834` Stage 3.3 `exp_04_spw_1_0`).

---

## 10. Verification & Test Suite Results (Workstream F)

- **Targeted Stage 3.4.1 & 3.4.2 PIT Tests:** `MPLBACKEND=Agg PYTHONPATH=ml/src:. .venv-m2/bin/pytest tests/m3/unit/test_m3_stage_3_4_2_features.py tests/m3/unit/test_m3_stage_3_4_1_features.py -v` → **12 passed** in `2.57s`.
- **M2 Parity Suite:** `PYTHONPATH="ml/src:services/ingestion/src:tests" .venv-m2/bin/pytest tests/m2/unit/test_m2_parity.py -v` → **3 passed, 1 skipped** (`test_offline_online_parity_real_redis` skipped without live Redis) in `8.01s`.
- **Full M3 Unit Suite:** `MPLBACKEND=Agg PYTHONPATH=ml/src:. .venv-m2/bin/pytest tests/m3/unit/ -v` → **300 passed** in `235.23s (0:03:55)`.

---

## 11. Artifact & MLflow Inventory

- **New MLflow Experiment:** `aegisflow-m3-stage-3-4-2-2-pit-remediation` (ID `4`) in `.mlflow_isolated/mlflow.db`.
- **New Artifact Root:** `artifacts/fraud/stage_3_4_2_2/` containing per-experiment subdirectories and `artifacts/fraud/stage_3_4_2_2/ablation_summaries.json`.
- **Preserved Historical Artifacts & Experiments:** All Stage 3, 3.3, 3.4.1, and 3.4.2 (`artifacts/fraud/stage_3_4_2/`, MLflow exp `3`) artifacts and runs remain completely untouched.

---

## 12. Preserved Boundaries & Safety Guarantees

- `X_test` was never loaded, scored, or evaluated.
- Frozen M2 contracts, `params.yaml`, and historical reports/artifacts were not modified.
- No Git staging, commits, pushes, tags, or model promotion were performed.

---

## 13. Readiness & Next-Step Recommendation

Stage 3.4.2.2 equal-timestamp PIT remediation and development revalidation are complete. Recommended next step: proceed to M3/M4 source-contract integration or Track A feature-expansion planning using `A4_plus_B3_dispersion` (`0.36525` dev val PR-AUC) as the reference production-mappable candidate, keeping `X_test` frozen until a candidate clears development acceptance gates.
