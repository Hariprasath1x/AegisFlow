# AegisFlow M3 — Stage 3.4.2 (Track A): Production-Mappable Behavioral Feature Expansion & Source-Contract Hardening

**Date:** November 30, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models`  
**Baseline HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`  
**MLflow Experiment:** `aegisflow-m3-stage-3-4-2-production-features` (`sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db`)  
**Track:** Track A only (production-mappable behavioral features; zero Vesta `C/D/V/M/card2/card3` fields).  
**Scope:** Development-only experiments (`X_fit`, `X_val`, `X_cal_fit`, `X_thresh`). **`X_test` was never evaluated.**

---

## 1. Executive Summary

Stage 3.4.2 extended the `A4_production_mappable_v1` baseline (28 features, `X_val` PR-AUC = `0.33046`) with strictly prior (`include_current=False`) behavioral features and hardened the raw CSV data-access boundary via bounded chunked filtering.

- **Exact `A4` Reproduction:** `A4_baseline` reproduced `X_val` PR-AUC = **`0.33046`** and ROC-AUC = **`0.85307`** (`128` trees), confirming parity with Stage 3.4.1.
- **Top Individual Improvement (`A4_plus_B3_dispersion` / `prior_amount_std`):** Improved `X_val` PR-AUC from `0.33046` to **`0.36487`** (**`+0.03441`**, +10.4% relative over `A4`, and `+0.07755` over `A0` 22-feature baseline).
- **Top `X_thresh` Recall (`A4_v2_all_behavioral`):** Improved `X_thresh` recall (selection-partition metric at $\le 1\%$ FPR) from `0.10738` to **`0.15213`** (`X_val` PR-AUC = `0.34080`), while `F13` (`prior_velocity_ratio_1h_to_7d`) achieved `X_val` PR-AUC = **`0.35019`** (`X_thresh` recall = `0.14318`).
- **Stage 3.4.2 Acceptance Decision:** **ACCEPTED** as a completed development-only feature-expansion stage. No model was promoted or evaluated on `X_test`.

---

## 2. Repository Baseline & Final State

- **Branch / HEAD:** `feature/m3-fraud-models` at `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`.
- **Created Files:**
  - `ml/src/aegis_ml/features/stage_3_4_2_features.py`
  - `ml/src/aegis_ml/training/stage_3_4_2_experiments.py`
  - `tests/m3/unit/test_m3_stage_3_4_2_features.py`
  - `artifacts/fraud/stage_3_4_2/` (`ablation_summaries.json` + 8 run directories)
- **Preserved:** Frozen M2 contracts (`definitions.py`, `offline.py`, `online_features.py`), Stage 3/3.3/3.4.1 artifacts, `params.yaml`, and all MLflow runs.

---

## 3. Source-Contract Audit (A4 + Stage 3.4.2 Behavioral Candidates)

| Feature | Business Meaning | Source Fields | Entity Key & Production Status | Window / PIT | Missing / Cold-Start | M2/M4 Compatibility & Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `F01` `has_identity_record` | Identity payload present | `TransactionID` join | `transaction_id` | Stateless | `0` / `1` | Requires production identity-payload contract; **drifts 40.56% $\to$ 15.88%–17.92%** in dev |
| `F02` `prior_txn_count` | Prior entity txns | `ts`, `amount` | `benchmark_entity_id` (*requires prod entity ADR*) | All prior (`include_current=False`) | `0.0` | Maps to M2 Welford `n` in `feat:acct:{id}` |
| `F03` `amount_to_prior_mean_ratio` | Amount vs prior mean | `ts`, `amount` | `benchmark_entity_id` (*requires prod entity ADR*) | All prior (`include_current=False`) | `NaN` | Preserves `NaN` on cold start or `prior_mean <= 0` |
| `F04` `amount_cents` | Fractional cents | `amount` | Stateless | Stateless | `NaN` if null | `PRODUCTION_READY` |
| `F07` `email_P_R_match` | P vs R email match | `P_emaildomain`, `R_emaildomain` | Transaction | Stateless | `0=missing, 1=mismatch, 2=match` | Requires both domains at auth time |
| `F12` `cat__device_info_freq` | DeviceInfo frequency | `DeviceInfo` | Transaction | `X_fit`-only encoder | `0.0` unseen/missing | `79.91%` missing in IEEE-CIS |
| `F13` `prior_velocity_ratio_1h_to_7d` | Burstiness (1h / 7d) | `ts` | `benchmark_entity_id` (*requires prod entity ADR*) | `(t-1h, t)` / `(t-7d, t)` | `0.0` if `c7 == 0` | Fits M2 8-day Redis TTL (`KEY_TTL_S`) |
| `B2a` `prior_txn_count_30d` | 30d prior count | `ts` | `benchmark_entity_id` (*requires prod entity ADR*) | `(t-30d, t)` | `0.0` | **Requires M2 ADR extending `KEY_TTL_S` from 8d to $\ge$ 31d** |
| `B2b` `prior_amount_sum_minor_30d` | 30d minor sum | `ts`, `amount` | `benchmark_entity_id` (*requires prod entity ADR*) | `(t-30d, t)` | `0` (int minor units) | Same 31d Redis TTL requirement |
| `B2c` `prior_amount_mean_30d` | 30d major mean | `ts`, `amount` | `benchmark_entity_id` (*requires prod entity ADR*) | `(t-30d, t)` | `NaN` if `c30 == 0` | Same 31d Redis TTL requirement |
| `B3` `prior_amount_std` | Prior spending dispersion | `ts`, `amount` | `benchmark_entity_id` (*requires prod entity ADR*) | All prior Welford (`include_current=False`) | `NaN` if `c < 2`; `0.0` if 0-var | Maps directly to M2 Welford `m2` in `feat:acct:{id}` |
| `B4` `amount_to_prior_max_ratio` | Amount vs prior max | `ts`, `amount` | `benchmark_entity_id` (*requires prod entity ADR*) | All prior (`include_current=False`) | `NaN` if cold start | Requires scalar `max_amount` in `feat:acct:{id}` |

---

## 4 & 5. Candidate Prioritization, Rejected & Deferred

- **Implemented (`IMPLEMENT`):** `F13`, `B2` (`30d` count/sum/mean), `B3` (`prior_amount_std`), `B4` (`amount_to_prior_max_ratio`).
- **Rejected (`REJECT_REDUNDANT`):** `is_first_entity_txn` (redundant with `prior_txn_count == 0`).
- **Rejected (`REJECT_BENCHMARK_ONLY`):** All Vesta `C1–C14`, `D1–D15`, `V1–V339`, `M4/M6`, `card2/card3`.

---

## 6 & 7. New Feature Semantics & Temporal Correctness (`VERIFIED PASS`)

`compute_stage_3_4_2_behavioral_features()` (`stage_3_4_2_features.py` lines 60–167) sorts by `(_ts_ns, _tid, _pos)` (`mergesort`), converts timestamps via `.dt.as_unit("ns")`, evicts expired deque entries (`<= t_s - W`), reads all features **before** updating deques/Welford/max state (`include_current=False`), uses integer minor units (`int(round(amt * 100))`) for 30d sums, and restores original row order.

---

## 8. Data-Access Boundary Hardening (`PARTIALLY VERIFIED` at disk byte level; `VERIFIED PASS` at materialization)

`load_chunked_filtered_raw_track_a()` (`stage_3_4_2_experiments.py` lines 36–80):
- Restricts raw columns to `["TransactionID", "P_emaildomain", "R_emaildomain"]` and `["TransactionID", "DeviceInfo"]` (zero Vesta columns read).
- Parses CSVs in `chunksize=50_000` chunks and filters immediately to `allowed_tids` (`204,091` mature dev IDs) before concatenating.
- **Limitation:** Because `pd.read_csv(..., chunksize=50_000)` scans physical CSV bytes sequentially, disk bytes containing held-out rows are parsed transiently per chunk, though **zero held-out rows are ever materialized into `tx_filtered`, `id_filtered`, `merged`, or `dev_data`**.

---

## 9, 10 & 11. Controlled Development Experiments (`aegisflow-m3-stage-3-4-2-production-features`)

Partitions: `X_fit = 153,068`, `X_val = 20,409`, `X_cal_fit = 20,409`, `X_thresh = 10,205` (`X_test` untouched).  
*Note:* `X_thresh` recall/FPR are selection-partition measurements, not independent future-performance estimates.

| Exp ID | Model | Feats | Trees | `X_val` PR-AUC | $\Delta$ vs `A4` | `X_val` ROC-AUC | Frozen Thr | `X_thresh` Recall | `X_thresh` FPR | `X_thresh` ECE | MLflow Run ID |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`A4_baseline`** | LGB | 28 | 128 | **0.33046** | — | 0.85307 | `0.37594` | 0.10738 | 0.00594 | 0.00490 | `5dc31d5dc87349eaa510a8882ecb25b1` |
| `A4_plus_F13_velocity_ratio` | LGB | 29 | 188 | 0.35019 | +0.01973 | **0.85822** | `0.43636` | 0.14318 | 0.00994 | 0.00709 | `2f9ad9042e714f959fde7b28030013e8` |
| `A4_plus_B2_30d_rolling` | LGB | 31 | 179 | 0.34162 | +0.01116 | 0.85613 | `0.36364` | 0.07830 | 0.00328 | 0.00674 | `62d87dbc66a0493f96ed1eef2d07b40d` |
| **`A4_plus_B3_dispersion`** | LGB | 29 | 236 | **0.36487** | **+0.03441** | 0.85607 | `0.34127` | 0.11633 | 0.00769 | 0.00587 | `f7da5a8353494f7f8a31363c7975a099` |
| `A4_plus_B4_prior_max_ratio` | LGB | 29 | 196 | 0.34396 | +0.01350 | 0.85782 | `0.29412` | 0.13423 | 0.00943 | 0.00767 | `ba7add354d6348b2acb29a00a95df7e8` |
| `A4_v2_all_behavioral` | LGB | 34 | 113 | 0.34080 | +0.01034 | 0.85446 | `0.35443` | **0.15213** | 0.00861 | 0.00639 | `2203a32a8da046119eb66e1d355051f9` |
| `A4_baseline` | XGB | 28 | 155 | 0.28324 | — | 0.84056 | `0.40000` | 0.04922 | 0.00215 | 0.00786 | `ac2e664a7af54b46a3eca1f0e960615a` |
| `A4_v2_all_behavioral` | XGB | 34 | 187 | 0.30413 | +0.02089 | 0.84104 | `0.30952` | 0.10738 | 0.00738 | 0.00621 | `9238fce225fd4828a23eba87dc4b6e32` |

---

## 12 & 13. Test Results & Resource Observations

- **New Stage 3.4.2 + Stage 3.4.1 Tests:** `10 passed` in `3.13s`.
- **Full M3 Unit Suite (`tests/m3/unit/`):** **298 passed, 0 failed in 236.41s (03:56)**.
- **M2 Parity Suite (`tests/m2/unit/test_m2_parity.py`):** **3 passed, 1 skipped** (`test_offline_online_parity_real_redis` skipped without live Redis).
- **Compute:** Sequential execution on Apple Silicon (16 GB RAM) completed all 8 runs in ~21s total training time.

---

## 14 & 15. Production Feasibility & Outstanding M2/M4 Architectural Dependencies

1. **Entity Key Contract:** `benchmark_entity_id` (`card1 + addr1 + P_emaildomain`) must be mapped to a verified production cardholder/account identifier before M4 deployment.
2. **30-Day Redis TTL (`B2`):** M2 `KEY_TTL_S` is currently `8` days; `B2` requires extending `KEY_TTL_S >= 31d` or adding a Postgres rollup.
3. **`F01` Drift & `F03`/`B3`/`B4` `NaN` Parity:** `NaN` cold-start semantics and `F01` identity-payload drift monitoring must be preserved in M4.

---

## 16 & 17. Acceptance Decision & Confirmation

- **Decision:** **ACCEPTED** as a completed Stage 3.4.2 Track A development-only feature expansion.
- **Confirmation:** **Zero held-out test evaluation and zero model promotion occurred.** All original M3 gates remain unchanged.
