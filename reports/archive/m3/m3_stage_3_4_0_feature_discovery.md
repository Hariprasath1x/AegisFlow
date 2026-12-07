# AegisFlow M3 — Stage 3.4.0: Feature Discovery and Leakage Audit

**Date:** November 30, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models`  
**Baseline HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`  
**Scope:** Strictly read-only feature discovery, temporal-leakage audit, and production-feasibility ranking. No code, tests, configs, or models were modified or trained.

---

## 1. Executive Summary

Stage 3.3.1 established that both XGBoost (`PR-AUC = 0.14185`) and 127-tree LightGBM (`exp_04_spw_1_0`, `PR-AUC = 0.15047`, `ROC-AUC = 0.75737`, frozen-threshold `Recall = 0.09410` at `FPR = 0.00691`) hit a feature-signal ceiling on the 22 active features.

This Stage 3.4.0 audit inventoried all 434 raw IEEE-CIS columns (`394` transaction + `41` identity, joined 1:1 on `TransactionID`), screened numeric correlations strictly on `X_fit` (`153,068` rows, `4,087` fraud), and produced a **15-candidate ranked shortlist** partitioned into:
- **Tier 1 (Production-Feasible, `VERIFIED SAFE`):** Behavioral/temporal features derivable from existing canonical fields (`amount_to_entity_mean_ratio`, `amount_decimal_len_or_cents`, `txn_count_30d` / `entity_novelty_flag`, `card_addr_email_freq`, `has_identity_record`, `email_domain_match_P_R`).
- **Tier 2 (Benchmark-Only / Conditional, `BENCHMARK ONLY` / `CONDITIONALLY SAFE`):** Raw IEEE-CIS `card2/card3/card5`, `C1`–`C14` (`C1`, `C13`, `C14`), `D1`/`D10`/`D15` (only if confirmed non-leaky), `M4`/`M6`, and screened `V`-features (`V45`, `V87`, `V201`).
- **Rejected (`UNSAFE`):** Unmatured entity fraud-rate target encodings, future-window aggregations, and `id_23` / `id_07`–`id_08` / `id_21`–`id_27` (>96% missing).

---

## 2. Repository Branch, HEAD, and Initial Git Status

- **Branch:** `feature/m3-fraud-models`
- **HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`
- **Initial State:** Preserved all Stage 1–3.3.1 modifications and untracked files; zero writes to source, tests, `params.yaml`, DVC stages, or artifacts.

---

## 3. Authoritative Documents and Source Files Inspected

- `ml/src/aegis_ml/training/prepare_ieee.py` (`load`, `canonicalise`, `ID_COLS`, `CANONICAL_COLUMNS`)
- `ml/src/aegis_ml/training/matrix.py` (`build`, `build_point_in_time`, `encode_categoricals`, `feature_names`)
- `ml/src/aegis_ml/features/` (`definitions.py`, `offline.py`, `dataset_builder.py`, `graph_features.py`)
- `params.yaml`, `reports/m3_stage_3_3_controlled_experiments.md`, `reports/m3_stage_3_3_1_integrity_audit.md`

---

## 4. Raw Dataset Inventory

Measured directly on `data/raw/ieee/train_transaction.csv` and `train_identity.csv`:
- **`train_transaction.csv`:** `590,540` rows, `394` columns (`TransactionID` unique: `True`).
- **`train_identity.csv`:** `144,233` rows, `41` columns (`TransactionID` unique: `True`).

### Core & Card/Address/Email Columns (`N = 590,540`)
| Column | Dtype | Missing (%) | Distinct | Range / Notes | Production Availability |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `TransactionAmt` | `float64` | 0.00% | 20,902 | `0.25` – `31,937.39` (med `68.77`) | Used (`amount`, `log_amount`) |
| `ProductCD` | `object` | 0.00% | 5 | Channel code | Used (`cat__channel`) |
| `card1` | `int64` | 0.00% | 13,553 | `1000` – `18396` (collision-heavy) | Used in `benchmark_entity_id` |
| `card2` | `float64` | 1.51% | 500 | `100` – `600` (med `361`) | Benchmark-only |
| `card3` | `float64` | 0.27% | 114 | `100` – `231` (med `150`) | Benchmark-only (`|r|=0.1403` on `X_fit`) |
| `card4` | `object` | 0.27% | 4 | Card network | Used (`cat__card_network`) |
| `card5` | `float64` | 0.72% | 119 | `100` – `237` (med `226`) | Benchmark-only |
| `card6` | `object` | 0.27% | 4 | Card type | Used (`cat__card_type`) |
| `addr1` | `float64` | 11.13% | 332 | `100` – `540` (med `299`) | Used (`cat__region`, `benchmark_entity_id`) |
| `addr2` | `float64` | 11.13% | 74 | `10` – `102` (med `87`) | Benchmark-only |
| `dist1` / `dist2` | `float64` | 59.65% / 93.63% | 2,651 / 1,751 | Distance metric (anonymized) | Benchmark-only |
| `P_emaildomain` | `object` | 15.99% | 59 | Purchaser email domain | Used (`cat__email_domain`, `benchmark_entity_id`) |
| `R_emaildomain` | `object` | 76.75% | 60 | Recipient email domain | Benchmark-only |

---

## 5. Transaction and Identity Join Audit

- **Join Key:** `TransactionID` (1:1 left join in `prepare_ieee.py::load()`).
- **Cardinality:** `tx["TransactionID"].is_unique == True`, `id_df["TransactionID"].is_unique == True`.
- **Match Rate:** `144,233 / 590,540` (**24.42%** overall; **0** orphan identity rows; **0** duplicate rows).
- **Signal on `X_fit` (`N = 153,068`):** Identity present on `62,085` rows (`40.56%`). Fraud rate **with identity = `3.7384%`** vs **without identity = `1.9410%`** (nearly 2x fraud enrichment).

---

## 6. Existing 22-Feature Baseline Review

The 22 active features (`params.yaml`: `active_features_only: true`) comprise:
- **8 Velocity features (`(t-W, t]`):** `txn_count_{1m,1h,24h,7d}`, `amount_sum_minor_{1m,1h,24h,7d}`.
- **2 Entity/Device link features:** `distinct_devices_24h`, `device_accounts_7d`.
- **2 Historical behavioral features:** `amount_zscore` (`include_current=False`), `seconds_since_prev` (`-1` for first event).
- **2 Temporal features:** `hour_of_day`, `day_of_week`.
- **6 Frequency-encoded categoricals (fit on `X_fit`):** `cat__channel`, `cat__card_network`, `cat__card_type`, `cat__device_type`, `cat__email_domain`, `cat__region`.
- **2 Raw/log amount features:** `amount`, `log_amount`.

---

## 7. Candidate Feature-Family Analysis

- **Workstream A (Transaction Amount & Behavior):** `amount` / `log_amount` and `amount_zscore` exist, but **amount cents/decimal precision** (e.g., fractional vs round-dollar indicator), **ratio of current amount to strictly prior entity running mean** (`amount / (prior_mean + eps)`), and **entity cumulative prior transaction count / cold-start indicator** (`prior_txn_count == 0`) are absent.
- **Workstream B (`C1`–`C14`):** All 14 columns have **0.00% missingness** (`590,540` rows), non-negative integer-valued floats (`C1`–`C14` cardinalities `27` to `1,657`). Semantics are anonymized (no business meaning assumed), making them `BENCHMARK ONLY` count-like signals.
- **Workstream C (`D1`–`D15`):** Elapsed-day-like floats. `D1` (`0.21%` missing), `D10` (`12.87%` missing), `D15` (`15.09%` missing), `D4` (`28.60%` missing) have low/moderate missingness; `D6`–`D9`, `D12`–`D14` are `>87%` missing. Negative values exist (e.g., `D4 min=-122`, `D15 min=-83`), requiring careful normalization/clipping.
- **Workstream D (`V1`–`V339`):** Missingness bands across `590,540` rows: `32` cols (`<0.01%`), `54` cols (`0.01–5%`), `65` cols (`5–25%`), `29` cols (`25–50%`), `112` cols (`50–80%`), `47` cols (`>=80%`). On `X_fit`, top linear correlations with `isFraud` (miss $\le 80\%$) include `V201` (`r=+0.2537`, `60.93%` miss), `V45` (`r=+0.2409`, `43.37%` miss), `V200` (`r=+0.2314`), `V257` (`r=+0.2313`), `V87` (`r=+0.1995`, `30.58%` miss). All `V` features are anonymized (`BENCHMARK ONLY`).
- **Workstream E (`M1`–`M9`):** Categorical match flags (`T`/`F`, or `M0`/`M1`/`M2` for `M4`). Missingness ranges from `28.68%` (`M6`) to `59.35%` (`M5`). `M1` is near-constant (`319,415 T` vs `25 F`), whereas `M4` (`47.66%` miss, 3 categories) and `M6` (`28.68%` miss, 2 categories) have balanced variance.
- **Workstream F & G (Identity & Cross-Source):** Confirmed `id_23` is **96.42% missing** on `id_df` (**99.12% missing** after left-join onto `590,540` txns), along with `id_07`, `id_08`, `id_21`–`id_27` (`>99.1%` merged missingness). `id_01`–`id_11` are anonymized numeric attributes (not IP addresses). `DeviceType` and `DeviceInfo` are already partially used (`cat__device_type`, `device_id`), while `has_identity_record` (`0%` missing) and `P_emaildomain == R_emaildomain` capture strong cross-source signal.

---

## 8. Temporal-Leakage and PIT Assessment

- **Strictly Safe (`VERIFIED SAFE`):**
  - Authorization-time stateless transforms (`has_identity_record`, `amount_is_round`, `amount_cents`, `P_R_email_match`).
  - Strictly prior running Welford/count accumulators (`include_current=False` using `ts` monotonic ordering): `prior_txn_count`, `amount_to_prior_mean_ratio`, `entity_novelty_flag`.
  - Frequency encodings fit exclusively on `X_fit` (`card3_freq`, `addr2_freq`, `M4_freq`).
- **Conditionally Safe (`CONDITIONALLY SAFE`):**
  - Raw `C1`–`C14`, `D1`/`D10`/`D15`, `V45`/`V87`/`V201`: Provided at transaction time in IEEE-CIS, **but** anonymized semantics mean we cannot independently verify whether Vesta computed any `C`/`D`/`V` column using post-authorization updates. They must be treated as `BENCHMARK ONLY` and `CONDITIONALLY SAFE`.
- **Unsafe (`UNSAFE`):**
  - Entity historical fraud-rate target encoding without strict 30-day maturity lag (risks label-delay leakage).
  - Any future-window (`(t, t+W]`) or global-dataset normalization.

---

## 9. Ranked Feature Shortlist (15 Candidates)

| Rank | ID | Feature Name | Source Columns | Group | Calculation | PIT Safety | Prod Feasibility | Redundancy w/ 22 | Missingness | Complexity | Recommendation |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| 1 | `F01` | `has_identity_record` | `TransactionID` (join) | Cross-source | `1` if identity row present else `0` | `VERIFIED SAFE` | Production-feasible | Low | 0.00% | Low | **Prioritize** |
| 2 | `F02` | `prior_txn_count` | `benchmark_entity_id`, `ts` | Behavioral | Count of strictly prior txns (`include_current=False`) | `VERIFIED SAFE` | Production-feasible | Low (`txn_count_7d` is 7d only) | 0.00% | Low | **Prioritize** |
| 3 | `F03` | `amount_to_prior_mean_ratio` | `amount`, `benchmark_entity_id`, `ts` | Behavioral | `amount / max(prior_mean, 1.0)` (`1.0` if cold start) | `VERIFIED SAFE` | Production-feasible | Moderate (`amount_zscore`) | 0.00% | Low | **Prioritize** |
| 4 | `F04` | `amount_cents` | `TransactionAmt` | Behavioral | `round((amt - floor(amt)) * 100)` | `VERIFIED SAFE` | Production-feasible | Low | 0.00% | Low | **Prioritize** |
| 5 | `F05` | `cat__card3_freq` | `card3` | Identity | Frequency encoded on `X_fit` | `VERIFIED SAFE` | `BENCHMARK ONLY` | Low | 0.27% | Low | **Prioritize (Benchmark)** |
| 6 | `F06` | `cat__card2_freq` | `card2` | Identity | Frequency encoded on `X_fit` | `VERIFIED SAFE` | `BENCHMARK ONLY` | Low | 1.51% | Low | **Prioritize (Benchmark)** |
| 7 | `F07` | `email_P_R_match` | `P_emaildomain`, `R_emaildomain` | Cross-source | Categorical: `match`, `mismatch`, `missing` | `VERIFIED SAFE` | Conditional | Low | 76.75% (`R`) | Low | **Investigate** |
| 8 | `F08` | `C1`, `C13`, `C14` | `C1`, `C13`, `C14` | C-features | Raw numeric (0% missing) | `CONDITIONALLY SAFE` | `BENCHMARK ONLY` | Low–Mod | 0.00% | Low | **Investigate (Benchmark)** |
| 9 | `F09` | `D1`, `D10`, `D15` | `D1`, `D10`, `D15` | D-features | Raw numeric + missing indicator | `CONDITIONALLY SAFE` | `BENCHMARK ONLY` | Mod (`seconds_since_prev`) | 0.21–15.09% | Low | **Investigate (Benchmark)** |
| 10 | `F10` | `V87`, `V45`, `V201` | `V87`, `V45`, `V201` | V-features | Screened raw numeric (`|r|>=0.20` on `X_fit`) | `CONDITIONALLY SAFE` | `BENCHMARK ONLY` | Unknown | 30.58–60.93% | Low | **Investigate (Benchmark)** |
| 11 | `F11` | `cat__M4`, `cat__M6` | `M4`, `M6` | M-features | Frequency encoded on `X_fit` | `CONDITIONALLY SAFE` | `BENCHMARK ONLY` | Low | 28.68–47.66% | Low | **Investigate (Benchmark)** |
| 12 | `F12` | `cat__device_info_freq` | `DeviceInfo` | Identity | Frequency encoded on `X_fit` | `VERIFIED SAFE` | Production-feasible | Mod (`cat__device_type`) | 79.91% | Low | **Investigate** |
| 13 | `F13` | `velocity_ratio_1h_to_7d` | `txn_count_1h`, `txn_count_7d` | Behavioral | `txn_count_1h / max(txn_count_7d, 1)` | `VERIFIED SAFE` | Production-feasible | High (derived) | 0.00% | Low | **Defer** |
| 14 | `F14` | `entity_matured_fraud_rate` | `is_fraud`, `ts`, `benchmark_entity_id` | Behavioral | Prior fraud rate with strict 30d lag | `CONDITIONALLY SAFE` | Conditional (stateful) | Low | 0.00% | High | **Defer** |
| 15 | `F15` | `id_23` / `id_07`–`id_08` / `id_21`–`27` | `id_23`, etc. | Identity | Sparse identity fields | `NOT EVALUATED` | `BENCHMARK ONLY` | Low | >99.1% | Low | **Reject** |

---

## 10. Proposed Staged Feature-Engineering Plan (for Stage 3.4.1 Authorization)

- **Tier 1 (Production-Feasible Behavioral & Cross-Source, `F01`–`F04`, `F07`, `F12`):** Zero schema-breaking dependencies; implementable in `definitions.py` / `offline.py` and `prepare_ieee.py` / `matrix.py` while preserving the 22-feature baseline for A/B ablation.
- **Tier 2 (Benchmark-Only IEEE-CIS Screening, `F05`–`F06`, `F08`–`F11`):** Evaluated strictly in an isolated benchmark experiment to quantify how much of the `0.15` $\to$ `0.60` PR-AUC gap is attributable to IEEE-CIS's anonymized `C`/`D`/`V`/`M`/`card2-3` signals vs production-feasible features.
- **Measurement Protocol:** Every tier must be evaluated using the Stage 3.3 leakage-safe protocol (`X_fit`, `X_val`, `X_cal_fit`, `X_thresh`, and single frozen `X_test` evaluation) with `exp_04_spw_1_0` (`PR-AUC = 0.15047`) as the LightGBM baseline.

---

## 11. Git Status & Preservation Confirmation

- Branch `feature/m3-fraud-models` at `b9a24a13cdd5103058e52e2b04092ddfc4ed3333` remains unchanged.
- Zero Python source files, tests, `params.yaml`, DVC files, Stage 3 artifacts, or Stage 3.3 artifacts were modified.
- Awaiting explicit authorization before proceeding to Stage 3.4.1.

---

## 12. Supersession Note — F03 Cold-Start Contract (Stage 3.4.1.2 — November 30, 2026)

> [!NOTE]
> The historical Stage 3.4.0 recommendation in Section 9 for `F03` (`amount_to_prior_mean_ratio`: `amount / max(prior_mean, 1.0)` with `1.0` on cold start) is **superseded by the Stage 3.4.1 implementation** (`ml/src/aegis_ml/features/stage_3_4_1_features.py`, lines 107, 117–126).

Canonical `F03` contract:
- **Formula:** `current_amount / prior_mean_amount`
- **History Scope:** Only strictly prior transactions contribute to `prior_mean_amount` (`include_current=False`); the current transaction is excluded.
- **Cold Start (no prior transaction):** `NaN` (not `1.0`).
- **Invalid or Non-Positive Prior Mean:** `NaN`.
- **Inference Parity:** `NaN` must be preserved consistently in future inference implementations rather than silently replaced with `0`, `1`, or another fallback.
