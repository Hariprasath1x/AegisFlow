# AegisFlow M3 — Stage 3.4.1: Leakage-Safe Feature Engineering & Controlled Development Experiments

**Date:** November 30, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models`  
**Baseline HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`  
**MLflow Experiment:** `aegisflow-m3-stage-3-4-1-features` (`sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db`)  
**Scope:** Development-only ablations (`X_fit`, `X_val`, `X_cal_fit`, `X_thresh`). **`X_test` was strictly untouched.**

---

## 1. Preflight Branch, HEAD, Git Status & Versions

- **Branch:** `feature/m3-fraud-models` | **HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`
- **Installed Versions:** Python `3.12.15`, LightGBM `4.5.0`, XGBoost `2.1.3`, scikit-learn `1.5.2`, pandas `2.2.3`, numpy `1.26.4`, MLflow `2.17.2`.
- **Preservation:** All existing Stage 1–3.4.0 files, `params.yaml`, M2 contracts, `definitions.py`, `offline.py`, `matrix.py`, `train_fraud.py`, Stage 3 artifacts, and Stage 3.3 artifacts remain unaltered.

---

## 2. Stage 3.4.0 Candidate Reconciliation

The Stage 3.4.0 executive summary mentioned `card_addr_email_freq`, `txn_count_30d`, and `entity_novelty_flag`, which were not independently listed in the 15-row shortlist. Per Stage 3.4.1 rules, **these three unshortlisted names were not silently introduced** (and `entity_novelty_flag` is already captured by `prior_txn_count == 0`). Only the authoritative 15-row shortlist (`F01`–`F12` across `production_mappable_v1` and `ieee_benchmark_v1`, with `F13`–`F14` deferred and `F15` rejected) was implemented.

---

## 3. Final Feature Manifests & Lineage (`VERIFIED PASS`)

1. **`baseline_22_v1`** (22 features): Immutable `matrix.feature_names(active_only=True)`.
2. **`production_mappable_v1`** (`baseline_22_v1` + 6 features = 28 features):
   - `F01` `has_identity_record` (`0/1` from 1:1 `TransactionID` left join with `train_identity.csv`)
   - `F02` `prior_txn_count` (strictly prior count per `benchmark_entity_id`, `include_current=False`, cold start `0.0`)
   - `F03` `amount_to_prior_mean_ratio` (`amount / prior_mean`, `include_current=False`, `NaN` on cold start)
   - `F04` `amount_cents` (`round((amt - floor(amt)) * 100)`)
   - `F07` `email_P_R_match` (3 states: `0.0=missing`, `1.0=mismatch`, `2.0=match`; missing `R_emaildomain` is never treated as mismatch)
   - `F12` `cat__device_info_freq` (`DeviceInfo` normalized frequency fit exclusively on `X_fit`, unseen/missing `0.0`)
3. **`ieee_benchmark_v1`** (`baseline_22_v1` + 16 features = 38 features, `B5_selected_benchmark`):
   - `F05` `cat__card3_freq`, `F06` `cat__card2_freq` (fit exclusively on `X_fit`)
   - `F08` `C1`, `C13`, `C14` (raw numeric floats)
   - `F09` `D1`, `D10`, `D15` + `D1_missing`, `D10_missing`, `D15_missing` (negative values preserved without arbitrary clipping)
   - `F10` `V45`, `V87`, `V201` (raw numeric floats, `NaN` preserved)
   - `F11` `cat__M4_freq`, `cat__M6_freq` (fit exclusively on `X_fit`)

---

## 4. Production-Mapping Assessment (`VERIFIED PASS`)

| Candidate | Feature | Classification | Rationale |
| :--- | :--- | :--- | :--- |
| `F04` | `amount_cents` | `PRODUCTION_READY` | Stateless transform of `amount`. |
| `F01` | `has_identity_record` | `PRODUCTION_MAPPABLE_REQUIRES_SOURCE_CONTRACT` | Indicates identity payload presence only, not identity verification quality. |
| `F02` | `prior_txn_count` | `PRODUCTION_MAPPABLE_REQUIRES_SOURCE_CONTRACT` | Requires verified production account/cardholder key (not `benchmark_entity_id`) and Redis state. |
| `F03` | `amount_to_prior_mean_ratio` | `PRODUCTION_MAPPABLE_REQUIRES_SOURCE_CONTRACT` | Same entity-key and Redis running-state requirement as `F02`. |
| `F07` | `email_P_R_match` | `PRODUCTION_MAPPABLE_REQUIRES_SOURCE_CONTRACT` | Requires both purchaser and recipient email domains at authorization time. |
| `F12` | `cat__device_info_freq` | `PRODUCTION_MAPPABLE_REQUIRES_SOURCE_CONTRACT` | Requires normalized device-string collection and drift monitoring (`79.91%` missing in IEEE-CIS). |
| `F05`–`F11` | `card2/3`, `C`, `D`, `V`, `M` | `BENCHMARK_ONLY` | Anonymized Vesta fields; no verified production schema or semantic contract. |

---

## 5. Benchmark-Only Feature Assessment (`PARTIALLY VERIFIED` / `CONDITIONALLY SAFE`)

`C1/C13/C14`, `D1/D10/D15`, `V45/V87/V201`, and `M4/M6` are anonymized IEEE-CIS fields. While they contain massive predictive signal on the benchmark (`val_pr_auc` jumps from `0.28732` to `0.59575`), their internal Vesta construction cannot be independently audited for post-event updates, so they remain strictly `BENCHMARK_ONLY` and `CONDITIONALLY SAFE`.

---

## 6. Leakage and PIT Safety Findings (`VERIFIED PASS`)

- `prepare_dev_only()` drops `split != "train"` and `~mature_mask` immediately after `time_split` + `strict_maturity_mask`.
- `TransactionID` left join preserves `204,091` rows 1:1 with zero duplicates.
- `F02`/`F03` sort deterministically by `(_ts, _tid, _pos)` with `include_current=False`.
- All frequency encoders (`F05`, `F06`, `F11`, `F12`) fit strictly on `X_fit` (`153,068` rows).
- `run_dev_ablation()` raises `AssertionError` if `X_test` or `y_test` is present in `dev_data`.

---

## 7. Exact Source Files Created or Modified

- **Created:** `ml/src/aegis_ml/features/stage_3_4_1_features.py`
- **Created:** `ml/src/aegis_ml/training/stage_3_4_1_experiments.py`
- **Created:** `tests/m3/unit/test_m3_stage_3_4_1_features.py`
- **Created:** `artifacts/fraud/stage_3_4_1/` (manifests, `ablation_summaries.json`, per-run `model.joblib`, `calibrator.joblib`, `dev_summary.json`)
- **Modified:** None of the existing baseline source files, `params.yaml`, or M2 contracts were altered.

---

## 8. Development Partition Integrity Evidence (`VERIFIED PASS`)

- `X_fit`: `153,068` rows (`4,087` pos) — `2017-12-02 00:00:00+00:00` $\to$ `2018-01-06 17:47:14+00:00`
- `X_val`: `20,409` rows (`796` pos) — `2018-01-06 17:47:31+00:00` $\to$ `2018-01-13 15:38:16+00:00`
- `X_cal_fit`: `20,409` rows (`815` pos)
- `X_thresh`: `10,205` rows (`447` pos)
- `X_test`: **Not loaded or accessed.**

---

## 9 & 10. Comparable Baseline & Controlled Ablation Results (`VERIFIED PASS`)

All LightGBM runs used `scale_pos_weight=1.0`, `num_leaves=63`, `min_child_samples=50`, `lr=0.05`, `early_stopping(60)` (`first_metric_only=False`).

| Exp ID | Model | Feats | Trees | `X_val` PR-AUC | $\Delta$ vs `A0` | `X_val` ROC-AUC | Frozen Thr | `X_thresh` Recall | `X_thresh` FPR | MLflow Run ID |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`A0_baseline_22`** | LGB | 22 | 141 | **0.28732** | — | 0.82150 | — | 0.11857 | 0.00707 | `7dcf60ce9f1a46b6abe8d4a75f6b394c` |
| `A1_base_plus_F01` | LGB | 23 | 180 | 0.27858 | -0.00874 | 0.82088 | — | 0.13870 | 0.00840 | `3b4fbcf56e7a4a4e856339bdee389148` |
| `A2_base_plus_F01_F04` | LGB | 26 | 123 | 0.29240 | +0.00508 | 0.82794 | — | 0.08949 | 0.00553 | `6a0386820be547df891c5497412db17f` |
| `A3_base_plus_F01_F04_F07` | LGB | 27 | 169 | 0.30230 | +0.01498 | 0.84783 | — | 0.11409 | 0.00933 | `583ed4131bc348719f6c3aa6eafb8368` |
| **`A4_production_mappable_v1`** | LGB | 28 | 128 | **0.33046** | **+0.04314** | **0.85307** | — | 0.10738 | 0.00594 | `5b489e5adb7c4fc3876f57336ce36d89` |
| `B0_base_plus_F05_F06` | LGB | 24 | 208 | 0.33907 | +0.05175 | 0.83769 | — | 0.14318 | 0.00605 | `a2f796faa14d48fd91f835b668b2851b` |
| **`B1_base_plus_F08_C`** | LGB | 25 | 278 | **0.52999** | **+0.24267** | **0.86751** | — | **0.30872** | 0.00584 | `70d8639d70b4413490cb9009a99faf85` |
| `B2_base_plus_F09_D` | LGB | 28 | 172 | 0.31467 | +0.02735 | 0.85044 | — | 0.13647 | 0.00984 | `dc98fa9b02d1448682e5259b5f34d09c` |
| **`B3_base_plus_F10_V`** | LGB | 25 | 243 | **0.47797** | **+0.19065** | 0.84419 | — | 0.22148 | 0.00574 | `7b6a16c295184951b9fbff055013c308` |
| `B4_base_plus_F11_M` | LGB | 24 | 91 | 0.30147 | +0.01415 | 0.83903 | — | 0.12975 | 0.00881 | `67b9a3b4905c47899ffaf062b13a380c` |
| **`B5_selected_benchmark`** | LGB | 38 | 272 | **0.59575** | **+0.30843** | **0.90013** | — | **0.38926** | 0.00994 | `88128f31ae324f93aee27b26b4318fa6` |
| `A0_baseline_22` | XGB | 22 | 137 | 0.26224 | — | 0.80684 | — | 0.09843 | 0.00564 | `d3d8d5ecd720400d927e04e783ab3046` |
| `A4_production_mappable_v1` | XGB | 28 | 155 | 0.28324 | +0.02100 | 0.84056 | — | 0.04922 | 0.00215 | `d2981a0816b34266a52d67f294bdf312` |
| `B5_selected_benchmark` | XGB | 38 | 659 | 0.56093 | +0.29869 | 0.89437 | — | 0.32662 | 0.00830 | `0e6c117b6b4b4e8fb315f8c2e3b6a48a` |

*(Note: All `X_thresh` FPR values strictly satisfy `<= 0.01`.)*

---

## 11 & 12. Test Results & M2 Parity (`VERIFIED PASS`)

- **New Stage 3.4.1 Unit Tests (`tests/m3/unit/test_m3_stage_3_4_1_features.py`):** **6 passed**.
- **Full M3 Unit Suite (`tests/m3/unit/`):** **294 passed, 0 failed in 227.10s (03:47)**.
- **M2 Parity Suite (`tests/m2/unit/test_m2_parity.py`):** **3 passed, 1 skipped** (`test_offline_online_parity_real_redis` skipped without a live Redis server; `fakeredis` parity passed).

---

## 13. Confirmations & Restrictions Compliance

1. **`X_test` Confirmation:** `X_test` (`49,820` rows) was **never loaded, scored, or evaluated** in Stage 3.4.1.
2. **Promotion & Git Confirmation:** No model was promoted or registered, no deployment manifest was created, and no Git commit, push, or tag occurred.
3. **Preservation:** Original Stage 3 and Stage 3.3 artifacts and MLflow runs remain intact.
