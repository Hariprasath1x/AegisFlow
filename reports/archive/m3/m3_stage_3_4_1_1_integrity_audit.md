# AegisFlow M3 — Stage 3.4.1.1: Read-Only Implementation & Experiment Integrity Audit

**Audit Date:** November 30, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models`  
**Baseline HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`  
**Audited MLflow Experiment:** `aegisflow-m3-stage-3-4-1-features` (`sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db`)  
**Audit Scope:** Strictly read-only code, artifact, and MLflow verification. No code, tests, configs, or artifacts were modified, and no test-partition data or test-derived artifacts were accessed during this audit.

---

## 1. Executive Summary

- **Overall Stage 3.4.1 Integrity Decision:** **`VERIFIED PASS` — Accepted as a development-only experiment (with `PARTIALLY VERIFIED` `X_test` raw-data isolation and documented F01/F03/report qualifications)** — The Stage 3.4.1 development-only implementation, PIT temporal history, encoder isolation, downstream `X_test` exclusion (feature engineering, training, calibration, thresholding, and evaluation), calibration/thresholding, and MLflow tracking are sound and reproducible.

- **Key Findings:**
  1. **F03 Cold-Start Discrepancy (`PARTIALLY VERIFIED`):** Stage 3.4.0 documented `1.0` for cold-start `amount_to_prior_mean_ratio`, whereas Stage 3.4.1 intentionally implemented `np.nan` (`stage_3_4_1_features.py` lines 107, 120–123) to avoid fabricating a misleading `1.0` ratio. Both LightGBM and XGBoost handle `NaN` natively, and `test_m3_stage_3_4_1_features.py` tests cold-start `NaN`, though zero-prior-mean is only implicitly guarded (`if prior_mean > 0.0`).
  2. **F02/F03 Temporal Correctness (`VERIFIED PASS`):** Deterministic sorting by `(_ts, _tid, _pos)` with `include_current=False` (`stage_3_4_1_features.py` lines 104–126) carries state chronologically from `X_fit` $\to$ `X_val` $\to$ `X_cal_fit` $\to$ `X_thresh` with zero future leakage.
  3. **`X_test` Isolation (`PARTIALLY VERIFIED`):** `prepare_dev_only()` (`stage_3_4_1_experiments.py` lines 94–98) selects `split == "train" & mature_mask` before any feature engineering, and `run_dev_ablation()` asserts `X_test` is absent. However, lines 104–111 read the complete raw `train_transaction.csv` and `train_identity.csv` files into temporary memory before left-joining onto `train_df` (`204,091` rows). Thus, while no test rows entered feature engineering, training, calibration, thresholding, or evaluation, **strict raw-data isolation at the CSV-loading boundary cannot be claimed**.
  4. **Frozen Threshold Omission in Report (`PARTIALLY VERIFIED`):** `reports/m3_stage_3_4_1_feature_engineering.md` printed `Frozen Thr = —` in its summary table, even though all 14 runs computed `select_deployment_threshold()` (`stage_3_4_1_experiments.py` line 225) and logged exact `frozen_threshold` values to MLflow and `dev_summary.json`. All 14 thresholds were recovered verbatim from MLflow (Section 11).
  5. **F01 Chronological Drift (`PARTIALLY VERIFIED`):** On development data, `has_identity_record` drops from **40.56%** in `X_fit` to **15.88%–17.92%** in `X_val`/`X_cal_fit`/`X_thresh`, while `fraud_with_id` jumps from **3.74%** to **12.96%–14.58%**, explaining why `A1_base_plus_F01` dipped on `X_val` PR-AUC (`0.28732` $\to$ `0.27858`).

---

## 2. Preflight & Repository State (`VERIFIED PASS`)

- **Working Directory:** `/Users/hariprasathc/Projects/aegisflow`
- **Branch / HEAD:** `feature/m3-fraud-models` / `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`
- **Versions:** Python `3.12.15`, LightGBM `4.5.0`, XGBoost `2.1.3`, scikit-learn `1.5.2`, pandas `2.2.3`, NumPy `1.26.4`, MLflow `2.17.2`.
- **Report Absence:** Confirmed `reports/m3_stage_3_4_1_1_integrity_audit.md` did not exist prior to this audit.

---

## 3. Files and Artifacts Inspected

- `ml/src/aegis_ml/features/stage_3_4_1_features.py` (lines 1–245)
- `ml/src/aegis_ml/training/stage_3_4_1_experiments.py` (lines 1–313)
- `tests/m3/unit/test_m3_stage_3_4_1_features.py` (lines 1–179)
- `reports/m3_stage_3_4_0_feature_discovery.md`, `reports/m3_stage_3_4_1_feature_engineering.md`
- `artifacts/fraud/stage_3_4_1/ablation_summaries.json` + all 14 per-run directories (`model.joblib`, `calibrator.joblib`, `manifest.json`, `dev_summary.json`)
- MLflow experiment `2` (`aegisflow-m3-stage-3-4-1-features`) in `.mlflow_isolated/mlflow.db`

---

## 4. Methodology & Data-Flow Findings (`VERIFIED PASS`)

- `prepare_dev_only()` constructs `X_fit` (`153,068`), `X_val` (`20,409`), `X_cal_fit` (`20,409`), and `X_thresh` (`10,205`).
- `run_dev_ablation()` trains on `X_fit`, monitors early stopping on `X_val`, calibrates on `X_cal_fit`, and selects the 1% FPR operating threshold on calibrated `X_thresh`.

---

## 5. Investigation A — F03 Cold-Start Discrepancy (`PARTIALLY VERIFIED`)

- **Implemented Formula (`stage_3_4_1_features.py` lines 107, 117–126):**
  - Cold start (`c == 0`) or `prior_mean <= 0.0` leaves `amt_ratio[pos] = np.nan`.
  - Otherwise `amt_ratio[pos] = float(amt / prior_mean)` where `prior_mean = s / c`.
- **Discrepancy:** Stage 3.4.0 Section 9 documented `amount / max(prior_mean, 1.0)` with `1.0` on cold start. Stage 3.4.1 intentionally changed cold start to `np.nan` per Stage 3.4.1 Section 4.2 ("Do not silently replace missing or invalid historical values with a misleading ratio").
- **Impact:** Both LightGBM 4.5.0 and XGBoost 2.1.3 route `NaN` natively to optimal default branches during training and inference. If an online scoring service later replaces `NaN` with `0.0` or `1.0`, train/serve skew would occur; thus the `NaN` cold-start contract must be preserved identically in any future M4 inference path.
- **Test Coverage:** `test_strictly_prior_entity_stats_cold_start_equal_ts_and_no_future_leak` (`test_m3_stage_3_4_1_features.py` lines 55–56, 64–65) explicitly asserts `np.isnan` on cold start; zero-prior-mean is guarded in code (`if prior_mean > 0.0`) but lacks a dedicated unit test.

---

## 6. Investigation B — F02/F03 Temporal Correctness (`VERIFIED PASS`)

- `compute_strictly_prior_entity_stats()` (`stage_3_4_1_features.py` lines 97–131) sorts by `["_ts", "_tid", "_pos"]` using stable `mergesort`, reads `(c, s)` **before** updating `counts[ent]` and `sums[ent]` (`include_current=False`), and restores caller row order via `positions`.
- Because `prepare_dev_only()` passes `merged` (`204,091` mature training rows sorted chronologically: `X_fit` $\to$ `X_val` $\to$ `X_cal_fit` $\to$ `X_thresh`), `X_val`, `X_cal_fit`, and `X_thresh` legitimately accumulate strictly prior history without any future or test events.

---

## 7. Investigation C — Split and Maturity Filtering (`VERIFIED PASS`)

- `df["split"]` is assigned by `time_split()` (`stage_3_4_1_experiments.py` lines 76–81): `"train"` (weeks 0–12), `"test"` (weeks 12–14), `"drop"` (embargo/M4-reserved).
- `train_df = df[(df["split"] == "train") & mature_mask]` (lines 94–98) retains all `204,091` mature training rows, which are then partitioned into `X_fit` (`153,068`, `4,087` fraud), `X_val` (`20,409`, `796` fraud), `X_cal_fit` (`20,409`, `815` fraud), and `X_thresh` (`10,205`, `447` fraud).

---

## 8. Investigation D — `X_test` Isolation Evidence & Limitations (`PARTIALLY VERIFIED`)

Distinguishing the four data-access boundaries in `ml/src/aegis_ml/training/stage_3_4_1_experiments.py`:
1. **Raw Source-File Reading (Not Strictly Isolated):** Lines 104–111 call `pd.read_csv()` on the complete `train_transaction.csv` (`usecols=RAW_TX_COLS`) and `train_identity.csv` (`usecols=["TransactionID", "DeviceInfo"]`) files, reading test-partition CSV rows into temporary DataFrames before joining. Because full CSV files were materialized, **strict raw-data isolation cannot be claimed**.
2. **Temporal Partition Filtering (`VERIFIED PASS`):** Lines 94–98 filter `train_df = df[(df["split"] == "train") & mature_mask]` immediately after `time_split()` and `strict_maturity_mask()`, retaining only the `204,091` mature development rows. The subsequent left join onto `train_df` (lines 119–123) discards all non-training rows.
3. **Feature-Engineering Access (`VERIFIED PASS`):** `build()` and `build_stage_3_4_1_candidate_columns()` (lines 138–149) operate exclusively on `merged` (`204,091` mature development rows). No test rows enter `X_base`, `X_cand`, `X_all`, or `dev_data`.
4. **Model-Training & Evaluation Access (`VERIFIED PASS`):** `run_dev_ablation()` asserts `"X_test" not in dev_data and "y_test" not in dev_data` (lines 189–190). No test-partition row was ever transformed, fitted, scored, calibrated, thresholded, or evaluated in Stage 3.4.1.

*Note:* This qualification does not indicate test leakage; it records that test-row exclusion occurred at the partition-join boundary rather than at the raw CSV-reading boundary.

---

## 9. Investigation E & F — Identity Join, Feature Definitions & Manifests (`VERIFIED PASS`)

- **Identity Join (`stage_3_4_1_experiments.py` lines 104–128):** Asserts `TransactionID` uniqueness on both CSVs, performs 1:1 left join on `_tid_str`, asserts `len(merged) == n_before` and `merged["transaction_id"].is_unique`, and sets `has_identity_record` (`1`/`0`).
- **Manifests (`stage_3_4_1_features.py` lines 19–64):**
  - `BASELINE_22_V1`: `22` features matching `matrix.feature_names(active_only=True)`.
  - `A4_production_mappable_v1`: `28` features (`BASELINE_22_V1` + `F01`, `F02`, `F03`, `F04`, `F07`, `F12`).
  - `B5_selected_benchmark`: `38` features (`BASELINE_22_V1` + `F05`, `F06`, `F08`, `F09` + missingness indicators, `F10`, `F11`).
  - All 14 run directories contain matching `manifest.json` files.

---

## 10. Investigation G — Encoder Fit Isolation (`VERIFIED PASS`)

- `fit_mask[:cut_val] = True` (`stage_3_4_1_experiments.py` lines 145–149) restricts `fit_frequency_encoders()` (`stage_3_4_1_features.py` lines 210–212) to `X_fit` (`153,068` rows) only for `DeviceInfo`, `card3`, `card2`, `M4`, and `M6`.
- `apply_frequency_encoders()` maps unseen/missing values deterministically to `0.0` (`lines 192–197`).

---

## 11. Investigation H — Calibration & Frozen-Threshold Evidence (`PARTIALLY VERIFIED` in report table; `VERIFIED PASS` in code & MLflow)

- `Calibrator().fit(...)` is fit strictly on `X_cal_fit` (`stage_3_4_1_experiments.py` line 223).
- `select_deployment_threshold(y_thresh, thresh_probs, max_fpr=0.01)` (line 225) selects the threshold on calibrated `X_thresh` probabilities (`fpr <= 0.01`), and `evaluate_frozen_threshold()` evaluates that exact threshold on `X_thresh`.
- **Caveat:** `X_thresh` recall and FPR are **selection-partition** measurements (not out-of-sample estimates).
- **Recovered Exact Frozen Thresholds from MLflow (`aegisflow-m3-stage-3-4-1-features`):**

| Exp ID | Model | `frozen_threshold` | `X_thresh` Recall | `X_thresh` FPR | `X_thresh` ECE | `X_val` PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `A0_baseline_22` | LightGBM | `0.31765` | 0.11857 | 0.00707 | 0.00441 | 0.28732 |
| `A1_base_plus_F01` | LightGBM | `0.23529` | 0.13870 | 0.00840 | 0.00535 | 0.27858 |
| `A2_base_plus_F01_F04` | LightGBM | `0.37681` | 0.08949 | 0.00553 | 0.00501 | 0.29240 |
| `A3_base_plus_F01_F04_F07` | LightGBM | `0.30000` | 0.11409 | 0.00933 | 0.00687 | 0.30230 |
| `A4_production_mappable_v1` | LightGBM | `0.37594` | 0.10738 | 0.00594 | 0.00490 | 0.33046 |
| `B0_base_plus_F05_F06` | LightGBM | `0.50000` | 0.14318 | 0.00605 | 0.00661 | 0.33907 |
| `B1_base_plus_F08_C` | LightGBM | `0.31250` | 0.30872 | 0.00584 | 0.00436 | 0.52999 |
| `B2_base_plus_F09_D` | LightGBM | `0.34921` | 0.13647 | 0.00984 | 0.00710 | 0.31467 |
| `B3_base_plus_F10_V` | LightGBM | `0.23077` | 0.22148 | 0.00574 | 0.00594 | 0.47797 |
| `B4_base_plus_F11_M` | LightGBM | `0.25000` | 0.12975 | 0.00881 | 0.00604 | 0.30147 |
| `B5_selected_benchmark` | LightGBM | `0.28120` | 0.38926 | 0.00994 | 0.00689 | 0.59575 |
| `A0_baseline_22` | XGBoost | `0.33333` | 0.09843 | 0.00564 | 0.00411 | 0.26224 |
| `A4_production_mappable_v1` | XGBoost | `0.40000` | 0.04922 | 0.00215 | 0.00786 | 0.28324 |
| `B5_selected_benchmark` | XGBoost | `0.27413` | 0.32662 | 0.00830 | 0.00454 | 0.56093 |

---

## 12. Investigation I — MLflow Experiment Integrity (`VERIFIED PASS`)

- Experiment ID `2` (`aegisflow-m3-stage-3-4-1-features`) in `.mlflow_isolated/mlflow.db` contains **14 unique `FINISHED` runs**, each matching its artifact directory (`model.joblib`, `calibrator.joblib`, `manifest.json`, `dev_summary.json`). Zero test metrics or test artifacts exist.

---

## 13. Investigation J — F01 Chronological Stability (`PARTIALLY VERIFIED` — Drift Observed)

Measured on development partitions only (`prepare_dev_only`):

| Partition | $N$ | `has_identity_record == 1` | Prevalence | Fraud Rate (`has_id=1`) | Fraud Rate (`has_id=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `X_fit` | 153,068 | 62,085 | **40.56%** | 3.7384% | 1.9410% |
| `X_val` | 20,409 | 3,658 | **17.92%** | 12.9579% | 1.9223% |
| `X_cal_fit` | 20,409 | 3,240 | **15.88%** | 13.3951% | 2.2191% |
| `X_thresh` | 10,205 | 1,728 | **16.93%** | 14.5833% | 2.3003% |

**Finding:** `F01` exhibits substantial non-stationarity across the 12-week training period (40.56% $\to$ 15.88%–17.92% prevalence), requiring drift monitoring if ever mapped to a production identity contract.

---

## 14. Investigation K — Experiment Comparability (`VERIFIED PASS`)

- All 11 LightGBM runs share identical partitions, `scale_pos_weight=1.0`, `num_leaves=63`, `min_child_samples=50`, `lr=0.05`, `early_stopping(60)`, and `select_deployment_threshold()` methodology.
- All 3 XGBoost runs share identical `params["xgboost"]` settings.
- `X_val` metrics are compared strictly within development partitions (never conflated with historical `X_test` metrics).

---

## 15. Test-Suite Evidence (From Existing Stage 3.4.1 Logs)

- `tests/m3/unit/test_m3_stage_3_4_1_features.py`: 6 passed (Stage 3.4.1 log).
- `tests/m3/unit/`: **294 passed, 0 failed in 227.10s** (`task-3714`).
- `tests/m2/unit/test_m2_parity.py`: **3 passed, 1 skipped** (`test_offline_online_parity_real_redis` skipped without live Redis).

---

## 16. Issues, Risks, and Mandatory Future-Stage Requirements

1. **Report Table Omission (Low):** `reports/m3_stage_3_4_1_feature_engineering.md` omitted `frozen_threshold` (`—`); resolved in Section 11 above.
2. **F03 Cold-Start & Serve-Parity Risk (Medium):** The canonical F03 contract (`current_amount / prior_mean_amount`, strictly prior transactions only, `NaN` on cold start or non-positive prior mean) must be preserved identically in any future inference path without substituting `0` or `1`.
3. **F01 Non-Stationarity (Medium):** `has_identity_record` prevalence drops from **40.56%** in `X_fit` to **15.88%–17.92%** in `X_val`/`X_cal_fit`/`X_thresh`, requiring a production identity-source contract and drift monitoring.
4. **Benchmark vs Production Gap (High):** `B5_selected_benchmark` (`val_ap = 0.59575`) relies on `BENCHMARK_ONLY` anonymized Vesta fields (`C1/C13/C14`, `V45/V87/V201`) and must not be interpreted as production performance. `A4_production_mappable_v1` (`val_ap = 0.33046`) remains the production-mappable development candidate, and no candidate is promoted.
5. **Mandatory Data-Boundary Requirement for Subsequent Stages:**
   - **Training-only data must be filtered at the source-reading boundary, not merely after complete CSV materialization.**
   - Prefer reading only permitted source rows/columns; if a complete source file must be parsed due to format limitations, explicitly document that strict raw-data isolation cannot be claimed.
   - Never load or inspect the held-out test partition for feature discovery, model development, feature selection, calibration, or threshold tuning, and never use test labels to guide development decisions. Preserve the one-time test-evaluation restriction.

---

## 17. Final Acceptance Decision

- **Stage 3.4.1 Integrity:** **ACCEPTED (`VERIFIED PASS`)** as a leakage-safe development-only feature engineering experiment.
- **Model Promotion:** **NOT AUTHORIZED.** No candidate has been evaluated on `X_test` in Stage 3.4.1, and `A4_production_mappable_v1` (`val_ap = 0.33046`) remains below the `0.60` PR-AUC gate.
- Awaiting explicit user authorization before any subsequent stage.
