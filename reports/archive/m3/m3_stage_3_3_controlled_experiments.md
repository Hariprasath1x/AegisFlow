# AegisFlow M3 — Stage 3.3: Controlled Model Experiments Evidence Report

**Execution Date:** November 30, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models`  
**Baseline HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`  
**Isolated MLflow URI:** `sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db`  
**MLflow Experiment:** `aegisflow-m3-stage-3-3`  
**Original Stage 3 MLflow Run Preserved:** `6feec6b7a45641449240c2a854643cdc` (`FINISHED`, unaltered)  

---

## 1. Executive Summary

Stage 3.3 executed 9 controlled, sequential LightGBM experiments under the immutable Policy A / Design B split (`204,091` mature training rows, `49,820` test rows, 22 active features, `benchmark_entity_id`) using a leakage-safe chronological `X_cal_fit` / `X_thresh` subdivision of `X_cal`.

### Key Findings:
1. **Baseline One-Tree Failure Reproduced (`VERIFIED PASS`):** `exp_01_baseline` (`num_leaves=63`, `min_child_samples=50`, `scale_pos_weight=36.4524`) reproduced the exact Stage 3 failure (`best_iteration_=1`, `num_trees=1`, `valid_0 average_precision=0.15469`).
2. **Causal Root Cause Proven (`VERIFIED PASS`):**
   - Varying `num_leaves` (`15`, `31`) or `min_child_samples` (`100`, `200`) alone kept `best_iteration_=1` (`num_trees=1`).
   - Reducing `scale_pos_weight` to `6.04` unlocked `6` trees (`val_pr_auc=0.23767`), and `scale_pos_weight=1.0` (`exp_04_spw_1_0`) unlocked **`127` trees** and nearly doubled validation PR-AUC (`0.15469` $\to$ **`0.28834`**).
   - `eval_history.json` from `exp_01_baseline` proves that `average_precision` actually improved from round 1 to 10 (`0.15469` $\to$ `0.20293`), while `binary_logloss` degraded monotonically (`0.15420` $\to$ `0.23762`). Because LightGBM `early_stopping(60)` defaults to `first_metric_only=False` and monitors both `average_precision` and `binary_logloss`, the `36.45x` positive-weight distortion of `binary_logloss` triggered early stopping at iteration 1.
3. **Development-Only Candidate Selection (`VERIFIED PASS`):** `exp_04_spw_1_0` was selected strictly on development evidence (`val_pr_auc = 0.28834`, `val_roc_auc = 0.81957`, `frozen_threshold = 0.310345`).
4. **Frozen Test Evaluation & Gate Verdict (`VERIFIED FAIL` on Promotion Gates):**
   - On `X_test`, frozen `exp_04_spw_1_0` achieved **PR-AUC `0.15047`** (beating Stage 3 XGBoost's `0.14185`), **ROC-AUC `0.75737`** (vs XGBoost's `0.74063`), **ECE `0.00357`**, **Lift over rules `+6.3478`**, and **Recall `0.09410`** at **FPR `0.00691`** ($\le 0.01$).
   - However, **Recall @ 1% FPR (`0.0941 < 0.50`)** and **PR-AUC (`0.1505 < 0.60`)** still **FAIL** the mandatory M3 acceptance gates.
   - **No model was promoted or registered.**

---

## 2. Initial Git Branch, HEAD, and Status

- **Branch:** `feature/m3-fraud-models`
- **HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`
- **Preservation:** All existing Stage 1–3.2.1 modifications and untracked files were preserved; no `git reset`, `git clean`, `git stash`, or `git add .` was used.

---

## 3. Source Files Inspected and Changed

- **Inspected:** `ml/src/aegis_ml/training/train_fraud.py`, `ml/src/aegis_ml/models/fraud_models.py`, `ml/src/aegis_ml/models/calibration.py`, `ml/src/aegis_ml/evaluation/metrics.py`, `ml/src/aegis_ml/evaluation/gates.py`, `params.yaml`.
- **Modified:**
  - `ml/src/aegis_ml/models/fraud_models.py`: Allowed `train_lightgbm` to accept an explicit `params.get("scale_pos_weight")` override (defaulting to `pos_weight(y_tr)` when omitted or `None`).
- **Created:**
  - `ml/src/aegis_ml/training/stage_3_3_experiments.py`: Isolated Stage 3.3 experiment runner, `split_calibration_and_threshold()`, `select_best_candidate()`, and `evaluate_frozen_candidate_on_test()`.
  - `tests/m3/unit/test_m3_stage_3_3_experiments.py`: Focused unit tests for chronological split, parameter isolation, MLflow/artifact isolation, and frozen test evaluation.
- **Unchanged:** `train_fraud.py`, `params.yaml`, M2 contracts, M3 acceptance gates, and original Stage 3 artifacts.

---

## 4. Dataset and Temporal Partition Verification

Verified directly from `prepare(params)` using `params.yaml`:

| Partition | Rows | Fraud Positives | Role |
| :--- | :---: | :---: | :--- |
| `X_fit` | 153,068 | 4,087 | Frequency encoding & model fitting |
| `X_val` | 20,409 | 796 | Early stopping & dev model selection |
| `X_cal` (total) | 30,614 | 1,262 | Chronologically subdivided (see Section 5) |
| `X_test` | 49,820 | 1,796 | Single frozen out-of-sample evaluation |

---

## 5. `X_cal_fit` and `X_thresh` Chronological Split Evidence

`X_cal` (30,614 rows) was split chronologically 2/3 – 1/3 via `split_calibration_and_threshold()`:

| Sub-Partition | Rows | Fraud | Timestamp Range (UTC) | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| **`X_cal_fit`** | 20,409 | 815 | `2018-01-13 15:38:30` $\to$ `2018-01-20 14:55:23` | Isotonic calibration fitting (`Calibrator.fit`) |
| **`X_thresh`** | 10,205 | 447 | `2018-01-20 14:55:38` $\to$ `2018-01-23 23:59:54` | Frozen threshold selection ($\le 1\%$ FPR) |

Indices are strictly disjoint and monotonically ordered.

---

## 6. Original Baseline Reproduction Results

**`exp_01_baseline` (`VERIFIED PASS`):**
- Parameters: `num_leaves=63`, `min_child_samples=50`, `scale_pos_weight=36.452410080743824`, `lr=0.05`, `n_estimators=800`, `subsample=0.8`, `colsample_bytree=0.8`, `early_stopping_rounds=60`, `seed=42`.
- Result: `best_iteration = 1`, `num_trees = 1`, `valid_0 average_precision = 0.15469`, `valid_0 binary_logloss = 0.15420`.
- Matches Stage 3 `artifacts/fraud/lightgbm_model.joblib` (`best_iteration_=1`, `num_trees=1`, `average_precision=0.15468945718650035`) exactly.

---

## 7. Experiment Configurations & MLflow Run IDs

All runs logged under `MLFLOW_TRACKING_URI=sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db`, experiment `aegisflow-m3-stage-3-3`:

| Exp ID | Varied Parameter(s) | Fixed Baseline Params | MLflow Run ID | Artifact Subdirectory | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `exp_01_baseline` | None | `leaves=63, mcs=50, spw=36.4524` | `c022355a0ee14ea2bc6e9b7df233af8a` | `stage_3_3/exp_01_baseline` | `VERIFIED PASS` |
| `exp_02_leaves_15` | `num_leaves=15` | `mcs=50, spw=36.4524` | `e13f392873da4e41b4f364f6e6472dda` | `stage_3_3/exp_02_leaf_capacity/leaves_15` | `VERIFIED PASS` |
| `exp_02_leaves_31` | `num_leaves=31` | `mcs=50, spw=36.4524` | `fec05602d0084d41a7d0664354ad1093` | `stage_3_3/exp_02_leaf_capacity/leaves_31` | `VERIFIED PASS` |
| `exp_03_min_child_100` | `min_child_samples=100` | `leaves=63, spw=36.4524` | `96772dce213f4e7baa91309ce586cd4d` | `stage_3_3/exp_03_min_child_samples/mcs_100` | `VERIFIED PASS` |
| `exp_03_min_child_200` | `min_child_samples=200` | `leaves=63, spw=36.4524` | `a76c780f1ad34767ba76fdc2c394bc84` | `stage_3_3/exp_03_min_child_samples/mcs_200` | `VERIFIED PASS` |
| `exp_04_spw_1_0` | `scale_pos_weight=1.0` | `leaves=63, mcs=50` | `e560e1f15862443bad1ce78aed5380fb` | `stage_3_3/exp_04_class_weight/spw_1_0` | `VERIFIED PASS` |
| `exp_04_spw_6_04` | `scale_pos_weight=6.04` | `leaves=63, mcs=50` | `6c39d23a612b489ca0783654b1c51216` | `stage_3_3/exp_04_class_weight/spw_6_04` | `VERIFIED PASS` |
| `exp_05_spw1_leaves31` | `spw=1.0, num_leaves=31` | `mcs=50` | `169d08e3d570476292696800f709bca0` | `stage_3_3/exp_05_interaction/spw1_leaves31` | `VERIFIED PASS` |
| `exp_05_spw1_leaves31_mcs100` | `spw=1.0, leaves=31, mcs=100` | `lr=0.05` | `c2e80d8f2ddb4c08a4f7ce859ffd9c04` | `stage_3_3/exp_05_interaction/spw1_leaves31_mcs100` | `VERIFIED PASS` |

---

## 8. Candidate Comparison Table (Development Partitions Only)

| Exp ID | Trees | Best Iter | Dur (s) | `X_val` PR-AUC | `X_val` ROC-AUC | Frozen Thr | `X_thresh` Recall | `X_thresh` FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_01_baseline` | 1 | 1 | 1.062 | 0.15469 | 0.76396 | 0.39062 | 0.02908 | 0.00092 |
| `exp_02_leaves_15` | 1 | 1 | 0.466 | 0.13770 | 0.73736 | 0.49020 | 0.02908 | 0.00072 |
| `exp_02_leaves_31` | 1 | 1 | 0.633 | 0.15764 | 0.75715 | 0.49020 | 0.02908 | 0.00072 |
| `exp_03_min_child_100` | 1 | 1 | 0.877 | 0.15522 | 0.76669 | 0.39062 | 0.02908 | 0.00092 |
| `exp_03_min_child_200` | 1 | 1 | 0.832 | 0.15471 | 0.76375 | 0.47170 | 0.02908 | 0.00123 |
| **`exp_04_spw_1_0`** | **127** | **127** | 2.052 | **0.28834** | **0.81957** | 0.31034 | 0.11409 | 0.00615 |
| `exp_04_spw_6_04` | 6 | 6 | 0.926 | 0.23767 | 0.79141 | 0.28571 | 0.12752 | 0.00646 |
| `exp_05_spw1_leaves31` | 185 | 185 | 1.864 | 0.28644 | 0.81745 | 0.29167 | 0.09843 | 0.00625 |
| `exp_05_spw1_leaves31_mcs100` | 191 | 191 | 1.750 | 0.28407 | 0.81918 | 0.32727 | 0.13423 | 0.00933 |

---

## 9. LightGBM Root-Cause Investigation (`VERIFIED PASS`)

### Verified Observations:
- `exp_01_baseline` (`scale_pos_weight=36.4524`) validation history across rounds 1–10:
  - `average_precision`: `[0.15469, 0.18536, 0.18190, 0.18840, 0.19586, 0.19765, 0.19725, 0.19695, 0.20102, 0.20293]` (improving!)
  - `binary_logloss`: `[0.15420, 0.16105, 0.17018, 0.17914, 0.18811, 0.19813, 0.20928, 0.21903, 0.22823, 0.23762]` (worsening monotonically!)
- `exp_02` (`num_leaves`) and `exp_03` (`min_child_samples`) remained stuck at `best_iteration_=1`.
- `exp_04_spw_6_04` trained 6 trees; `exp_04_spw_1_0` trained 127 trees (`val_pr_auc=0.28834`).

### Proven Root Cause:
In `lgb.LGBMClassifier(objective="binary")`, passing `eval_metric="average_precision"` causes LightGBM to monitor **both** `binary_logloss` and `average_precision`. Because `early_stopping(60)` defaults to `first_metric_only=False`, **both** metrics must improve to reset patience. With `scale_pos_weight=36.4524`, positive-class gradient scaling distorted predicted probabilities away from true priors, causing `binary_logloss` on `X_val` to worsen after iteration 1 even while `average_precision` was rising. Early stopping halted at round 61 and reverted to iteration 1. Removing the 36.45x weight (`scale_pos_weight=1.0`) eliminated logloss divergence and allowed 127 boosting rounds.

---

## 10. Calibration & Threshold-Selection Methodology

1. Model fit on `X_fit` (153,068 rows).
2. Early stopping & candidate selection on `X_val` (20,409 rows).
3. Isotonic calibration (`Calibrator()`) fit strictly on `X_cal_fit` (20,409 rows).
4. Operating threshold frozen via `select_deployment_threshold(y_thresh, probs_thresh, max_fpr=0.01)` on calibrated `X_thresh` (10,205 rows).
5. `X_test` (49,820 rows) accessed **once** for the single selected candidate.

---

## 11. Candidate-Selection Decision

- **Selected Candidate:** `exp_04_spw_1_0` (`scale_pos_weight=1.0`, `num_leaves=63`, `min_child_samples=50`).
- **Selection Basis (Dev-Only):** Highest `X_val` PR-AUC (`0.28834`) and highest `X_val` ROC-AUC (`0.81957`) across all 9 runs; `X_thresh` recall `0.11409` at FPR `0.00615` (`frozen_threshold = 0.3103448275862069`).
- **Top 10 Feature Importances (`exp_04_spw_1_0`):** `device_accounts_7d` (1017), `cat__region` (882), `hour_of_day` (564), `cat__email_domain` (550), `amount_sum_minor_1m` (542), `amount` (528), `amount_zscore` (519), `amount_sum_minor_7d` (471), `amount_sum_minor_1h` (395), `amount_sum_minor_24h` (355).

---

## 12. Frozen Test Evaluation (`exp_04_spw_1_0` on `X_test`, $N=49,820$)

1. **Threshold-Free Test Metrics:**
   - **PR-AUC:** `0.15047` (vs Stage 3 LightGBM `0.10507`, Stage 3 XGBoost `0.14185`)
   - **ROC-AUC:** `0.75737` (vs Stage 3 LightGBM `0.70976`, Stage 3 XGBoost `0.74063`)
   - **ECE:** `0.00357`
   - **Brier Score:** `0.03280`
2. **Frozen Operating-Point Test Metrics (`threshold = 0.3103448275862069`):**
   - **Recall:** `0.09410` (9.41%)
   - **Actual FPR:** `0.00691` (0.69% $\le 1.0\%$)
   - **Precision:** `0.33733` (33.73%)
   - **Flag Rate:** `0.01006` (1.01%)
   - **Confusion Matrix:** `TN=47,692`, `FP=332`, `FN=1,627`, `TP=169`
   - **Lift over Rules (`0.01281`):** `+6.3478` (+634.8%)
3. **Retrospective Diagnostic (`recall_at_fpr` on `X_test`):**
   - On `X_test`, `recall_at_fpr` returned `0.09410` at `threshold = 0.3103448275862069`, `FPR = 0.00691` (due to isotonic step-function discretization around `0.31034`).

---

## 13. Comparison Against Original Acceptance Gates

| Acceptance Gate | Required | Measured (`exp_04_spw_1_0`) | Verdict |
| :--- | :---: | :---: | :--- |
| **Recall @ 1% FPR** | $\ge 0.5000$ | `0.0941` | **`VERIFIED FAIL`** |
| **Lift over Rules** | $\ge 0.3000$ | `+6.3478` | **`VERIFIED PASS`** |
| **PR-AUC** | $\ge 0.6000$ | `0.1505` | **`VERIFIED FAIL`** |
| **ECE** | $\le 0.0500$ | `0.0036` | **`VERIFIED PASS`** |
| **Typology Detection** | $\ge 0.8000$ | `NOT_EVALUATED` (ML unpromoted; graph-only 100%) | **`NOT EVALUATED`** |
| **Promotion Status** | All pass | 2 Pass / 2 Fail | **BLOCKED (Not Promoted)** |

---

## 14. Fraud-Dollar Evaluation (`exp_04_spw_1_0` @ Frozen Threshold)

- **Total Test Fraud Dollars:** `$294,008.15`
- **Caught Fraud Dollars:** `$22,764.81` (`7.74%` dollar capture rate)
- **Missed Fraud Dollars:** `$271,243.34` (`92.26%`)

---

## 15. Artifact Locations & MLflow References

- **Stage 3.3 Artifacts:** `artifacts/fraud/stage_3_3/`
  - `exp_1_to_4_summaries.json`, `all_dev_summaries.json`
  - `final_selected_candidate/` (`model.joblib`, `calibrator.joblib`, `dev_summary.json`, `eval_history.json`, `frozen_test_evaluation.json`)
- **MLflow Experiment:** `aegisflow-m3-stage-3-3` in `sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db` (9 run IDs listed in Section 7).

---

## 16. Focused & Broader Regression Test Results

- **Focused Stage 3.3 Tests:** `tests/m3/unit/test_m3_stage_3_3_experiments.py` — **4 passed**.
- **Full M3 Unit Suite:** `MPLBACKEND=Agg PYTHONPATH=ml/src:. .venv-m2/bin/pytest tests/m3/unit/ -v` — **288 passed, 0 failed in 227.06s (03:47)**.

---

## 17. M2 Parity Results

- `PYTHONPATH="ml/src:services/ingestion/src:tests" .venv-m2/bin/pytest tests/m2/unit/test_m2_parity.py -v` — **3 passed, 1 skipped** (`test_offline_online_parity_real_redis` skipped because no live Redis server is running; `fakeredis` parity passed).

---

## 18. Original Stage 3 Artifact & MLflow Preservation Verification

- `artifacts/fraud/` original files (`xgboost_model.joblib`, `lightgbm_model.joblib`, `metrics.json`, `y_test.npy`, etc.) remain untouched.
- Original MLflow run `6feec6b7a45641449240c2a854643cdc` remains `FINISHED` and unmodified.

---

## 19. Model Promotion Status

- **No model was promoted or registered.** `MlflowClient().search_registered_models()` is `[]` (no `@champion` or `@challenger` aliases exist).

---

## 20. Unresolved Issues & Recommendations

1. **Feature Signal Ceiling on IEEE-CIS (22 Active Features):** Fixing LightGBM training boosted test PR-AUC from `0.10507` to `0.15047` (surpassing XGBoost's `0.14185`), and ROC-AUC to `0.75737`, but `PR-AUC=0.1505` and `Recall@1%FPR=0.0941` remain far below the `0.60` / `0.50` gates. Bridging this gap will require authorized, leakage-safe feature enrichment (e.g., IEEE-CIS `V`/`C`/`D` behavioral aggregations or entity-level velocity/frequency features) rather than hyperparameter tuning alone.
2. **LightGBM Early-Stopping Metric Configuration:** In `train_lightgbm`, consider passing `lgb.early_stopping(es_rounds, first_metric_only=True, verbose=False)` (or monitoring `average_precision` cleanly) in a future authorized change so `binary_logloss` never prematurely halts `average_precision` optimization if class weighting is used.
