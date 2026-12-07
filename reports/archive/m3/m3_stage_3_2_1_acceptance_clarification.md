# AegisFlow M3 — Stage 3.2.1: Final Acceptance Clarification

**Date:** November 30, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models`  
**Baseline HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`  
**Stage 3 MLflow Run:** `6feec6b7a45641449240c2a854643cdc` (`sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db`)  
**Scope:** Read-only verification and experiment-design refinement prior to Stage 3.3 authorization.

---

## Executive Summary & Acceptance Classifications

| Question | Classification | Summary Verdict |
| :--- | :--- | :--- |
| **A. Threshold-Selection Independence** | `PARTIALLY VERIFIED` | `select_deployment_threshold()` and `evaluate_frozen_threshold()` are implemented and unit-tested, but selecting the operating threshold on `X_val` (which is also used for early stopping and model selection) is **not fully independent**. Subdividing `X_cal` into `X_cal_fit` (20,409 rows) and `X_thresh` (10,205 rows) provides a clean, leakage-safe threshold-selection partition for Stage 3.3. |
| **B. LightGBM Class-Weight Discrepancy** | `VERIFIED PASS` | Reconciled from saved booster parameters and `X_fit` class counts (`148,981 / 4,087`): the exact value used in Stage 3 was **`36.452410080743824`**, not `44.47`. `44.47` was an unverified reporting error not present in any saved artifact, MLflow log, or `params.yaml`. Confirmed observations and causal hypotheses for iteration-1 stopping are strictly separated. |
| **C. Refined Stage 3.3 LightGBM Experiment Design** | `VERIFIED PASS` | Replaced the multi-factor Stage 3.2 matrix with a strict 5-step one-factor-at-a-time (OFAT) sequence starting with exact baseline reproduction, holding all non-target parameters, validation metrics, calibration, and threshold policies fixed. |

---

## A. Threshold-Selection Independence Analysis

**Classification:** `PARTIALLY VERIFIED`

### 1. Current Partition Usage in `train_fraud.py`
Inspection of `ml/src/aegis_ml/training/train_fraud.py` (`prepare()`, `evaluate()`, `main()`), `ml/src/aegis_ml/models/calibration.py`, and `ml/src/aegis_ml/evaluation/metrics.py` establishes the exact role of each partition in Stage 3:

| Partition | Rows | Fraud / Clean | Current Role(s) |
| :--- | :---: | :---: | :--- |
| **`X_fit`** | 153,068 | 4,087 / 148,981 | 1. Frequency-encoding map fitting (`encode_categoricals`)<br>2. Model parameter fitting (`train_xgboost`, `train_lightgbm`) |
| **`X_val`** | 20,409 | 796 / 19,613 | 1. Early stopping (`eval_set=[(X_val, y_val)]`)<br>2. Planned Stage 3.3 hyperparameter/model selection |
| **`X_cal`** | 30,614 | 1,262 / 29,352 | 1. Isotonic calibration fitting (`Calibrator.fit`) |
| **`X_test`** | 49,820 | 1,796 / 48,024 | 1. Retrospective metric & cost-curve evaluation (`recall_at_fpr`, `cost_curve`)<br>2. Champion selection in `train_fraud.py` line 273 (`max(results, key=...)`) |

### 2. Selection Bias Assessment
- **Using `X_val` for `select_deployment_threshold()`:** Because `X_val` directly governs early stopping (`best_iteration`) and Stage 3.3 hyperparameter selection, `X_val` is not independent of model selection. Additionally, `X_val` predictions are either uncalibrated (before `Calibrator.fit`) or scored by a calibrator fitted on a *later* temporal window (`X_cal`), which breaks temporal ordering for threshold calibration.
- **Using full `X_cal` for both calibration and thresholding:** Fitting `IsotonicRegression` on `X_cal` and then selecting the 1% FPR threshold on the same `X_cal` scores introduces in-sample calibration overfitting (step-function monotonicity bias).
- **Unit-test status:** The Stage 3.2 unit test (`test_select_deployment_threshold_and_frozen_evaluation` in `tests/m3/unit/test_m3_metrics.py`) verifies the mechanical contract of `select_deployment_threshold()` and `evaluate_frozen_threshold()` on synthetic arrays, **not** end-to-end partition independence in `train_fraud.py`.

### 3. Feasibility of Subdividing `X_cal`
Subdividing `X_cal` (30,614 rows, `2018-01-13 15:38:30` to `2018-01-23 23:59:54` UTC) temporally without modifying Policy A, the 30-day maturity horizon, or the 24-hour embargo is feasible:

| Split Option | `X_cal_fit` (Calibration Fitting) | `X_thresh` (Threshold Selection) | 1% FPR Negative Budget in `X_thresh` |
| :--- | :--- | :--- | :---: |
| **2/3 – 1/3 Split (Recommended)** | 20,409 rows (815 fraud, 19,594 clean) | 10,205 rows (447 fraud, 9,758 clean) | **97** false positives |
| **50/50 Split** | 15,307 rows (580 fraud, 14,727 clean) | 15,307 rows (682 fraud, 14,625 clean) | **146** false positives |

The **2/3 – 1/3 temporal split** preserves 20,409 rows (815 positives) for isotonic calibration while providing 10,205 strictly held-out, post-calibration rows (447 positives, 9,758 negatives) for threshold selection.

### 4. Recommended Leakage-Safe Procedure for Stage 3.3
1. **Model Fitting (`X_fit`):** Fit frequency encodings and tree parameters strictly on `X_fit`.
2. **Early Stopping & Hyperparameter Selection (`X_val`):** Monitor validation `average_precision` and select hyperparameters/early-stopping iteration strictly on `X_val`.
3. **Calibration Fitting (`X_cal_fit`):** Fit `Calibrator(method="isotonic")` strictly on raw predictions over the first 2/3 of `X_cal` (20,409 rows).
4. **Threshold Selection (`X_thresh`):** Transform `X_thresh` (final 1/3 of `X_cal`, 10,205 rows) with the frozen calibrator, then freeze the operating threshold via `select_deployment_threshold(y_thresh, probs_thresh, max_fpr=0.01)`.
5. **Final Test Evaluation (`X_test`):** Transform `X_test` with the frozen calibrator and evaluate the frozen threshold via `evaluate_frozen_threshold(y_test, probs_test, threshold)`. Report retrospective `recall_at_fpr(y_test, probs_test, 0.01)` separately as a descriptive benchmark metric only.

---

## B. LightGBM Class-Weight Reconciliation & Stopping Evidence

**Classification:** `VERIFIED PASS`

### 1. Exact Class-Weight Evidence
Inspection of all persisted artifacts, source code, and MLflow logs confirms:
1. **MLflow Run (`6feec6b7a45641449240c2a854643cdc`):** Logs 18 top-level parameters (`train_rows=153068`, `val_rows=20409`, `cal_rows=30614`, `test_rows=49820`, etc.). Nested model dictionaries (`params["xgboost"]`, `params["lightgbm"]`) were filtered out by `train_fraud.py` line 247 (`if not isinstance(v, dict)`), so `scale_pos_weight` was not logged to MLflow.
2. **Training Source Code (`ml/src/aegis_ml/models/fraud_models.py`):** Both `train_xgboost` (line 70) and `train_lightgbm` (line 103) compute `scale_pos_weight=pos_weight(y_tr)`, where `pos_weight` returns `(len(y_arr) - pos) / pos`.
3. **`X_fit` Partition Class Counts:** `N = 153,068`, `pos = 4,087`, `neg = 148,981`. Exact ratio: `148981 / 4087 = 36.452410080743824`.
4. **Saved Booster Parameters:**
   - `artifacts/fraud/lightgbm_model.joblib` `.get_params()["scale_pos_weight"]` = **`36.452410080743824`** (`min_child_samples = 50`, `num_leaves = 63`, `learning_rate = 0.05`, `n_estimators = 800`, `subsample = 0.8`, `colsample_bytree = 0.8`).
   - `artifacts/fraud/xgboost_model.joblib` `.get_params()["scale_pos_weight"]` = **`36.452410080743824`**.
5. **Origin of `44.47`:** A repository-wide search (`grep -rn "44.47"`) returned zero matches in `reports/`, `artifacts/`, `AEGISFLOW_AUDIT.md`, `docs/`, `ml/`, and `params.yaml`. The `44.47` figure in the Stage 3.1 summary text was a reporting error (not derived from any Stage 3 artifact or Policy A split).

### 2. Confirmed Observations vs. Causal Hypotheses (Iteration-1 Stopping)
- **Confirmed Observations:**
  - `lightgbm_model.joblib` has `best_iteration_ == 1`, `booster_.num_trees() == 1`, and `tree_info[0]["num_leaves"] == 63`.
  - `best_score_` recorded `valid_0` `average_precision = 0.15468945718650035` and `binary_logloss = 0.15420250756162385`.
  - `early_stopping(60)` was active during `fit()`.
  - `X_fit` fraud prevalence is `2.6701%` (`4,087 / 153,068`), whereas `X_val` fraud prevalence is `3.9002%` (`796 / 20,409`).
- **Causal Hypotheses (to be tested in Stage 3.3, not yet proven):**
  - *Hypothesis H1 (Leaf capacity):* `num_leaves=63` allowed tree 0 to partition `X_fit` aggressively, reaching a local peak in validation `average_precision` that subsequent `lr=0.05` trees failed to exceed within 60 rounds.
  - *Hypothesis H2 (Minimum leaf support):* `min_child_samples=50` on 153,068 rows permitted small, high-variance leaves that degraded validation ranking in rounds 2–61.
  - *Hypothesis H3 (Gradient scaling):* `scale_pos_weight=36.4524` amplified positive gradients, destabilizing margin updates after round 1.

---

## C. Refined Stage 3.3 LightGBM Experiment Design

**Classification:** `VERIFIED PASS`

Instead of a Cartesian grid, Stage 3.3 will execute a **controlled one-factor-at-a-time (OFAT) sequence**:

### Shared Fixed Protocol Across All Experiments
- **Fixed Split & Features:** Policy A (`204,091` mature train, `49,820` test), 22 active features, `benchmark_entity_id`, `seed=42`.
- **Fixed Training Parameters (unless varied by the experiment):** `n_estimators=800`, `learning_rate=0.05`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, `n_jobs=4`.
- **Validation Metric & Early Stopping:** `eval_metric="average_precision"` on `X_val` (`20,409` rows), `early_stopping(60)`.
- **Calibration Procedure:** Fit `Calibrator(method="isotonic")` on `X_cal_fit` (`20,409` rows).
- **Threshold-Selection Procedure:** Select frozen threshold on `X_thresh` (`10,205` rows) via `select_deployment_threshold(..., max_fpr=0.01)` and evaluate out-of-sample via `evaluate_frozen_threshold` on `X_test` (also log retrospective `recall_at_fpr` on `X_test` for Stage 3 comparison).
- **Unchanged Acceptance Gates:** Recall @ 1% FPR $\ge 0.50$, PR-AUC $\ge 0.60$, Lift over rules $\ge 0.30$, ECE $\le 0.05$, Typology detection $\ge 0.80$ (min share $\ge 0.30$), Challenger relative lift margin $\ge 0.02$.

### Controlled OFAT Sequence

| Step | Experiment | Varied Parameter(s) | Held Fixed from Baseline | Required Recorded Evidence |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **EXP-3.3.1: Baseline Reproduction** | None (`num_leaves=63`, `min_child_samples=50`, `scale_pos_weight=36.4524`) | All Stage 3 parameters | Confirm exact reproduction (`best_iteration_=1`, `valid_0 AP=0.15469`, `num_trees=1`). |
| **2** | **EXP-3.3.2: Leaf-Capacity Sweep** | `num_leaves`: `[15, 31]` | `min_child_samples=50`, `scale_pos_weight=36.4524`, `lr=0.05` | `best_iteration_`, `num_trees`, validation `average_precision` curve, frozen & retrospective test Recall@1%FPR, PR-AUC, ECE. |
| **3** | **EXP-3.3.3: Min-Child-Samples Sweep** | `min_child_samples`: `[100, 200]` | `num_leaves=63`, `scale_pos_weight=36.4524`, `lr=0.05` | `best_iteration_`, `num_trees`, validation `average_precision` curve, frozen & retrospective test Recall@1%FPR, PR-AUC, ECE. |
| **4** | **EXP-3.3.4: Positive-Class-Weight Sweep** | `scale_pos_weight`: `[1.0, 6.04]` ($\sqrt{36.45}$) | `num_leaves=63`, `min_child_samples=50`, `lr=0.05` | `best_iteration_`, `num_trees`, validation `average_precision` curve, frozen & retrospective test Recall@1%FPR, PR-AUC, ECE. |
| **5** | **EXP-3.3.5: Conditional Interaction** *(only if Steps 2–4 show partial improvement)* | Best `num_leaves` $\times$ best `scale_pos_weight` (optional `lr=0.03`) | Best `min_child_samples` from Step 3 | Full metric suite + gate comparison against Stage 3 XGBoost (`Recall=0.1264`, `PR-AUC=0.1418`). |

---

## D. Compliance & State Confirmation

- **No training was launched.**
- **Original Stage 3 artifacts (`artifacts/fraud/*`, `reports/m3_fraud.*`) remain intact.**
- **Original MLflow run (`6feec6b7a45641449240c2a854643cdc`) remains unchanged.**
- **No model was promoted or registered.**
- **No M2 contract was modified.**
- **Git branch (`feature/m3-fraud-models`) and HEAD (`b9a24a13cdd5103058e52e2b04092ddfc4ed3333`) remain unchanged.**

Awaiting explicit authorization before starting Stage 3.3.
