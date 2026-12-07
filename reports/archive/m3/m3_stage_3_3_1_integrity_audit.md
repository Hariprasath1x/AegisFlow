# AegisFlow M3 — Stage 3.3.1: Final Experiment Integrity Audit

**Audit Date:** November 30, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models`  
**Baseline HEAD:** `b9a24a13cdd5103058e52e2b04092ddfc4ed3333`  
**Audited MLflow Experiment:** `aegisflow-m3-stage-3-3` (`sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db`)  
**Stage 3 MLflow Run Preserved:** `6feec6b7a45641449240c2a854643cdc` (`FINISHED`)  
**Audit Scope:** Strictly read-only verification of Stage 3.3 implementation, LightGBM early-stopping root cause, calibration/threshold isolation, candidate selection, and acceptance gates.

---

## Executive Conclusions

1. **Is the Stage 3.3 experimental methodology accepted?** **Yes (`VERIFIED PASS`).** All 9 runs were executed sequentially under immutable Policy A / Design B splits with unique MLflow run IDs, isolated artifact directories, and development-only candidate selection.
2. **Is the LightGBM root-cause explanation proven or partially proven?** **Proven (`VERIFIED PASS`).** Verified `eval_history.json`, `lgb.early_stopping` signature (`first_metric_only=False`), and the single-factor `exp_04_spw_1_0` run prove that `scale_pos_weight=36.4524` caused `binary_logloss` to deteriorate monotonically from round 1 (`0.154203` $\to$ `0.430421`), triggering `early_stopping(60)` at round 61 and reverting to `best_iteration_=1`, even while `average_precision` climbed (`0.154689` $\to$ `0.256063`).
3. **Are calibration and threshold selection leakage-safe?** **Yes (`VERIFIED PASS`).** `X_cal` is chronologically split into disjoint `X_cal_fit` (20,409 rows) and `X_thresh` (10,205 rows); isotonic calibration is fit only on `X_cal_fit`; threshold selection operates only on calibrated `X_thresh` predictions; `X_test` is never touched during threshold selection or calibrator fitting.
4. **Is frozen test evaluation valid?** **Yes (`VERIFIED PASS`).** Evaluated once on `X_test` using the unchanged `(model, calibrator, threshold=0.3103448275862069)` from `exp_04_spw_1_0`.
5. **Does the selected candidate pass mandatory M3 acceptance gates?** **No (`VERIFIED FAIL`).** `recall_at_1pct_fpr` (`0.0941 < 0.50`) and `pr_auc` (`0.1505 < 0.60`) fail mandatory gates. No model promotion is permitted.
6. **Should further work focus on controlled feature engineering rather than additional hyperparameter tuning?** **Yes (`VERIFIED PASS`).** Removing the LightGBM early-stopping defect unlocked 127 trees and lifted test PR-AUC from `0.10507` to `0.15047` (surpassing XGBoost's `0.14185`), yet both GBDT families remain ~0.45 PR-AUC below the `0.60` gate, demonstrating a feature-signal ceiling on the 22 active IEEE-CIS features.

---

## Workstream A — LightGBM Early-Stopping Root-Cause Verification

**Classification:** `VERIFIED PASS`

### Verified Facts
1. **Evaluation Metric Configuration & Ordering:** In [fraud_models.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/models/fraud_models.py#L98-L123), `LGBMClassifier(objective="binary", ...)` is fitted with `eval_set=[(X_val, y_v)]` and `eval_metric="average_precision"`. LightGBM monitors **both** `average_precision` and the objective's built-in `binary_logloss`, confirmed in [exp_01_baseline/eval_history.json](file:///Users/hariprasathc/Projects/aegisflow/artifacts/fraud/stage_3_3/exp_01_baseline/eval_history.json) (`keys: ['average_precision', 'binary_logloss']`).
2. **Early-Stopping Callback & `first_metric_only`:** Line 115 calls `lgb.early_stopping(es_rounds, verbose=False)` with `es_rounds=60`. Inspecting `inspect.signature(lgb.early_stopping)` in LightGBM 4.6.0 confirms the default is `first_metric_only: bool = False` (requiring **all** monitored metrics to improve to reset patience).
3. **Complete Baseline Validation Trajectory (`exp_01_baseline`, 61 rounds):**
   - `average_precision`: Started at `0.154689` (round 1), climbed to `0.197651` (round 6), and reached its maximum **`0.256063` at round 61** (`argmax(AP)+1 == 61`).
   - `binary_logloss`: Started at its minimum **`0.154203` at round 1** (`argmin(logloss)+1 == 1`), and deteriorated monotonically every round (`0.161053`, `0.170180`, ..., `0.430421` at round 61).
4. **Which Metric Determined `best_iteration_`:** `binary_logloss` peaked at round 1 and failed to improve for 60 consecutive rounds (rounds 2–61), triggering termination at round 61 and retaining `best_iteration_=1` (1 tree).
5. **Single-Factor Isolation (`exp_04_spw_1_0` vs `exp_01_baseline`):** Diffing `params` in [all_dev_summaries.json](file:///Users/hariprasathc/Projects/aegisflow/artifacts/fraud/stage_3_3/all_dev_summaries.json) confirms only `scale_pos_weight` changed (`36.452410080743824` $\to$ `1.0`).

### Causal Chain Assessment
- **Class weighting $\to$ logloss deterioration:** **Proven** (`scale_pos_weight=36.4524` shifts predicted probabilities upward relative to the `3.90%` `X_val` base rate, increasing binary cross-entropy every boosting step; setting `scale_pos_weight=1.0` eliminated this divergence and ran 127 rounds).
- **Logloss deterioration $\to$ early stopping at iteration 1:** **Proven** (`first_metric_only=False` + monotonic logloss worsening from round 1).
- **Early-stopping config $\to$ 1-tree retained model:** **Proven** (`best_iteration_=1` restored tree 0 only).
- *Note on remediation:* Disabling early stopping is not recommended (risks overfitting); instead, either `scale_pos_weight=1.0` (with post-hoc calibration) or `first_metric_only=True` when `eval_metric="average_precision"` should be evaluated in an authorized future stage.

---

## Workstream B — Calibration and Threshold Implementation

**Classification:** `VERIFIED PASS`

1. **Chronological Disjointness:** [split_calibration_and_threshold](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/training/stage_3_3_experiments.py#L43-L80) slices `X_cal` sequentially (`iloc[:cut]`, `iloc[cut:]` with `cut = int(30614 * 2/3) = 20409`) and asserts `set(X_cal_fit.index).isdisjoint(set(X_thresh.index))`. Verified in `dev_summary.json`: `X_cal_fit = 20,409`, `X_thresh = 10,205`.
2. **Exclusive Calibration Fitting:** [run_single_experiment](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/training/stage_3_3_experiments.py#L123-L128) calls `Calibrator().fit(model.predict_proba(X_cal_fit)[:, 1], y_cal_fit)` ([Calibrator.fit](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/models/calibration.py#L67-L74)).
3. **Calibrated Threshold Selection & 1% FPR:** `thresh_probs = calibrator.transform(model.predict_proba(X_thresh)[:, 1])`, then [select_deployment_threshold](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/evaluation/metrics.py#L252-L268) calls `recall_at_fpr(y_thresh, thresh_probs, max_fpr=0.01)`. In `recall_at_fpr`, `roc_curve` orders unique thresholds descending and `np.argmax(np.where(fpr <= 0.01, tpr, -1.0))` selects the highest-TPR operating point strictly satisfying `fpr <= 0.01` (`exp_04_spw_1_0` `thresh_fpr = 0.006149 <= 0.01`).
4. **Frozen Evaluation & No Refitting:** [evaluate_frozen_candidate_on_test](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/training/stage_3_3_experiments.py#L229-L296) loads the saved `model.joblib`, `calibrator.joblib`, and `frozen_threshold = 0.3103448275862069` without refitting or test-derived tuning.

---

## Workstream C — Candidate Selection and Test-Evaluation Integrity

**Classification:** `VERIFIED PASS`

- **9 Unique MLflow Run IDs (`aegisflow-m3-stage-3-3`):**
  1. `exp_01_baseline`: `c022355a0ee14ea2bc6e9b7df233af8a`
  2. `exp_02_leaves_15`: `e13f392873da4e41b4f364f6e6472dda`
  3. `exp_02_leaves_31`: `fec05602d0084d41a7d0664354ad1093`
  4. `exp_03_min_child_100`: `96772dce213f4e7baa91309ce586cd4d`
  5. `exp_03_min_child_200`: `a76c780f1ad34767ba76fdc2c394bc84`
  6. `exp_04_spw_1_0`: `e560e1f15862443bad1ce78aed5380fb`
  7. `exp_04_spw_6_04`: `6c39d23a612b489ca0783654b1c51216`
  8. `exp_05_spw1_leaves31`: `169d08e3d570476292696800f709bca0`
  9. `exp_05_spw1_leaves31_mcs100`: `c2e80d8f2ddb4c08a4f7ce859ffd9c04`
- **Development-Only Selection:** [select_best_candidate](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/training/stage_3_3_experiments.py#L213-L226) ranks exclusively by `(val_pr_auc, thresh_recall)` and selected `exp_04_spw_1_0`.
- **Single Frozen Test Evaluation:** [frozen_test_evaluation.json](file:///Users/hariprasathc/Projects/aegisflow/artifacts/fraud/stage_3_3/final_selected_candidate/frozen_test_evaluation.json) is bound to `exp_04_spw_1_0`, clearly separating `threshold_free` (`pr_auc=0.15047`, `roc_auc=0.75737`, `ece=0.00357`) from `frozen_operating_point` (`threshold=0.310345`, `recall=0.09410`, `fpr=0.00691`, `tp=169`, `fp=332`).
- **Stage 3 Preservation:** Original MLflow run `6feec6b7a45641449240c2a854643cdc` (`FINISHED`) and `artifacts/fraud/` baseline files remain intact; `search_registered_models()` is `[]`.

---

## Workstream D — Acceptance-Gate Interpretation

**Classification:** `VERIFIED FAIL` (Candidate does not meet promotion requirements)

Checked against [gates.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/evaluation/gates.py#L8-L14):
- **Recall @ Frozen Threshold (`0.310345`) vs Gate ($\ge 0.50$):** `0.0941` $\to$ **`VERIFIED FAIL`** (retrospective test-derived 1% FPR recall is also `0.0941` due to isotonic step discretization).
- **PR-AUC vs Gate ($\ge 0.60$):** `0.1505` $\to$ **`VERIFIED FAIL`**.
- **Lift over Rules vs Gate ($\ge 0.30$):** `+6.3478` $\to$ **`VERIFIED PASS`**.
- **ECE vs Gate ($\le 0.05$):** `0.0036` $\to$ **`VERIFIED PASS`**.
- **Typology Detection ($\ge 0.80$):** **`NOT EVALUATED`** for ML (no `@champion` promoted; graph-only detection remains decoupled).

Because two mandatory gates fail and typology ML evaluation is `NOT EVALUATED`, **no model promotion is permitted**.
