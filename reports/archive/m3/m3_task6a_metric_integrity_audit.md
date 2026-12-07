# AegisFlow M3 — Task 6A: Post-Experiment Metric Integrity Audit

**Date:** December 4, 2026  
**Audited Experiment:** `task6_xgb_core_n1200_seed42`  
**Artifact Directory:** `artifacts/fraud/controlled_core_experiments/task6_xgb_core_n1200_seed42/`  
**Audited Report:** `reports/m3_task6_xgboost_controlled_experiment.md`  
**Audit Mode:** Strictly read-only (no model training, inference, calibration, threshold reselection, Stage D reruns, gate/ADR edits, or Git operations).

---

## 1. Executive Summary & Audit Conclusion

All reported metrics, confusion-matrix counts, frozen thresholds, promotion gate evaluations, and artifact SHA-256 hashes in `reports/m3_task6_xgboost_controlled_experiment.md` are **independently reproducible** from the persisted Stage C and Stage D arrays and `Stage D` remains intact in state `COMPLETED`.

- **Blockers / High Findings:** **None (`0` BLOCKER, `0` HIGH).**
- **Medium Findings (`1`):** `controlled_core_experiment.py` evaluates the `recall_at_1pct_fpr` promotion gate using Stage D recall at the frozen Stage C threshold (`0.0624` at `1.39%` actual Stage D FPR), whereas `metrics.recall_at_fpr(y_D, probs_D, 0.01)` (maximum achievable recall at `FPR <= 1%` on Stage D's ROC curve) is `0.0232` (`29 / 1,250` at `0.50%` FPR). Both values fail the `>= 0.50` gate by a wide margin.
- **Low Findings (`2`):**
  1. `Lift >= 3.0` in prior readiness/task prompts is a documentation typo for the authoritative `gates.py` / ADR-0006 gate `lift_over_rules >= 0.30` (`>= 30%` relative improvement).
  2. `rules_baseline` on Stage D has `is_complete=False` (`2/6` rules available: `R001`, `R003`; `4/6` fail closed to `False`), yielding `rules_baseline_recall = 0.0032` (`4 / 1,250`) and amplifying relative lift to `18.5000`.
- **Report Correction Verdict:** **No mandatory correction is required** to `reports/m3_task6_xgboost_controlled_experiment.md` because all reported numbers, hashes, and the **`FAIL` (DO NOT PROMOTE)** conclusion are accurate. A clarifying note distinguishing frozen-threshold recall (`0.0624` at `1.39%` FPR) from retrospective `recall_at_fpr(<= 1%)` (`0.0232`) is optional.

---

## 2. Exact Metric Definitions

1. **Threshold Selection (`ml/src/aegis_ml/evaluation/metrics.py:252-268` — `select_deployment_threshold`):**
   - Calls `recall_at_fpr(y_C, probs_C, max_fpr=0.01)` (`metrics.py:72-104`), which computes `roc_curve(y_true, scores)` and selects the threshold maximizing `tpr` subject to `fpr <= max_fpr` (`i = np.argmax(np.where(fpr <= max_fpr, tpr, -1.0))`).
   - Selected on Stage C only (`probs_stage_c.npy`, `y_stage_c.npy`) and frozen before Stage D.
2. **Frozen-Threshold Evaluation (`metrics.py:271-317` — `evaluate_frozen_threshold`):**
   - Flags transactions using `scores_test >= threshold` and computes `recall = TP / (TP + FN)`, `fpr = FP / (FP + TN)`, `precision = TP / (TP + FP)`, and `flag_rate = mean(flags)`.
   - Used by `ControlledExperimentRunner.evaluate_stage_d_once()` (`controlled_core_experiment.py:562`) and passed to `check_gate("recall_at_1pct_fpr", metrics["recall"])` (`controlled_core_experiment.py:582`).
3. **Recall @ 1% FPR Semantics (Option A vs Option B):**
   - **Authoritative runner / gate input (Option A):** Recall at the frozen Stage C threshold (`0.2033898305084746`), which achieved `FPR = 0.008473` on Stage C and `FPR = 0.013855` on Stage D.
   - **Authoritative `metrics.recall_at_fpr` function (Option B):** Maximum achievable recall at `FPR <= 0.01` on a split's ROC curve. Computed in-memory on persisted Stage D arrays (without selecting or persisting a new threshold): `0.0232` (`29 / 1,250` at `FPR = 0.005018`, threshold `0.207503572206`).
4. **PR-AUC (`metrics.py:107-118`):** `sklearn.metrics.average_precision_score(y_true, scores)` with positive class `1`.
5. **Lift (`metrics.py:121-135` — `lift_over`):** Relative improvement `(model_recall - baseline_recall) / baseline_recall` when `baseline_recall > 0`.
6. **ECE (`ml/src/aegis_ml/models/calibration.py:91-116` — `expected_calibration_error`):** 10 equal-width probability bins over `[0.0, 1.0]` (`[lo, hi)` for `hi < 1.0`, `[0.9, 1.0]` for the last bin), weighted mean of `|mean(p_bin) - mean(y_bin)|`.

---

## 3. Independently Reproduced Metric Values

All values below were reproduced directly from `probs_stage_c.npy`, `y_stage_c.npy`, `probs_stage_d.npy`, `y_stage_d.npy`, and `threshold.json`:

| Metric | Stage C (Frozen Threshold) | Stage D (Frozen Threshold) | Stage D (Retrospective `FPR <= 1%`) | Exact Numerator / Denominator |
|---|---:|---:|---:|---|
| **Threshold** | `0.2033898305084746` | `0.2033898305084746` | `0.207503572206` | — |
| **TP / FP / TN / FN** | `51 / 311 / 36,394 / 1,259` | `78 / 497 / 35,374 / 1,172` | `29 / 180 / 35,691 / 1,221` | — |
| **Recall** | `0.038931297710` | `0.062400000000` | `0.023200000000` | C: `51/1,310`; D-frozen: `78/1,250`; D-retro: `29/1,250` |
| **FPR** | `0.008472960087` | `0.013855203368` | `0.005017981099` | C: `311/36,705`; D-frozen: `497/35,871`; D-retro: `180/35,871` |
| **Precision** | `0.140883977901` | `0.135652173913` | `0.138755980861` | C: `51/362`; D-frozen: `78/575`; D-retro: `29/209` |
| **PR-AUC** | — | `0.06793266955230848` | — | Exact match to `report.json` |
| **ROC-AUC** | — | `0.6756064230158065` | — | Exact match to `report.json` |
| **ECE (`bins=10`)** | — | `0.005464638553042198` | — | `report.json`: `0.005464638553042191` (`6.94e-18` 1-ULP diff) |

---

## 4. Stage C to Stage D FPR Drift Analysis (`0.85% -> 1.39%`)

1. **No implementation or reporting defect:** `select_deployment_threshold(y_C, probs_C, 0.01)` reproduces `0.2033898305084746` identically, and `evaluate_frozen_threshold` applies `>=` consistently on both Stage C (`311 / 36,705 = 0.008473`) and Stage D (`497 / 35,871 = 0.013855`).
2. **Isotonic step-function discretization / ties at threshold:** `IsotonicRegression` outputs only `56` unique probabilities on Stage C (`62` on Stage D). The frozen threshold `0.2033898305084746` sits on a large discrete probability plateau (`probs == thr`: `188` negatives in Stage C, `316` negatives in Stage D). The next lower ROC step in Stage C (`0.140693`) jumps to `FPR = 0.021005`.
3. **Upward shift in Stage D negative score distribution:** Among negatives (`y == 0`), mean predicted probability increased from `0.032026` (Stage C) to `0.038275` (Stage D), and the 99th percentile shifted from `0.140693` (Stage C) to `0.203390` (Stage D). Negatives at `probs == thr` rose from `0.512%` (`188 / 36,705`) to `0.881%` (`316 / 35,871`), and negatives at `probs > thr` rose from `0.335%` (`123 / 36,705`) to `0.505%` (`181 / 35,871`).
4. **Upper-tail calibration drift:** In Stage D, bin `[0.1, 0.2)` (`n = 1,346`) has `predicted = 0.1395` vs `observed = 0.0914`, and bin `[0.2, 0.3)` (`n = 550`) has `predicted = 0.2048` vs `observed = 0.1382`, while `[0.0, 0.1)` (`n = 35,200`) has `predicted = 0.0323` vs `observed = 0.0298` (keeping weighted ECE at `0.0055`).

---

## 5. Lift Calculation & Rules Baseline Verification

- **Population & Label Alignment:** `prepare_four_stage_core_data` on `data/processed/ieee_transactions.parquet` (`SHA-256: 02d50148...`) produces `y_D` identical to persisted `y_stage_d.npy` (`np.array_equal == True`, `37,121` rows, `1,250` positives).
- **Rules Baseline Recall:** `rules_baseline.score(enriched_d)` + `recall_at_fpr(y_D, base_scores, 0.01)` yields `recall = 0.0032` (`4 / 1,250` fraud hits), `fpr = 0.00167266` (`60 / 35,871` clean hits), `threshold = 1.0`.
- **Exact Lift Formula:** `(0.0624 - 0.0032) / 0.0032 = 0.0592 / 0.0032 = 18.499999999999996`, matching `report.json` (`18.499999999999996`) and the Task 6 report (`18.5000`).
- **Rule Availability Context:** `rules_baseline.baseline_summary(enriched_d, y_D)` reports `is_complete=False`: only `R001` (`0` hits) and `R003` (`64` hits: `4` fraud, `60` clean) are available; `R002`, `R004`, `R005`, and `R006` are unavailable on `df_D` + `mvp_prod_v2_core` and fail closed to `False`.

---

## 6. Promotion Gate Audit (`3.0` vs `0.30`)

- **Authoritative Code (`ml/src/aegis_ml/evaluation/gates.py:8-14`):** `"lift_over_rules": (False, 0.30, "objective 5.2 - beat the rules baseline by >= 30%")`.
- **Authoritative Docs (`docs/adr/0006-m3-production-feature-identity-contract.md:45,410`, `docs/adr/0005-m3-fraud-models.md:23`, `docs/model_card_fraud.md:54`):** All specify `Lift >= 0.30` (`>= 30%` relative lift).
- **Classification:** The `Lift >= 3.0` figure in `reports/m3_controlled_core_experiment_implementation_readiness_audit.md:73` and task prompts is a **documentation/prompt typo** (scale confusion between `+30% = 0.30` and `3.0x`), not a code inconsistency. Both `>= 3.0` and `>= 0.30` pass (`18.5000`).

---

## 7. Artifact & Stage D Integrity Confirmation

- `stage_d_state.json`: `state = "COMPLETED"`, `completed_at_utc = "2026-12-04T05:26:53.202116+00:00"`.
- Only one experiment directory (`task6_xgb_core_n1200_seed42`) exists under `artifacts/fraud/controlled_core_experiments/`.
- Independent `shasum -a 256` verification of all 11 files in `artifacts/fraud/controlled_core_experiments/task6_xgb_core_n1200_seed42/` matches `reports/m3_task6_xgboost_controlled_experiment.md` Section 8 verbatim:
  - `base_model.joblib`: `00664708188449ccb978d600c806fa13046c8cf6da13dce98a4dae94f468fe2e`
  - `calibrator.joblib`: `f6c1ca062a221b9c02255096317d1294c1b2413ffcfd8f12034baeec21c5b2ab`
  - `manifest.json`: `6b5e87c928da364556bd9fb5155bfc290277e2fcc32b7a603c1438e6d27851db`
  - `probs_stage_c.npy`: `d611392da62c60b813fbd27f7be727874fa26f3e567fb74d5350c2cc0b3d20d8`
  - `probs_stage_d.npy`: `90a5d396c9e17ce6dda2a04024cce995aee91dbf349a1fe280e06ce2a04b6739`
  - `provenance.json`: `0dae4b30d59f7d81e62dee6e9c84a4107bfd4a1587ca06b148964d1991bdb580`
  - `report.json`: `71b2f87cb32791ae938e04371ca0eda06b2af13ba614add0843bbeda9e9fc3b1`
  - `stage_d_state.json`: `8479c79360a06d44ddd4c68c72128e90b85528c82ba1899210855451ca525516`
  - `threshold.json`: `be53e20b64ccec79aef2396ed48aac288af2366017cab36c92f6d6e3fab40ce4`
  - `y_stage_c.npy`: `7eaa1b30aa318a7e7ba2853f18a5744a01dbd8dae7a677effc48432ffe891797`
  - `y_stage_d.npy`: `88869aa8bc5feebafc99ff7aad361fb9145c3091737779eadf63f52888c9c298`

---

## 8. Findings Summary

| ID | Severity | Finding | Impact on Task 6 Verdict |
|---|---|---|---|
| **F-01** | **MEDIUM** | `controlled_core_experiment.py` passes frozen-threshold Stage D recall (`0.0624` at `1.39%` FPR) to `check_gate("recall_at_1pct_fpr", ...)`, whereas retrospective Stage D `recall_at_fpr(<= 1%)` is `0.0232` (`29/1,250` at `0.50%` FPR). | None (`FAIL` under both definitions; gate requires `>= 0.50`). |
| **F-02** | **LOW** | `Lift >= 3.0` in prior readiness/task prompts is a documentation typo for `gates.py` / ADR-0006 `lift_over_rules >= 0.30`. | None (`18.5000` passes both). |
| **F-03** | **LOW** | `rules_baseline` on Stage D has `is_complete=False` (`2/6` rules available: `R001`, `R003`), yielding `rules_baseline_recall = 0.0032` and inflating relative lift (`18.5000`). | None (overall promotion remains `FAIL`). |
