# AegisFlow M3 — Task 6: XGBoost Controlled Core-Only Experiment Report

**Date:** December 4, 2026  
**Experiment ID:** `task6_xgb_core_n1200_seed42`  
**Repository:** `/Users/hariprasathc/Projects/aegisflow` (`feature/m3-fraud-models` @ `6e235602d1dd84723cc378d2df8553255bfd52da`)  
**Frozen M2:** `/Users/hariprasathc/Projects/aegisflow-release-m2` (`release/m2` @ `db30d9fc8c457016bb64b39d13797453d8bb74a6`, untouched)  
**Stage D State:** **`COMPLETED`**  
**Promotion Recommendation:** **`FAIL` (DO NOT PROMOTE)**

---

## 1. Experiment Identity & Approved Configuration

- **Model Family:** `xgboost` (`XGBClassifier`)
- **Configuration SHA-256:** `2f7f9b8e024a6c92613e6f7fbee6925d4bc18c944176638aa2285cb93fe2fc94` *(revalidated before training)*
- **Resolved Parameters:** `n_estimators=1200`, `max_depth=8`, `learning_rate=0.03`, `subsample=0.85`, `colsample_bytree=0.85`, `min_child_weight=20`, `reg_lambda=5.0`, `reg_alpha=1.0`, `scale_pos_weight=1.0`, `eval_metric="aucpr"`, `tree_method="hist"`, `early_stopping_rounds=None`, `seed=42`, `n_jobs=4`, `max_fpr=0.01`.

---

## 2. Dataset & Manifest Verification (`PASS`)

- **Dataset:** `data/processed/ieee_transactions.parquet` (`SHA-256: 02d5014856934cec6be9f39f236dfeba2cd9a6a77e74e02c61af8b141b3a7aee`)
- **Manifest:** `mvp_prod_v2_core` (`core_train`, `23` ordered `np.float64` features, zero B2 features, `SHA-256: 5acc481ef96e48cec1b342cbc4fa1329cfcf3e968a65613acaf85e268a11b490`)

---

## 3. Exact Temporal Boundaries & Partition Counts (`VERIFIED`)

| Stage | Purpose | Exact Start (UTC) | Exact End (UTC) | Rows | Positives | Negatives | Prevalence | Gap to Next |
|---|---|---|---|---:|---:|---:|---:|---:|
| **A** | Fit (`XGBClassifier`) | `2017-12-02 00:00:00+00:00` | `2017-12-20 23:59:51+00:00` | `80,334` | `2,139` | `78,195` | `0.026626` | `31.0003d` |
| **B** | Calibration (`IsotonicRegression`) | `2018-01-21 00:00:18+00:00` | `2018-01-27 23:59:29+00:00` | `19,699` | `796` | `18,903` | `0.040408` | `31.0004d` |
| **C** | Threshold Selection (`<= 1% FPR`) | `2018-02-28 00:00:03+00:00` | `2018-03-09 23:59:48+00:00` | `38,015` | `1,310` | `36,705` | `0.034460` | `35.0009d` |
| **D** | One-Time Final Holdout | `2018-04-14 00:01:09+00:00` | `2018-04-27 23:59:46+00:00` | `37,121` | `1,250` | `35,871` | `0.033674` | — |

---

## 4. Training & Calibration Details

- **Stage A Fit:** `train_s = 4.773s` (`80,334` rows, `early_stopping_rounds=None`, `n_estimators=1200`).
- **Stage B Calibration:** `cal_s = 0.303s` (`Calibrator` / `IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)` on `19,699` rows).

---

## 5. Stage C Threshold & Achieved FPR

- **Frozen Threshold:** `0.2033898305084746`
- **Stage C Achieved Operating Point:** `FPR = 0.008473` (`311 / 36,705`), `Recall = 0.038931` (`51 / 1,310`), `Precision = 0.140884`, `Flag Rate = 0.009523`.

---

## 6. Stage D Confusion Matrix & Promotion Metrics (`n=37,121`, `pos=1,250`, `neg=35,871`)

- **Confusion Matrix at Frozen Threshold (`0.203390`):**
  - `TP = 78`, `FP = 497`, `TN = 35,374`, `FN = 1,172` (`TP+FN = 1,250`, `FP+TN = 35,871`, `Total = 37,121`)
- **Stage D Metrics:**
  - `Recall` (at frozen Stage C threshold): **`0.062400`**
  - `FPR` (at frozen Stage C threshold): **`0.013855`** (`1.39%`)
  - `Precision`: **`0.135652`**
  - `PR-AUC`: **`0.067933`**
  - `ROC-AUC`: **`0.675606`**
  - `Lift over rules` (`rules_baseline_recall = 0.0032`): **`18.5000`**
  - `ECE`: **`0.005465`**

---

## 7. Promotion Gate Results

| Metric | Gate Requirement | Observed Stage D Value | Result |
|---|---:|---:|---|
| `Recall @ 1% FPR` | `>= 0.50` | `0.0624` | **`FAIL`** |
| `PR-AUC` | `>= 0.60` | `0.0679` | **`FAIL`** |
| `Lift over rules` | `>= 3.0` *(code gate `>= 0.30`)* | `18.5000` | **`PASS`** |
| `ECE` | `<= 0.05` | `0.0055` | **`PASS`** |

---

## 8. Artifact Locations & SHA-256 Hashes

Directory: `artifacts/fraud/controlled_core_experiments/task6_xgb_core_n1200_seed42/`

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `base_model.joblib` | `3,365,540` | `00664708188449ccb978d600c806fa13046c8cf6da13dce98a4dae94f468fe2e` |
| `calibrator.joblib` | `1,379` | `f6c1ca062a221b9c02255096317d1294c1b2413ffcfd8f12034baeec21c5b2ab` |
| `manifest.json` | `1,965` | `6b5e87c928da364556bd9fb5155bfc290277e2fcc32b7a603c1438e6d27851db` |
| `probs_stage_c.npy` | `304,248` | `d611392da62c60b813fbd27f7be727874fa26f3e567fb74d5350c2cc0b3d20d8` |
| `probs_stage_d.npy` | `297,096` | `90a5d396c9e17ce6dda2a04024cce995aee91dbf349a1fe280e06ce2a04b6739` |
| `provenance.json` | `2,892` | `0dae4b30d59f7d81e62dee6e9c84a4107bfd4a1587ca06b148964d1991bdb580` |
| `report.json` | `1,101` | `71b2f87cb32791ae938e04371ca0eda06b2af13ba614add0843bbeda9e9fc3b1` |
| `stage_d_state.json` | `221` | `8479c79360a06d44ddd4c68c72128e90b85528c82ba1899210855451ca525516` |
| `threshold.json` | `145` | `be53e20b64ccec79aef2396ed48aac288af2366017cab36c92f6d6e3fab40ce4` |
| `y_stage_c.npy` | `304,248` | `7eaa1b30aa318a7e7ba2853f18a5744a01dbd8dae7a677effc48432ffe891797` |
| `y_stage_d.npy` | `297,096` | `88869aa8bc5feebafc99ff7aad361fb9145c3091737779eadf63f52888c9c298` |

---

## 9. Errors, Warnings & Limitations

- Zero execution errors (`STAGE_D_STATE = COMPLETED`, `task-6191` exit code `0`).
- **Limitation 1 (Overfitting & Tree Count):** Fitting `1200` trees on `19` days of `Dec 2–20` Stage A data (`34.35%` 7d left-censored, `2.66%` prev) without early stopping produced lower Stage D `PR-AUC` (`0.0679`) than earlier `12`-week early-stopped exploratory runs (`0.1246`), and out-of-sample FPR drifted from `0.85%` (Stage C) to `1.39%` (Stage D).
- **Limitation 2 (IEEE-CIS Channel W Gap):** `100%` missing `device_id` in Channel W continues to cap IEEE-CIS performance on `mvp_prod_v2_core`.

---

## 10. Promotion Recommendation

**`FAIL` — DO NOT PROMOTE.** The model fails `Recall @ 1% FPR >= 0.50` (`0.0624`) and `PR-AUC >= 0.60` (`0.0679`). No MLflow alias or production scoring changes were made.
