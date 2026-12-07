# AegisFlow — Core (`mvp_prod_v2_core`) vs. Extended (`mvp_prod_v2_extended`) Fraud Benchmark

**Date:** December 4, 2026  
**Branch / HEAD:** `feature/m3-fraud-models` @ `6e235602d1dd84723cc378d2df8553255bfd52da`  
**Scope:** Controlled offline benchmark (`E1`–`E4` + single-feature B2 ablations). Zero production scoring, ADR, manifest, gate, MLflow alias, or frozen M2 changes.

---

## 1. Executive Summary

- **XGBoost (`E1 -> E2`):** Adding the 3 B2 30-day features (`mvp_prod_v2_extended`, 26 features) improves global `PR-AUC` from `0.1246` to `0.1324` (`+6.28%`), `ROC-AUC` from `0.7644` to `0.7695` (`+0.66%`), `Recall @ 1% FPR` from `0.0679` to `0.0696` (`+2.46%`; TP `122 -> 125`, FP `323 -> 252`), `Lift` from `4.3043` to `4.4348`, and `ECE` from `0.0054` to `0.0022`.
- **LightGBM (`E3 -> E4`):** Global `PR-AUC` improves from `0.1205` to `0.1242` (`+3.04%`) and `ECE` improves from `0.0038` to `0.0006`, **but** `Recall @ 1% FPR` drops from `0.0557` to `0.0379` (`-32.00%`; `Lift` `3.3478 -> 1.9565`) because isotonic calibration produces a coarse probability plateau (`thr=0.285714`) whose actual FPR is `0.0032` (`155` FP vs. `330` FP in `E3`).
- **Channel W (`n=41,567`, `pos=957`):** B2 boosts Channel W `PR-AUC` by `+26.3%` in XGBoost (`0.0713 -> 0.0900`) and `+21.3%` in LightGBM (`0.0649 -> 0.0787`), and lifts Channel W TP at the global 1% FPR threshold from `3 -> 17` (XGBoost) and `0 -> 6` (LightGBM). However, Channel W recall at the global threshold remains `< 2%` (`0.0178` / `0.0063`).
- **Promotion Gates:** None of `E1`–`E4` passes the required `Recall @ 1% FPR >= 0.50` or `PR-AUC >= 0.60` promotion gates.

---

## 2. Dataset and Provenance

- **Dataset:** `data/processed/ieee_transactions.parquet` (`17,224,219` bytes)
- **Source:** Processed IEEE-CIS benchmark dataset loaded via `aegis_ml.training.matrix.load_transactions()`.
- **Pre-benchmark B2 Feature Verification (on `X_fit` `n=153,068` & `X_test` `n=49,820`):**

| Feature | Dtype | Split | Missing Rate | Zero Rate | Mean | Median | P95 | Max | Fraud Mean | Non-Fraud Mean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prior_txn_count_30d` | `int64` | `fit` | `0.0000` | `0.3003` | `26.64` | `2.00` | `128.00` | `1024.00` | `42.56` | `26.20` |
| `prior_txn_count_30d` | `int64` | `test` | `0.0000` | `0.3798` | `9.10` | `1.00` | `45.00` | `295.00` | `12.37` | `8.98` |
| `prior_amount_sum_minor_30d` | `int64` | `fit` | `0.0000` | `0.3003` | `224,839` | `24,000` | `1,149,307` | `7,455,571` | `298,880` | `222,808` |
| `prior_amount_sum_minor_30d` | `int64` | `test` | `0.0000` | `0.3798` | `94,792` | `10,950` | `500,927` | `2,679,315` | `108,649` | `94,274` |
| `prior_amount_mean_30d` | `float64` | `fit` | `0.3003` | `0.0000` | `124.00` | `93.75` | `313.24` | `4220.39` | `106.39` | `124.56` |
| `prior_amount_mean_30d` | `float64` | `test` | `0.3798` | `0.0000` | `141.24` | `102.60` | `390.00` | `5279.95` | `138.69` | `141.36` |

*(Note: `prior_amount_mean_30d` missing rate equals `prior_txn_count_30d == 0` rate exactly; no silent zero substitution occurs.)*

---

## 3. Dataset Hash and Split Details

- **Dataset SHA-256:** `02d5014856934cec6be9f39f236dfeba2cd9a6a77e74e02c61af8b141b3a7aee`
- **Temporal Split (`params.yaml`):** `train_weeks=12`, `test_weeks=2`, `embargo_hours=24`, `label_horizon_days=30`, `val_fraction=0.10`, `calibration_fraction=0.15`, `entity_column="benchmark_entity_id"`, `seed=42`
  - **Train Window (`fit` + `val` + `cal`):** `2017-12-02 00:00:00+00:00` to `2018-01-23 23:59:54+00:00`
  - **Test Window:** `2018-02-24 00:00:20+00:00` to `2018-03-09 23:59:48+00:00`
  - **`fit`:** `n=153,068`, `pos=4,087` (`2.6701%` fraud)
  - **`val`:** `n=20,409`, `pos=796` (`3.9002%` fraud)
  - **`cal`:** `n=30,614`, `pos=1,262` (`4.1223%` fraud)
  - **`test`:** `n=49,820`, `pos=1,796` (`3.6050%` fraud)

---

## 4. Exact Feature Manifest Hashes

| Manifest | Feature Count | Training Manifest | `manifest_sha256` |
|---|---:|---|---|
| `mvp_prod_v2_core` | `23` | `core_train` | `5acc481ef96e48cec1b342cbc4fa1329cfcf3e968a65613acaf85e268a11b490` |
| `mvp_prod_v2_extended` | `26` | `extended_train` | `f1aa0d158537556e47da1c596f1d8451172e78f7dc748a541e3c353d2fa8a216` |
- **Frequency Encoding SHA-256 (`channel` fitted on `X_fit` only):** `162959b9ef249c8f3ce71c17d371aaab618a1f469fb58cbb041ce17db6c19de6` (identical across all 4 experiments).

---

## 5. Model Configurations (`params.yaml`, Identical Between Core & Extended)

- **XGBoost (`E1`, `E2`):** `n_estimators=1200`, `max_depth=8`, `learning_rate=0.03`, `subsample=0.85`, `colsample_bytree=0.85`, `min_child_weight=20`, `reg_lambda=5.0`, `reg_alpha=1.0`, `scale_pos_weight=1.0`, `early_stopping_rounds=80`, `eval_metric="aucpr"`, `tree_method="hist"`, `seed=42`, `n_jobs=4` + isotonic calibration on `X_cal`.
- **LightGBM (`E3`, `E4`):** `n_estimators=1200`, `learning_rate=0.03`, `num_leaves=63`, `min_child_samples=50`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=5.0`, `reg_alpha=1.0`, `scale_pos_weight=1.0`, `early_stopping_rounds=80`, `seed=42`, `n_jobs=4` + isotonic calibration on `X_cal`.

---

## 6. Four-Experiment Global Results (`test`, `n=49,820`, `pos=1,796`, `prevalence=0.036050`)

*(Rules baseline global `Recall @ 1% FPR = 0.012806`, `FPR = 0.003977`.)*

| Exp | Model | Manifest | Best Iter | Train (s) | Infer (s) | Recall@1%FPR | Thr@1%FPR | PR-AUC | ROC-AUC | Lift | ECE | TP | FP | TN | FN |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E1** | XGBoost | `mvp_prod_v2_core` (23) | `123` | `2.075` | `0.0728` | `0.0679` | `0.2518` | `0.1246` | `0.7644` | `4.3043` | `0.0054` | `122` | `323` | `47,701` | `1,674` |
| **E2** | XGBoost | `mvp_prod_v2_extended` (26) | `98` | `2.006` | `0.0639` | `0.0696` | `0.2609` | `0.1324` | `0.7695` | `4.4348` | `0.0022` | `125` | `252` | `47,772` | `1,671` |
| **E3** | LightGBM | `mvp_prod_v2_core` (23) | `58` | `1.871` | `0.0503` | `0.0557` | `0.2900` | `0.1205` | `0.7679` | `3.3478` | `0.0038` | `100` | `330` | `47,694` | `1,696` |
| **E4** | LightGBM | `mvp_prod_v2_extended` (26) | `70` | `1.871` | `0.0572` | `0.0379` | `0.2857` | `0.1242` | `0.7663` | `1.9565` | `0.0006` | `68` | `155` | `47,869` | `1,728` |

**Promotion Gate Status (all 4 fail):** `Recall@1%FPR >= 0.50` (`FAIL`), `PR-AUC >= 0.60` (`FAIL`), `Lift >= 3.0` (`E1–E3 PASS`, `E4 FAIL`), `ECE <= 0.05` (`PASS`).

---

## 7. Core vs. Extended Improvement Table

| Algorithm | Comparison | Δ Recall@1%FPR (Abs / Rel) | Δ PR-AUC (Abs / Rel) | Δ ROC-AUC (Abs / Rel) | Δ Lift (Abs / Rel) | Δ ECE (Abs / Rel) |
|---|---|---:|---:|---:|---:|---:|
| **XGBoost** | `E2 - E1` | `+0.0017` (`+2.46%`) | `+0.0078` (`+6.28%`) | `+0.0051` (`+0.66%`) | `+0.1304` (`+3.03%`) | `-0.0032` (`-59.06%`) |
| **LightGBM** | `E4 - E3` | `-0.0178` (`-32.00%`) | `+0.0037` (`+3.04%`) | `-0.0016` (`-0.21%`) | `-1.3913` (`-41.56%`) | `-0.0031` (`-83.53%`) |

---

## 8. Channel W Evaluation (`n=41,567`, `pos=957`, `prevalence=0.023023`)

*(Rules baseline Channel W `Recall @ 1% FPR = 0.012539`.)*

| Exp | Model / Manifest | Recall @ Global Thr | FPR @ Global Thr | Recall @ Own 1% FPR | PR-AUC | ROC-AUC | Lift @ Own 1% FPR | ECE | TP | FP | TN | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E1** | XGBoost Core (23) | `0.0031` | `0.0002` | `0.0648` | `0.0713` | `0.7121` | `4.1667` | `0.0062` | `3` | `9` | `40,601` | `954` |
| **E2** | XGBoost Extended (26) | `0.0178` | `0.0001` | `0.0575` | `0.0900` | `0.7195` | `3.5833` | `0.0055` | `17` | `5` | `40,605` | `940` |
| **E3** | LightGBM Core (23) | `0.0000` | `0.0003` | `0.0522` | `0.0649` | `0.7211` | `3.1667` | `0.0051` | `0` | `14` | `40,596` | `957` |
| **E4** | LightGBM Extended (26) | `0.0063` | `0.0002` | `0.0564` | `0.0787` | `0.7168` | `3.5000` | `0.0043` | `6` | `7` | `40,603` | `951` |

- **Channel W Assessment:** B2 improves Channel W ranking quality substantially (`PR-AUC +26.3%` in XGBoost, `+21.3%` in LightGBM) and increases global-threshold Channel W true positives (`3 -> 17` XGB, `0 -> 6` LGBM) while cutting Channel W false positives in half. However, Channel W recall remains `< 2%` at the global 1% FPR cutoff and `< 6%` even at Channel W's own 1% FPR cutoff, confirming that B2 helps but does not solve Channel W's underlying missing-identity gap.

---

## 9. Feature Importance and Controlled B2 Ablations

### B2 Gain Importance & Rankings (`E2` & `E4`)
- **XGBoost (`E2`):** `prior_txn_count_30d` ranks **#8 / 26** (`gain=9.75`, `3.10%` norm, `204` splits); `prior_amount_sum_minor_30d` ranks **#13 / 26** (`gain=8.79`, `2.80%` norm, `425` splits); `prior_amount_mean_30d` ranks **#17 / 26** (`gain=7.76`, `2.47%` norm, `771` splits). Combined B2 share = `8.37%` of total gain.
- **LightGBM (`E4`):** `prior_amount_mean_30d` ranks **#7 / 26** (`gain=5,258.76`, `4.53%` norm, `330` splits); `prior_amount_sum_minor_30d` ranks **#10 / 26** (`gain=3,406.23`, `2.93%` norm, `153` splits); `prior_txn_count_30d` ranks **#19 / 26** (`gain=1,143.18`, `0.98%` norm, `70` splits). Combined B2 share = `8.44%` of total gain.

### Controlled Single-Feature B2 Ablations (`core + 1 B2 feature`, identical splits/params)

| Variant | Recall@1%FPR | PR-AUC | ROC-AUC | Lift | ECE | Ch W Recall@Global | Ch W PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `xgboost_plus_prior_txn_count_30d` | `0.0802` | `0.1260` | `0.7672` | `5.2609` | `0.0038` | `0.0031` | `0.0709` |
| `xgboost_plus_prior_amount_sum_minor_30d` | `0.0690` | `0.1334` | `0.7663` | `4.3913` | `0.0027` | `0.0178` | `0.0829` |
| `xgboost_plus_prior_amount_mean_30d` | `0.0857` | `0.1260` | `0.7635` | `5.6957` | `0.0055` | `0.0178` | `0.0706` |
| `lightgbm_plus_prior_txn_count_30d` | `0.0696` | `0.1239` | `0.7682` | `4.4348` | `0.0028` | `0.0031` | `0.0753` |
| `lightgbm_plus_prior_amount_sum_minor_30d` | `0.0674` | `0.1279` | `0.7675` | `4.2609` | `0.0019` | `0.0104` | `0.0791` |
| `lightgbm_plus_prior_amount_mean_30d` | `0.0663` | `0.1211` | `0.7664` | `4.1739` | `0.0032` | `0.0115` | `0.0643` |

- **Ablation Insight:** Every individual B2 feature improves `Recall @ 1% FPR` over the 23-feature core baseline for both XGBoost (`0.0679 -> 0.0690–0.0857`) and LightGBM (`0.0557 -> 0.0663–0.0696`). `prior_amount_sum_minor_30d` delivers the strongest `PR-AUC` boost (`0.1334` XGB, `0.1279` LGBM), while combining all 3 collinear B2 features in LightGBM (`E4`) caused isotonic calibration plateauing (`actual_fpr=0.0032` vs `0.0069` in `E3`).

---

## 10. Data Leakage and Validity Checks

- `check_no_time_leak(train["ts"], test["ts"])`: `[]` (`0` violations; 31-day gap between `train_ts_max = 2018-01-23 23:59:54+00:00` and `test_ts_min = 2018-02-24 00:00:20+00:00` after `label_horizon_days=30` + `embargo_hours=24`).
- `pd.testing.assert_frame_equal(d_core[k], d_ext[k][core_cols])`: passed across `X_fit`, `X_val`, `X_cal`, `X_test`.
- `frequency_encoding_sha256` identical across `E1`–`E4` (`162959b9ef249c8f3ce71c17d371aaab618a1f469fb58cbb041ce17db6c19de6`).

---

## 11. Comparison with Previously Reported Experiments

- `E1` (`PR-AUC=0.1246`, `Recall@1%=0.0679`) and `E3` (`PR-AUC=0.1205`, `Recall@1%=0.0557`) match `artifacts/fraud/core_train/metrics.json` exactly.
- Compared to `reports/m3_channel_w_feature_gap_investigation.md` Exp B (`PR-AUC=0.1574` LGBM / `0.1469` XGB), which included unavailable gateway fields (`card_network`, `card_type`, `region`, `email_domain`, `device_type`, `has_device_id`), `E2` (`0.1324`) and `E4` (`0.1242`) isolate the pure production-ready B2 contribution without unverified gateway fields.

---

## 12. Limitations

1. IEEE-CIS Channel W has `100%` missing `device_id`, limiting device-sharing features on `83.4%` of test rows.
2. Isotonic calibration on `X_cal` (`E4`) creates a coarse step function near `1% FPR`, making `Recall @ 1% FPR` sensitive to discrete threshold jumps (`actual_fpr=0.0032` vs `0.0100`).
3. Models were evaluated on IEEE-CIS; production-native telemetry may exhibit different B2 and device-coverage distributions.

---

## 13. Recommendations for the Next Experiment

1. **Calibration & Operating-Point Evaluation:** Evaluate Platt/spline calibration or `X_cal` smoothing for LightGBM so `1% FPR` operating points do not under-flag at `0.32% FPR` (`E4`).
2. **Channel-Aware Thresholding Investigation:** Test separate per-channel `1% FPR` operating points vs. global thresholding to measure whether Channel W budget starvation (`C` `11.74%` vs. `W` `2.30%`) can be mitigated without hurting global FPR.
3. **Production-Telemetry Readiness:** Prioritize native AegisFlow telemetry validation where `device_id` is populated across channels, or gateway enrichment for `card_network`/`card_type`/`region` if promotion gates (`Recall >= 0.50`, `PR-AUC >= 0.60`) must be met on IEEE-CIS-like traffic.

---

## 14. Reproducible Commands

```bash
# Dataset, manifest, and B2 distribution verification
PYTHONPATH=ml/src .venv-m2/bin/python -c '...'  # (task-5923, exit 0)

# E1-E4 benchmark + single-feature B2 ablations (saved to artifacts/fraud/core_vs_extended_benchmark.json)
PYTHONPATH=ml/src .venv-m2/bin/python /Users/hariprasathc/.gemini/antigravity/brain/9a59dcd4-39ac-4bb6-81e1-7f5b1d706e2d/scratch/run_core_vs_extended_benchmark.py
```
