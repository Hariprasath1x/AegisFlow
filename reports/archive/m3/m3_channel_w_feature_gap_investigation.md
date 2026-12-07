# AegisFlow — Channel W Fraud Detection & Production Feature Gap Investigation

**Date:** December 3, 2026  
**Branch:** `feature/m3-fraud-models` @ `6e235602d1dd84723cc378d2df8553255bfd52da`  
**Contract Preserved:** `mvp_prod_v2_core` (23 ordered features; zero production/ADR/M2/M4 changes)

---

## 1. Five-Model Baseline Results (`mvp_prod_v2_core`, `X_test` `n=49,820`, `pos=1,796`)

| Model | Config / Seed | PR-AUC | ROC-AUC | Recall@1%FPR | Prec@1%FPR | Actual FPR | F1 | ECE | Train (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier | `strategy='prior', seed=42` | 0.0360 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0052 | 0.003 | 0.001 |
| LogisticRegression | `balanced, C=0.1, median+scale, seed=42` | 0.0723 | 0.6937 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0049 | 0.643 | 0.014 |
| RandomForest | `n=200, max_depth=12, min_leaf=20, bal_sub, seed=42` | 0.1038 | 0.7552 | 0.0139 | 0.2336 | 0.0017 | 0.0263 | 0.0060 | 15.449 | 0.217 |
| XGBoost (orig) | `params.yaml` orig (`spw=36.45, d=6, lr=0.05`) | 0.1175 | 0.7444 | 0.0763 | 0.2326 | 0.0094 | 0.1149 | 0.0032 | 1.710 | 0.041 |
| LightGBM (orig) | `params.yaml` orig (`spw=36.45, l=63, lr=0.05`) | 0.1120 | 0.7331 | 0.0512 | 0.3833 | 0.0031 | 0.0904 | 0.0068 | 0.982 | 0.006 |

*(Verified against [m3_fraud_model_investigation.md](file:///Users/hariprasathc/Projects/aegisflow/reports/m3_fraud_model_investigation.md) and `artifacts/fraud/core_train/metrics.json`.)*

---

## 2. Complete Channel-Level Error Analysis (Global 1% FPR Operating Point)

### Original XGBoost (`global threshold = 0.243697`, `Recall@1%FPR = 0.0763`, `PR-AUC = 0.1175`)
| Channel | Txns | Fraud | Prev | Pred Fraud | TP | FP | FN | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C` | 5,153 | 605 | 0.1174 | 523 | 100 | 423 | 505 | 0.1912 | 0.1653 | 0.1563 | 0.5730 |
| `H` | 1,023 | 99 | 0.0968 | 31 | 22 | 9 | 77 | 0.7097 | 0.2222 | 0.4863 | 0.8308 |
| `R` | 1,458 | 78 | 0.0535 | 15 | 2 | 13 | 76 | 0.1333 | 0.0256 | 0.1182 | 0.7026 |
| `S` | 619 | 57 | 0.0921 | 7 | 7 | 0 | 50 | 1.0000 | 0.1228 | 0.2830 | 0.6373 |
| `W` | 41,567 | 957 | 0.0230 | 13 | 6 | 7 | 951 | 0.4615 | 0.0063 | 0.0703 | 0.7014 |

### Tuned XGBoost (`global threshold = 0.251783`, `Recall@1%FPR = 0.0679`, `PR-AUC = 0.1246`)
| Channel | Txns | Fraud | Prev | Pred Fraud | TP | FP | FN | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C` | 5,153 | 605 | 0.1174 | 360 | 84 | 276 | 521 | 0.2333 | 0.1388 | 0.1576 | 0.5807 |
| `H` | 1,023 | 99 | 0.0968 | 45 | 27 | 18 | 72 | 0.6000 | 0.2727 | 0.4569 | 0.8289 |
| `R` | 1,458 | 78 | 0.0535 | 19 | 1 | 18 | 77 | 0.0526 | 0.0128 | 0.1035 | 0.7125 |
| `S` | 619 | 57 | 0.0921 | 9 | 7 | 2 | 50 | 0.7778 | 0.1228 | 0.2635 | 0.6959 |
| `W` | 41,567 | 957 | 0.0230 | 12 | 3 | 9 | 954 | 0.2500 | 0.0031 | 0.0713 | 0.7121 |

### Original LightGBM (`global threshold = 0.250000`, `Recall@1%FPR = 0.0512`, `PR-AUC = 0.1120`)
| Channel | Txns | Fraud | Prev | Pred Fraud | TP | FP | FN | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C` | 5,153 | 605 | 0.1174 | 0 | 0 | 0 | 605 | 0.0000 | 0.0000 | 0.1371 | 0.5765 |
| `H` | 1,023 | 99 | 0.0968 | 98 | 53 | 45 | 46 | 0.5408 | 0.5354 | 0.3936 | 0.8557 |
| `R` | 1,458 | 78 | 0.0535 | 33 | 3 | 30 | 75 | 0.0909 | 0.0385 | 0.0703 | 0.6032 |
| `S` | 619 | 57 | 0.0921 | 12 | 8 | 4 | 49 | 0.6667 | 0.1404 | 0.2692 | 0.7248 |
| `W` | 41,567 | 957 | 0.0230 | 97 | 28 | 69 | 929 | 0.2887 | 0.0293 | 0.0463 | 0.6577 |

### Tuned LightGBM (`global threshold = 0.290000`, `Recall@1%FPR = 0.0557`, `PR-AUC = 0.1205`)
| Channel | Txns | Fraud | Prev | Pred Fraud | TP | FP | FN | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C` | 5,153 | 605 | 0.1174 | 361 | 70 | 291 | 535 | 0.1939 | 0.1157 | 0.1586 | 0.5884 |
| `H` | 1,023 | 99 | 0.0968 | 36 | 22 | 14 | 77 | 0.6111 | 0.2222 | 0.4366 | 0.8201 |
| `R` | 1,458 | 78 | 0.0535 | 10 | 1 | 9 | 77 | 0.1000 | 0.0128 | 0.1063 | 0.7139 |
| `S` | 619 | 57 | 0.0921 | 9 | 7 | 2 | 50 | 0.7778 | 0.1228 | 0.2582 | 0.6828 |
| `W` | 41,567 | 957 | 0.0230 | 14 | 0 | 14 | 957 | 0.0000 | 0.0000 | 0.0649 | 0.7211 |

---

## 3. Channel W Root-Cause Investigation
1. **Confirmed Cause #1 — 100% Missing Device Identity in IEEE-CIS Channel W:** Across all `439,670` Channel `W` rows in `ieee_transactions.parquet`, `device_id` and `device_type` are **`100.0%` unknown** (`nunique = 1`). Consequently, the M2/M3 device-sharing features (`distinct_devices_24h` and `device_accounts_7d`) carry **zero** information (`AUC = 0.5000`) in Channel `W`.
2. **Confirmed Cause #2 — Global 1% FPR Budget Competition from Channels C and H:** Channel `C` (`11.74%` fraud) and `H` (`9.68%` fraud) have 4x–5x higher fraud prevalence than `W` (`2.30%`). Under a single global `1% FPR` threshold, `C` alone consumes `423 / 452` FPs (`93.6%`) in Orig XGBoost, `276 / 320` FPs (`86.3%`) in Tuned XGBoost, and `291 / 330` FPs (`88.2%`) in Tuned LightGBM — starving `W` to `12–14` total flagged predictions out of `41,567` transactions.
3. **Confirmed Cause #3 — Insufficient Signal in 23 Features Even Without Budget Competition:** Training and calibrating Tuned XGBoost **exclusively on Channel `W`** with the same 23 `mvp_prod_v2_core` features yields `Recall@1%FPR = 0.0648` (a 10x–20x jump over global `0.0031–0.0063`), **but Channel W `PR-AUC` remains `0.0648`** (`ROC-AUC = 0.7134`). Thus, removing multi-channel threshold competition alone does not solve Channel W detection.

---

## 4. Existing vs. Excluded IEEE-CIS Feature Comparison (`434` Raw Columns)

| Column Group | Source Columns | Classification | Signal / Missingness in `W` | PIT Safety & Prod Availability |
|---|---|---|---|---|
| Card & Region | `card_network` (`card4`), `card_type` (`card6`), `region` (`addr1`) | **1. Potentially available from prod ingestion** | `card_type` `0.3%` missing, `AUC_in_W=0.5881`; `region` `0.1%` missing, `AUC_in_W=0.5208` | PIT-safe if supplied at auth time |
| Email & Device | `email_domain` (`P_emaildomain`), `device_type`, `device_id` | **1. Potentially available** (partially missing in IEEE-CIS `W`) | `email_domain` `18.3%` missing (`AUC_in_W=0.5007`); `device_type`/`device_id` `100%` missing in `W` | PIT-safe if gateway supplies them |
| 30-Day Behavioral (`B2`) | `prior_txn_count_30d`, `prior_amount_sum_minor_30d`, `prior_amount_mean_30d` | **2. Derivable from existing prod Redis/PG state** | `31d` TTL already provisioned in `redis_generations.py` | PIT-safe (`include_current=False`), deferred in ADR-0006 §16 |
| Card Issuer / Geo | `card2`, `card3`, `card5`, `addr2`, `dist1`, `dist2`, `R_emaildomain` | **3. Requires new external/gateway data** | Not in `TransactionIn` | PIT-safe only if captured at auth |
| Vesta Engineered | `V1–V339`, `C1–C14`, `D1–D15`, `M1–M9`, `id_01–id_38`, `DeviceInfo` | **4/5. Unsuitable / PIT-unsafe / PII** | Proprietary Vesta features / PII (`DeviceInfo`) | Rejected by ADR-0006 §14 |

---

## 5. Controlled Offline Experiment Results (Identical `fit`/`val`/`cal`/`test` Splits)

- **Exp A (Baseline 23 `mvp_prod_v2_core`):** Tuned XGBoost `PR-AUC = 0.1246`, `Recall@1%FPR = 0.0679` (`W`: `PR-AUC = 0.0713`, `Recall = 0.0031`); Tuned LightGBM `PR-AUC = 0.1205`, `Recall@1%FPR = 0.0557` (`W`: `PR-AUC = 0.0649`, `Recall = 0.0000`).
- **Exp B (23 core + `cat__card_network`, `cat__card_type`, `cat__region`, `cat__email_domain`, `cat__device_type`, `has_device_id`, + `B2` 30d features):**
  - **Exp B LightGBM:** Global `PR-AUC` **`0.1574`** (+30.6% vs tuned LGB), `Recall@1%FPR` **`0.1069`** (+91.9%), `ROC-AUC = 0.7748`, `ECE = 0.0027`. Channel `C` PR-AUC `0.1586 -> 0.2393` (`Recall 0.1157 -> 0.2231`); Channel `R` PR-AUC `0.1063 -> 0.1579`; Channel `S` PR-AUC `0.2582 -> 0.3557`. **Channel `W` remained `PR-AUC = 0.0634`, `Recall = 0.0146`**.
  - **Exp B XGBoost:** Global `PR-AUC` **`0.1469`**, `Recall@1%FPR` **`0.0874`**, `ECE = 0.0023`. **Channel `W` remained `PR-AUC = 0.0565`, `Recall = 0.0031`**.
  - Top LightGBM split importances in Exp B: `device_accounts_7d` (`1700`), `cat__region` (`1453`), `prior_amount_mean_30d` (`1422`), `cat__email_domain` (`1070`), `prior_txn_count_30d` (`963`).

---

## 6. Production Availability & Point-in-Time Assessment
- Adding `card_network`, `card_type`, `region`, `email_domain`, `device_type` to production scoring requires extending `TransactionIn` (`services/ingestion/src/ingestion/schemas.py`) and updating `mvp_prod_v2_core` via an approved ADR amendment.
- Adding `B2` (`30d` features) is already supported by the `31d` Redis generation TTL (`FEAT_TTL_S`), pending ADR-0006 §16 approval.

---

## 7. Evidence-Backed Recommendations
1. **Do not** expect hyperparameter tuning alone on the 23-feature `mvp_prod_v2_core` contract to clear `Recall@1%FPR >= 0.50` or `PR-AUC >= 0.60` on IEEE-CIS.
2. **Adopt channel-aware thresholding or calibration** in future M4 threshold policy if multi-channel prevalence skew (`C` `11.74%` vs `W` `2.30%`) persists in production, so high-volume channels like `W` are not starved by a single global `1% FPR` cutoff.
3. **Evaluate on production-native transaction + device telemetry** (where `device_id` is populated for all channels, unlike IEEE-CIS `W`) and/or amend ADR-0006 to include `card_network`, `card_type`, `region`, `email_domain`, and `B2` 30-day features.

---

## 8. Final Conclusion & Classification
- **Classification:** **Additional production signals are necessary** (compounded by **dataset limitations in IEEE-CIS Channel W**, where `device_id`/`device_type` are `100%` missing).
- **Remaining Limitations:** Even with `card_network`, `card_type`, `region`, `email_domain`, `device_type`, and `B2` 30d features added offline, IEEE-CIS Channel `W` `PR-AUC` stays near `0.0634` due to absent identity/device telemetry in IEEE-CIS `W` rows, and global `PR-AUC` (`0.1574`) remains below `0.60`.
