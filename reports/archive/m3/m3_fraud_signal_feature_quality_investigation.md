# AegisFlow M3 — Task 7: Fraud Signal & Feature Quality Investigation

**Date:** December 4, 2026  
**Dataset:** `data/processed/ieee_transactions.parquet` (`590,540` total rows, `15` columns; `SHA-256: 02d5014856934cec6be9f39f236dfeba2cd9a6a77e74e02c61af8b141b3a7aee`)  
**Raw Source:** `data/raw/ieee/train_transaction.csv` (`394` cols) & `train_identity.csv` (`41` cols)  
**Investigation Scope:** Strictly **Stage A** (`2017-12-02 00:00:00+00:00` – `2017-12-20 23:59:51+00:00`, `n = 80,334`, `2,139` positives, `2.6626%` prevalence). Stage D was **not** accessed for feature discovery, selection, or tuning.

---

## 1. Executive Findings

1. **Weak Univariate & Linear/Rank Signal Across All 23 Core Features:** On Stage A (`n = 80,334`, `2,139` positives), **no single feature** in `mvp_prod_v2_core` achieves a directional ROC-AUC above `0.6096` (`prior_amount_std`, which is `52.25%` `NaN`), Spearman `|rho| > 0.0683`, or directional AP above `0.0448` (vs `0.0266` baseline prevalence).
2. **Severe Feature Redundancy & Sparsity:** `10` feature pairs exhibit `|r| >= 0.85` (e.g., `amount <-> log_amount` Spearman `1.0000`, `amount_sum_minor_1m <-> amount` Spearman `0.9952`, `txn_count_1h <-> prior_velocity_ratio_1h_to_7d` Spearman `0.9934`, `txn_count_7d <-> prior_txn_count` Spearman `0.9572`). Meanwhile, `txn_count_1m` is `98.56%` constant (`== 1.0`), `distinct_devices_24h` is `85.82%` `== 1.0`, `txn_count_1h` is `85.31%` `== 1.0`, `prior_amount_std` is `52.25%` `NaN`, and `amount_to_prior_*_ratio` are `37.95%` `NaN`.
3. **Corrupted Device Signal (`94.12%` Non-Unique `device_id` Strings):** In Stage A, `device_id` is `"unknown"` on `66.41%` (`53,347`) of rows and generic OS/browser strings (`Windows` `11,364`, `iOS Device` `5,057`, `MacOS` `3,656`, `Trident/7.0` `2,190`) on another `27.71%`. Grouping on these strings inflates `device_accounts_7d` to `p50 = 6,747` (`max = 10,081`), destroying its intended shared-device fraud-ring semantics.
4. **Channel W & C Information Deficit (`81.53%` of All Stage A Fraud):** Channel W (`60.25%` of volume, `42.36%` of fraud) has `100.0%` missing `device_id` and `device_type` (top core feature AUC `0.6456`). Channel C (`10.71%` of volume, `9.741%` fraud prevalence, `39.18%` of all Stage A fraud) has `44.16%` missing `device_id`, `71.89%` missing `region`, and a maximum core-feature AUC of only **`0.5737`** (`amount_sum_minor_1m`).
5. **High-Signal Unused Fields Already Present in `ieee_transactions.parquet`:** Using 5-fold out-of-fold (OOF) smoothed target encoding on Stage A (`n = 80,334`), unused columns `region` (`0.7130` ROC-AUC), `email_domain` (`0.6419`), `device_type` (`0.5939`), and `card_type` (`0.5841`, credit `4.010%` vs debit `1.969%`)—and their interaction `channel|card_type|email_domain|device_type` (**`0.7563` ROC-AUC**)—outperform every feature currently in `mvp_prod_v2_core`. However, `TransactionIn` (`services/ingestion/src/ingestion/schemas.py`) does **not** currently ingest these fields.
6. **Derived Signal Within Existing Core Inputs:** Even without ingestion changes, normalizing amount by channel (`amount / channel_median`: `0.5945` ROC-AUC vs `0.5098` for raw `amount`) and counting same-entity exact-amount repeats (`prior_same_amount_count >= 1`: `4.129%` fraud vs `2.322%` when `0`) recover meaningful predictive association.

---

## 2. Dataset & Evaluation Boundaries

- **Stage A (Investigation Split):** `2017-12-02 00:00:00+00:00` – `2017-12-20 23:59:51+00:00` (`80,334` rows, `2,139` fraud, `78,195` non-fraud, `2.6626%` prevalence). All feature distributions, univariate AUCs, mutual information (MI), correlations, channel breakdowns, and OOF categorical checks were computed strictly on Stage A.
- **Preserved Splits:** Stage B (`19,699` rows, `4.04%` prev), Stage C (`38,015` rows, `3.45%` prev), and Stage D (`37,121` rows, `3.37%` prev, permanently consumed) were not used for feature discovery or selection.
- **Methodology Note:** Quantitative findings below report **predictive associations** (directional ROC-AUC `max(AUC, 1-AUC)`, best-direction Average Precision `AP`, Spearman `rho`, MI, and 5-fold OOF smoothed target encoding on Stage A) rather than causal claims.

---

## 3. Existing Feature Quality Analysis (`mvp_prod_v2_core`, `n = 80,334`)

Evaluated on Stage A non-`NaN` observations (`fit_df=df_a`, `entity_column="benchmark_entity_id"`):

| Rank | Feature | `NaN %` | `Zero %` | `== 1.0 %` | `nunique` | Dir ROC-AUC | Dir | Best AP | Spearman `rho` | MI |
|---:|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| 1 | `prior_amount_std` | `52.25%` | `4.28%` | `0.00%` | `32,268` | `0.6096` | `-` | `0.0448` | `-0.0683` | `0.0053` |
| 2 | `cat__channel` | `0.00%` | `0.00%` | `0.00%` | `5` | `0.5969` | `-` | `0.0375` | `-0.0614` | `0.0182` |
| 3 | `txn_count_24h` | `0.00%` | `0.00%` | `62.70%` | `64` | `0.5955` | `+` | `0.0365` | `+0.0615` | `0.0040` |
| 4 | `txn_count_7d` | `0.00%` | `0.00%` | `42.49%` | `230` | `0.5862` | `+` | `0.0344` | `+0.0501` | `0.0017` |
| 5 | `prior_txn_count` | `0.00%` | `37.95%` | `14.30%` | `372` | `0.5811` | `+` | `0.0339` | `+0.0466` | `0.0008` |
| 6 | `amount_to_prior_mean_ratio` | `37.95%` | `0.00%` | `6.48%` | `39,060` | `0.5719` | `+` | `0.0369` | `+0.0436` | `0.0019` |
| 7 | `amount_sum_minor_24h` | `0.00%` | `0.00%` | `0.00%` | `16,335` | `0.5704` | `+` | `0.0332` | `+0.0393` | `0.0106` |
| 8 | `txn_count_1h` | `0.00%` | `0.00%` | `85.31%` | `19` | `0.5659` | `+` | `0.0374` | `+0.0598` | `0.0122` |
| 9 | `prior_velocity_ratio_1h_to_7d` | `0.00%` | `85.31%` | `4.28%` | `525` | `0.5638` | `+` | `0.0321` | `+0.0578` | `0.0012` |
| 10 | `distinct_devices_24h` | `0.00%` | `0.00%` | `85.82%` | `17` | `0.5619` | `+` | `0.0333` | `+0.0570` | `0.0109` |
| 11 | `amount_sum_minor_7d` | `0.00%` | `0.00%` | `0.00%` | `27,500` | `0.5595` | `+` | `0.0314` | `+0.0332` | `0.0065` |
| 12 | `amount_to_prior_max_ratio` | `37.95%` | `0.00%` | `9.82%` | `20,897` | `0.5509` | `+` | `0.0347` | `+0.0309` | `0.0192` |
| 13 | `amount_sum_minor_1h` | `0.00%` | `0.00%` | `0.00%` | `8,476` | `0.5476` | `+` | `0.0321` | `+0.0265` | `0.0166` |
| 14 | `device_accounts_7d` | `0.00%` | `0.00%` | `1.36%` | `10,081` | `0.5429` | `-` | `0.0369` | `-0.0239` | `0.0083` |
| 15 | `amount_zscore` | `0.00%` | `54.38%` | `0.01%` | `34,500` | `0.5367` | `+` | `0.0311` | `+0.0223` | `0.0011` |
| 16 | `amount_sum_minor_1m` | `0.00%` | `0.00%` | `0.00%` | `5,578` | `0.5168` | `+` | `0.0348` | `+0.0094` | `0.0236` |
| 17 | `txn_count_1m` | `0.00%` | `0.00%` | `98.56%` | `5` | `0.5151` | `+` | `0.0290` | `+0.0409` | `0.0126` |
| 18 | `seconds_since_prev` | `0.00%` | `0.00%` | `0.00%` | `38,017` | `0.5110` | `+` | `0.0248` | `+0.0063` | `0.0027` |
| 19 | `day_of_week` | `0.00%` | `13.06%` | `17.35%` | `7` | `0.5107` | `-` | `0.0276` | `-0.0060` | `0.0026` |
| 20 | `hour_of_day` | `0.00%` | `6.32%` | `5.67%` | `24` | `0.5104` | `+` | `0.0280` | `+0.0058` | `0.0018` |
| 21 | `log_amount` | `0.00%` | `0.00%` | `0.00%` | `5,700` | `0.5098` | `+` | `0.0359` | `+0.0055` | `0.0254` |
| 22 | `amount` | `0.00%` | `0.00%` | `0.00%` | `5,700` | `0.5098` | `+` | `0.0359` | `+0.0055` | `0.0251` |
| 23 | `amount_cents` | `0.00%` | `61.65%` | `0.16%` | `100` | `0.5055` | `+` | `0.0252` | `+0.0035` | `0.0125` |

### Redundant Pairs (`|Pearson|` or `|Spearman| >= 0.85`)
- `amount <-> log_amount` (Spearman `1.0000`, Pearson `0.7367`)
- `amount_sum_minor_1m <-> amount` (Pearson `0.9886`, Spearman `0.9952`) and `amount_sum_minor_1m <-> log_amount` (Spearman `0.9952`)
- `txn_count_1h <-> prior_velocity_ratio_1h_to_7d` (Spearman `0.9934`)
- `txn_count_7d <-> prior_txn_count` (Pearson `0.9647`, Spearman `0.9572`)
- `amount_to_prior_mean_ratio <-> amount_to_prior_max_ratio` (Pearson `0.9308`, Spearman `0.8315`)
- `amount_sum_minor_1m <-> amount_sum_minor_1h` (Spearman `0.9197`)
- `amount_sum_minor_1h <-> amount` / `log_amount` (Spearman `0.9141`)
- `txn_count_24h <-> txn_count_7d` (Pearson `0.8736`)

**Key Diagnosis:** Because `98.56%` of 1-minute windows have `txn_count_1m == 1` and `85.31%` of 1-hour windows have `txn_count_1h == 1`, `amount_sum_minor_1m` and `amount_sum_minor_1h` largely duplicate raw `amount`. Non-linear MI is highest for `log_amount` (`0.0254`) and `amount` (`0.0251`) because fraud concentrates in specific amount bands/channels, but raw amount has near-zero monotonic rank correlation (`0.5098`) when pooled across heterogeneous channels.

---

## 4. Channel-Specific Signal Analysis (Stage A, `n = 80,334`)

| Channel | Rows (`% Vol`) | Frauds (`% Fraud`) | Fraud Prev | `device_id` Missing | `device_type` Missing | `email_domain` Missing | `region` Missing | `device_accounts_7d` (`p50`) | Top Core Feature (Dir AUC) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **W** | `48,400` (`60.25%`) | `906` (`42.36%`) | `1.872%` | **`100.00%`** | **`100.00%`** | `22.07%` | `0.05%` | `9,603` | `amount_cents` (`0.6456`, `-`) |
| **C** | `8,603` (`10.71%`) | `838` (`39.18%`) | **`9.741%`** | `44.16%` | `15.19%` | `2.21%` | **`71.89%`** | `3,296` | `amount_sum_minor_1m` (`0.5737`, `+`) |
| **R** | `8,487` (`10.56%`) | `129` (`6.03%`) | `1.520%` | `3.91%` | `2.99%` | `0.08%` | `0.11%` | `1,512` | `amount_sum_minor_1m` (`0.6959`, `+`) |
| **H** | `12,671` (`15.77%`) | `212` (`9.91%`) | `1.673%` | `4.24%` | `2.71%` | `0.02%` | `0.24%` | `1,272` | `amount` / `log_amount` (`0.7999`, `+`) |
| **S** | `2,173` (`2.70%`) | `54` (`2.52%`) | `2.485%` | `12.84%` | `3.13%` | **`100.00%`** | `0.69%` | `1,694` | `amount_to_prior_max_ratio` (`0.7143`, `+`) |

- **Greatest Information Deficits (Channels C & W = `81.53%` of Stage A Fraud):**
  - **Channel C** is the highest-risk segment (`9.741%` prevalence, `39.18%` of all Stage A fraud), yet every core feature has AUC `<= 0.5737` (non-fraud mean `$48.00` vs fraud `$52.89`), `44.16%` lack `device_id`, and `71.89%` lack `region`.
  - **Channel W** (`42.36%` of Stage A fraud) has `100.0%` missing `device_id` and `device_type`, leaving `distinct_devices_24h == 1` on `92.31%` of rows and `device_accounts_7d` collapsed onto the `"unknown"` sentinel (`p50 = 9,603`).
- **Stronger Channels Underrepresented in Volume:** Channel H (`amount` AUC `0.7999`: non-fraud `$70.09` vs fraud `$170.09`) and Channel R (`0.6959`) together represent only `15.94%` of Stage A fraud.

---

## 5. Missingness & Historical-Window Analysis (Stage A, `n = 80,334`)

1. **Left-Censoring (Days 1–7 vs Days 8–19):**
   - **Days 1–7 (`2017-12-02` – `2017-12-08`, `n = 27,596`, `34.35%`):** `48.83%` have `prior_txn_count == 0` (cold-start) and `65.87%` have `amount_zscore == 0.0` (fraud prev `2.913%`).
   - **Days 8–19 (`2017-12-09` – `2017-12-20`, `n = 52,738`, `65.65%`):** `32.26%` have `prior_txn_count == 0` and `48.37%` have `amount_zscore == 0.0` (fraud prev `2.531%`).
   - **Cold-start vs Warm Prevalence:** Cold-start transactions (`prior_txn_count == 0`, `n = 30,486`, `37.95%`) have `1.834%` fraud prevalence vs `3.170%` for warm transactions (`prior_txn_count > 0`, `n = 49,848`, `62.05%`).
2. **Zero-Filled Missingness vs Genuine Zeros:**
   - Of the `43,689` (`54.38%`) rows with `amount_zscore == 0.0`, **`30,486` (`69.78%`) have `prior_txn_count == 0`** and **`11,486` (`26.29%`) have `prior_txn_count == 1`**. Only **`1,717` (`3.93%` of zeros; `2.14%` of Stage A)** represent a genuine `z = 0` with `prior_txn_count >= 2`.
   - Note: `seconds_since_prev` has `0.00%` `NaN` because first-seen entities receive a large sentinel/fallback, blurring true inter-transaction gaps.
3. **Device-ID Cardinality Artifact:** `94.12%` (`75,614 / 80,334`) of Stage A `device_id` values are generic strings (`unknown` `53,347`, `Windows` `11,364`, `iOS Device` `5,057`, `MacOS` `3,656`, `Trident/7.0` `2,190`), turning `device_accounts_7d` into a noisy popularity counter (`p50 = 6,747`) rather than a device-sharing signal.

---

## 6. Label & Temporal Analysis

- **Label Maturity (`label_reported_at - ts` on Stage A):** Observed on `is_fraud == 1` rows (`n = 2,139`) with `min = 3.000`, `p50 = 15.000`, `max = 30.000` days (`is_fraud == 0` has `NaN` `label_reported_at`), confirming the 30-day label-maturity horizon and validating the `>= 31`-day inter-stage gaps (`31.00d` A->B, `31.00d` B->C, `35.00d` C->D).
- **Intra-Stage A Volatility:** Daily fraud prevalence ranges from `1.618%` (`2017-12-17`) to `3.592%` (`2017-12-08`); Channel W share ranges from `46.54%` to `79.44%`, and Channel C share from `7.87%` to `14.85%`.
- **Cross-Stage Prevalence Shift (from `provenance.json`):** Stage A `2.66%` (`80,334` rows) -> Stage B `4.04%` (`19,699`) -> Stage C `3.45%` (`38,015`) -> Stage D `3.37%` (`37,121`).
- **Feasibility vs Promotion Targets:** With `mvp_prod_v2_core` limited to `23` features (where `10` pairs are `>= 0.85` correlated, `device_id` is `94.12%` generic/unknown, and Channel W/C lack identity/card/email/region context), **the current 23-feature core set on IEEE-CIS cannot realistically support `Recall @ 1% FPR >= 0.50` and `PR-AUC >= 0.60`** (Stage D achieved `0.0624` / `0.0232` recall and `0.0679` PR-AUC).

---

## 7. Ranked Feature Improvement Opportunities (Stage A Evidence)

| Rank | Opportunity | Stage A Signal (`n = 80,334`) | Ingestion Dependency |
|---:|---|---|---|
| **1** | **Add `region`, `email_domain`, `device_type`, `card_type`, `card_network` + interaction encoding** | 5-fold OOF TE ROC-AUC: `region` `0.7130`, `email_domain` `0.6419`, `device_type` `0.5939`, `card_type` `0.5841`; combined `channel\|card_type\|email_domain\|device_type` **`0.7563`** | In `ieee_transactions.parquet`; **missing** from `TransactionIn` (`ADR-0006` §3) |
| **2** | **Channel-normalized amount & cold-start indicators** (`amount / channel_median`, `is_cold_start`, `has_prior_std`) | `amount / channel_median` ROC-AUC `0.5945` (vs `0.5098` raw); `is_cold_start` separates `1.834%` vs `3.170%` prev; separates `96.07%` fallback zeros in `amount_zscore` | **Zero** new ingestion fields (derivable from `core_train` inputs) |
| **3** | **Same-entity repeated-amount & exact-amount velocity** (`prior_same_amount_count`, 1h/24h repeat counts) | `prior_same_amount_count >= 1` has `4.129%` fraud vs `2.322%` when `0` (`1.78x` risk ratio) | **Zero** new ingestion fields (Redis/PG entity state) |
| **4** | **Fix `device_id` sentinel/OS-string contamination** (exclude `unknown`, `Windows`, `iOS Device`, `MacOS`, `Trident/7.0` from `device_accounts_7d`) | Removes `94.12%` false-sharing collisions (`p50 = 6,747`) so `device_accounts_7d` reflects true shared devices where present | **Zero** new ingestion fields (feature-logic fix) |
| **5** | **Raw IEEE-CIS `C1–C14`, `D1–D15`, `V`-features, `R_emaildomain`, `addr1/2`, `card1–card6`** | Richer card/address/count/time-delta signals in `train_transaction.csv` (`394` cols) & `train_identity.csv` (`41` cols) | Requires expanding ingestion/gateway contract (`ADR-0006`) |

---

## 8. Additional Data Requirements

| Proposed Field | Fraud Signal Rationale | In `TransactionIn`? | In IEEE-CIS? | Channel Availability (Stage A) | External / Gateway Dep? | Risks (Leakage / Privacy / Ops) |
|---|---|---|---|---|---|---|
| `card_network` & `card_type` | `credit` (`4.010%`) vs `debit` (`1.969%`) is `2.04x` risk (`0.5841` OOF AUC) | No | Yes (`card4`, `card6`, parquet) | `99.97–100%` across W, C, R, H, S | Payment processor / BIN lookup | Low PII risk; requires schema + PG migration |
| `region` (`addr1` / `addr2`) | Strongest single unused field (`0.7130` OOF AUC) | No | Yes (`addr1`, parquet) | W `99.95%`, R `99.89%`, H `99.76%`, S `99.31%`, C `28.11%` | Billing/GeoIP from gateway | Coarse geo; must avoid target-encoding leakage (fit on Stage A only) |
| `email_domain` (`P_emaildomain`) | `hotmail` (`5.21%`) / `gmail` (`3.57%`) vs `yahoo` (`1.44%`) (`0.6419` OOF AUC) | No | Yes (`P_emaildomain`, parquet) | W `77.93%`, C `97.79%`, R `99.92%`, H `99.98%`, S `0.00%` | Checkout / account email | Domain-only avoids raw email PII; domain drift over time |
| `device_type` | `mobile` (`5.554%`) vs `desktop` (`3.016%`) vs `unknown` (`1.967%`) (`0.5939` OOF AUC) | No | Yes (`DeviceType`, parquet) | W `0%`, C `84.81%`, R `97.01%`, H `97.29%`, S `96.87%` | Client User-Agent / SDK | Low risk; missing on Channel W |
| True `device_fingerprint` & `ip_prefix` | Replaces OS-string `device_id` (`94.12%` generic) for true device-ring detection | `device_id`/`ip_id` exist in schema, unpopulated in W | Partial (`id_30`–`id_33`, `DeviceInfo`) | Present mainly in C/R/H/S | Client fingerprinting SDK / edge proxy | Privacy/GDPR consent; spoofing |
| `merchant_category` (`MCC`) & `card_present` / `3DS` | Separates high-risk digital goods (`C`) from retail (`W`/`R`) | `merchant_id` in schema, absent in IEEE-CIS | Proxy via `ProductCD` | `100%` if supplied by gateway | Payment gateway | Schema alignment & backfill |

---

## 9. Limitations & Unresolved Questions

1. **Synthetic / Anonymized IEEE-CIS Mapping:** `benchmark_entity_id` and `account_id` are derived proxy keys in `ieee_transactions.parquet`; true customer-account lifetime in production may differ from IEEE-CIS's 6-month anonymized card-entity proxy.
2. **Channel W Coverage:** Even with `region`, `email_domain`, and `card_type`, Channel W (`60.25%` of volume, `42.36%` of fraud) has `0%` `device_id`/`device_type`, so without gateway/SDK device signals or richer `C`/`D`/`V` IEEE-CIS signals, Channel W ceiling remains an open empirical question.
3. **Target Encoding Stability:** High-cardinality fields like `region` (`263` levels) and `email_domain` (`60` levels) must be evaluated with strict out-of-time / Stage A-only encoding to verify they do not overfit across Stages B and C.

---

## 10. Recommended Next Experimental Phase

**Do NOT authorize another controlled training run on `mvp_prod_v2_core` (`23` features) yet**—there is no evidence that hyperparameter tuning alone can overcome a `0.6096` single-feature AUC ceiling and `81.53%` fraud concentration in information-starved Channels W and C.

Before authorizing the next controlled experiment, execute a **Feature & Contract Readiness Phase (Stage A–C only, preserving Stage D)** in two steps:
1. **Zero-Ingestion-Dependency Feature Prototype (Stage A):** Test Rank #2–#4 derived features (`amount / channel_median`, `is_cold_start`, `has_prior_std`, `prior_same_amount_count`, and sentinel-filtered `device_accounts_7d`) on Stage A to quantify whether they materially lift Stage A cross-validated PR-AUC.
2. **ADR-0006 Contract Expansion Proposal:** Since the strongest available Stage A signals (`region` `0.7130`, `email_domain` `0.6419`, `device_type` `0.5939`, `card_type` `0.5841`, combined `0.7563`) already exist in `data/processed/ieee_transactions.parquet` but are blocked by `TransactionIn` / `mvp_prod_v2_core`, draft an owner-approved ADR-0006 amendment to admit `card_network`, `card_type`, `region`, `email_domain`, and `device_type` into a versioned `mvp_prod_v3` manifest before running a new controlled experiment.
