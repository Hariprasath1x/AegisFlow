# AegisFlow — Final Leakage-Safe Temporal Split Design (Task 2B)

**Date:** December 4, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow` (`feature/m3-fraud-models` @ `6e235602d1dd84723cc378d2df8553255bfd52da`)  
**Frozen M2:** `/Users/hariprasathc/Projects/aegisflow-release-m2` (`release/m2` @ `db30d9fc8c457016bb64b39d13797453d8bb74a6`, untouched)  
**Verdict:** **`CONDITIONALLY READY`** — *An exact, chronologically ordered 4-stage split satisfying all `30d` label-maturity and `24h` feature-embargo constraints exists (`A: Dec 2–20`, `B: Jan 21–27`, `C: Feb 28–Mar 9`, `D: Apr 14–27`), **but** enforcing two `31d` gaps inside `Weeks 0–13` compresses Stage A (Development) to `19` days (`80,334` rows, `< 30d` B2 warm-up inside Dev) and introduces seasonal prevalence shift (`2.663%` in Dev vs. `3.367%–4.041%` in B/C/D).*

---

## 1. Executive Summary

- **Candidate Final Holdout (`Weeks 19–20`, Stage D):** Verified `37,121` rows, `1,250` positives (`3.367%` prevalence), `2018-04-14 00:01:09+00:00` to `2018-04-27 23:59:46+00:00`, `100%` mature (`37,121 / 37,121`) with `35.00` days remaining before `ts_max = 2018-06-01 23:58:51+00:00`. Preserved completely untouched.
- **Strict `>= 31d` (`30d + 24h`) 4-Stage Allocation:**
  - **Stage A (Development):** `2017-12-02 00:00:00+00:00` to `2017-12-20 23:59:51+00:00` (`80,334` rows, `2,139` pos).
  - **Stage B (Calibration):** `2018-01-21 00:00:18+00:00` to `2018-01-27 23:59:29+00:00` (`19,699` rows, `796` pos).
  - **Stage C (Threshold Selection):** `2018-02-28 00:00:03+00:00` to `2018-03-09 23:59:48+00:00` (`38,015` rows, `1,310` pos, `36,705` neg).
  - **Stage D (Final Holdout, Weeks `19–20`):** `2018-04-14 00:01:09+00:00` to `2018-04-27 23:59:46+00:00` (`37,121` rows, `1,250` pos).
- **All Adjacent Boundaries Pass:** `A -> B` (`31d 00:00:27`), `B -> C` (`31d 00:00:34`), and `C -> D` (`35d 00:01:21`) all satisfy `>= 30d` label horizon + `>= 24h` feature embargo.

---

## 2. Exact Four-Stage Partition Table (`VERIFIED`)

Verified via `/Users/hariprasathc/.gemini/antigravity/brain/9a59dcd4-39ac-4bb6-81e1-7f5b1d706e2d/scratch/audit_final_split_design.py`:

| Stage | Purpose | Exact Min Timestamp (UTC) | Exact Max Timestamp (UTC) | Rows (`n`) | Fraud Pos | Negatives | Prevalence | Channel Distribution (`W / C / R / H / S`) |
|---|---|---|---|---:|---:|---:|---:|---|
| **A** | Development & model selection | `2017-12-02 00:00:00+00:00` | `2017-12-20 23:59:51+00:00` | `80,334` | `2,139` | `78,195` | `0.02663` | `48,400 / 8,603 / 8,487 / 12,671 / 2,173` |
| **B** | Calibration fitting | `2018-01-21 00:00:18+00:00` | `2018-01-27 23:59:29+00:00` | `19,699` | `796` | `18,903` | `0.04041` | `15,955 / 2,138 / 727 / 492 / 387` |
| **C** | Threshold selection (`1% FPR`) | `2018-02-28 00:00:03+00:00` | `2018-03-09 23:59:48+00:00` | `38,015` | `1,310` | `36,705` | `0.03446` | `32,084 / 3,647 / 1,068 / 758 / 458` |
| **D** | Final Holdout (`Weeks 19–20`) | `2018-04-14 00:01:09+00:00` | `2018-04-27 23:59:46+00:00` | `37,121` | `1,250` | `35,871` | `0.03367` | `30,189 / 3,778 / 1,531 / 972 / 651` |

---

## 3. Temporal Boundary Calculations (`PASS`)

| Adjacent Boundary | Previous Max Timestamp | Next Min Timestamp | Elapsed Time | `>= 30d` Horizon? | `>= 24h` Embargo? | `>= 31d` Total? | Status |
|---|---|---|---|---|---|---|---|
| `A -> B` | `2017-12-20 23:59:51+00:00` | `2018-01-21 00:00:18+00:00` | `31d 00:00:27` (`31.0003d`) | `PASS` | `PASS` | `PASS` | `PASS` |
| `B -> C` | `2018-01-27 23:59:29+00:00` | `2018-02-28 00:00:03+00:00` | `31d 00:00:34` (`31.0004d`) | `PASS` | `PASS` | `PASS` | `PASS` |
| `C -> D` | `2018-03-09 23:59:48+00:00` | `2018-04-14 00:01:09+00:00` | `35d 00:01:21` (`35.0009d`) | `PASS` | `PASS` | `PASS` | `PASS` |

- Historical behavioural features (`build_core_matrix` / `build_extended_matrix`) are computed strictly prior (`ts < t`) using only transactions preceding each event's timestamp, with zero future-label or future-event leakage.

---

## 4. Label-Maturity Verification (`PASS`)

- **Stage A:** Matures by `2018-01-19 23:59:51+00:00` (`<= B_min`).
- **Stage B:** Matures by `2018-02-26 23:59:29+00:00` (`<= C_min`).
- **Stage C:** Matures by `2018-04-08 23:59:48+00:00` (`<= D_min`).
- **Stage D (`Weeks 19–20`):** Ends `2018-04-27 23:59:46+00:00`, maturing by `2018-05-27 23:59:46+00:00` (`<= ts_max = 2018-06-01 23:58:51+00:00`, `37,121 / 37,121` mature).

---

## 5. Development Sufficiency Assessment (`WARNING`)

- **Volume:** `80,334` rows (`2,139` fraud positives, `2.663%`) is sufficient to fit XGBoost/LightGBM and run short-horizon rolling-origin CV (e.g., 3-day or 4-day folds across the 19-day span) for hyperparameter and feature comparison.
- **Material Limitations:**
  1. **Incomplete 30-Day B2 Warm-Up in Stage A:** Because Stage A spans `19` days (`Dec 2–20`) from dataset origin (`Dec 2`), no transaction in Stage A has a full 30-day prior B2 history (unlike Stages B, C, and D, which have `>= 50` days of prior history).
  2. **Seasonal & Channel Shift:** Stage A has `2.663%` fraud prevalence and `60.2%` Channel W share (`48,400 / 80,334`), compared to `3.367%–4.041%` prevalence and `81.0%–84.4%` Channel W share in Stages B, C, and D.

---

## 6. Calibration Sufficiency Assessment (`PASS`)

- **Stage B (`19,699` rows, `796` positives, `18,903` negatives):** Sufficient sample size (`~64%` of the previous `30,614`-row `X_cal`) with `4.041%` prevalence and `81.0%` Channel W share closely matching Stage D (`81.3%` Channel W).
- **Note:** As observed in the E4 audit, `IsotonicRegression` on `~20k` rows can still produce coarse probability ties near the tail; smooth calibration (Platt/sigmoid or regularized isotonic) should be compared inside Stage A/B without consulting Stage D.

---

## 7. Threshold-Selection Statistical Assessment (`PASS`)

- **Stage C (`38,015` rows, `1,310` positives, `36,705` negatives):**
  - At the `1% FPR` operating point (`p = 0.01`):
    - Expected false positives = `367.1`
    - Binomial standard error: $\text{SE}(\widehat{\text{FPR}}) = \sqrt{\frac{0.01 \times 0.99}{36,705}} = 0.00052$
    - `95%` confidence interval: **`[0.00898, 0.01102]`** (`±0.10%` FPR precision).
  - With `36,705` negatives and `1,310` positives (and `84.4%` Channel W share), Stage C provides tight statistical precision for fixing the `1% FPR` threshold prior to Stage D evaluation.

---

## 8. Final-Holdout Preservation Evidence (`VERIFIED`)

- **Holdout Window (`Weeks 19–20`):** `2018-04-14 00:01:09+00:00` to `2018-04-27 23:59:46+00:00` (`37,121` rows, `1,250` positives, `35,871` negatives).
- **Preservation Status:** Completely untouched — zero models trained, tuned, calibrated, thresholded, or evaluated on Weeks `19–20`. Only aggregate metadata (row/positive counts, min/max timestamps, channel counts, and maturity) was verified.

---

## 9. Unresolved Limitations

1. **19-Day Stage A Span:** Enforcing `>= 31d` separations between all 4 stages inside `Weeks 0–13` restricts Stage A to `19` days (`< 30d` B2 warm-up inside Dev).
2. **IEEE-CIS Channel W Device Gap:** `device_id` remains `100%` missing in Channel `W` across all 4 stages; clearing `Recall >= 0.50` and `PR-AUC >= 0.60` likely requires production-native telemetry with populated `device_id` or gateway metadata.

---

## 10. Final Recommendation (`CONDITIONALLY READY`)

**Verdict: `CONDITIONALLY READY`** — Adopt the exact 4-stage partition (`A: Dec 2–20`, `B: Jan 21–27`, `C: Feb 28–Mar 9`, `D: Apr 14–27`) for any future IEEE-CIS validation run that requires strict `30d + 24h` separation between all four stages, while documenting the `19`-day Stage A B2 warm-up limitation and preserving `Weeks 19–20` for a single final evaluation.
