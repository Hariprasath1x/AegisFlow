# AegisFlow M3 — Isolated Four-Stage Core-Only Experiment Runner Implementation & Acceptance Audit (Tasks 5 & 5A)

**Date:** December 4, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow` (`feature/m3-fraud-models` @ `6e235602d1dd84723cc378d2df8553255bfd52da`)  
**Frozen M2:** `/Users/hariprasathc/Projects/aegisflow-release-m2` (`release/m2` @ `db30d9fc8c457016bb64b39d13797453d8bb74a6`, untouched)  
**Scope:** Implementation, safety hardening, and synthetic/stub unit tests only. **Zero real model training, calibration, threshold selection, Stage D evaluation, model promotion, or Git operations executed.**

---

## 1. Executive Implementation Verdict & Acceptance Findings

**Verdict: `IMPLEMENTED, HARDENED & UNIT-TESTED — AWAITING EXECUTION AUTHORIZATION`**  
The Task 5A acceptance audit identified 4 safety/reproducibility gaps in the initial Task 5 runner (`controlled_core_experiment.py`), all of which have been resolved and verified (`58 passed`, `0` failed, `0` skipped):
1. **Dataset SHA-256 Enforcement:** Added `APPROVED_DATASET_SHA256` (`02d5014856934cec6be9f39f236dfeba2cd9a6a77e74e02c61af8b141b3a7aee`) comparison with fail-closed rejection on mismatch.
2. **Manifest SHA-256 & Dtype Enforcement:** Added `APPROVED_CORE_MANIFEST_SHA256` (`5acc481ef96e48cec1b342cbc4fa1329cfcf3e968a65613acaf85e268a11b490`) comparison, exact 23-feature ordering check, B2 exclusion check, and strict `np.float64` dtype check.
3. **Crash-Safe Stage D State Machine:** Replaced post-hoc `stage_d_evaluated.flag` with a persistent `stage_d_state.json` state machine (`NOT_STARTED -> EVALUATION_CLAIMED -> COMPLETED`) where `EVALUATION_CLAIMED` is atomically persisted **before** Stage D prediction/evaluation and never auto-reset on crash.
4. **Complete Fixed Model Configuration & Hash:** Added `DEFAULT_FIXED_HYPERPARAMETERS`, `resolved_hyperparameters()` (eliminating hidden library defaults), and deterministic `config_sha256()` persisted in `provenance.json`.

---

## 2. Files Modified / Created

| File | Action | Purpose |
|---|---|---|
| [controlled_core_experiment.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/training/controlled_core_experiment.py) | **Modified (Hardened)** | Added approved SHA-256 enforcement, `np.float64` dtype checks, `resolved_hyperparameters()`, `config_sha256()`, and `NOT_STARTED -> EVALUATION_CLAIMED -> COMPLETED` Stage D state machine |
| [test_m3_controlled_core_experiment.py](file:///Users/hariprasathc/Projects/aegisflow/tests/m3/unit/test_m3_controlled_core_experiment.py) | **Modified (Expanded)** | Added `test_dataset_manifest_dtype_config_hash_and_crash_state_machine` covering SHA-256/order/dtype rejections, config hash stability, and crash after `EVALUATION_CLAIMED` |
| [m3_controlled_core_experiment_runner_implementation.md](file:///Users/hariprasathc/Projects/aegisflow/reports/m3_controlled_core_experiment_runner_implementation.md) | **Updated** | Documented Task 5A audit findings, corrections, state machine, and `58 passed` verification results |

---

## 3. Dataset & Manifest Identity Verification

- **Approved Dataset SHA-256:** `02d5014856934cec6be9f39f236dfeba2cd9a6a77e74e02c61af8b141b3a7aee` — verified in `load_and_validate_source_data()` (`enforce_sha256=True` default) and `prepare_four_stage_core_data()` (`enforce_dataset_sha256=True` default), failing closed with `ValueError` on mismatch and persisted in `provenance.json`.
- **Approved Core Manifest (`mvp_prod_v2_core`, `23` features):** `5acc481ef96e48cec1b342cbc4fa1329cfcf3e968a65613acaf85e268a11b490` — verified in `prepare_four_stage_core_data()` for schema version, SHA-256, exact 23-feature ordering, zero B2 features, and `np.float64` column dtypes.

---

## 4. Complete Model Configuration Contract

- `ControlledExperimentConfig.resolved_hyperparameters()` merges explicit `DEFAULT_FIXED_HYPERPARAMETERS[model_family]` with `config.hyperparameters` and forces `early_stopping_rounds = None` (zero mutable library defaults).
- `ControlledExperimentConfig.config_sha256()` hashes `(model_family, n_estimators, seed, max_fpr, resolved_hyperparameters, expected_dataset_sha256, expected_manifest_sha256, stage_boundaries)` and persists it in `provenance.json` alongside Python, NumPy, pandas, and joblib versions.

---

## 5. Stage D Persistent State-Machine Design

1. **`ControlledExperimentRunner.__init__()`:** Atomically creates `artifacts/fraud/controlled_core_experiments/<experiment_id>/` (`mkdir(exist_ok=False)`, failing closed on directory collision) and writes `stage_d_state.json` with `state = "NOT_STARTED"`.
2. **Pre-Evaluation Gate (`evaluate_stage_d_once()`):** Reads `stage_d_state.json` and raises `RuntimeError` if `state != "NOT_STARTED"` (`EVALUATION_CLAIMED` or `COMPLETED`).
3. **Atomic Claim (`EVALUATION_CLAIMED`):** Atomically writes `state = "EVALUATION_CLAIMED"` **before** `predict_proba(X_D)` or `evaluate_frozen_threshold()`. On crash, `EVALUATION_CLAIMED` remains on disk and is never auto-reset, requiring explicit owner investigation.
4. **Completion (`COMPLETED`):** Atomically writes `state = "COMPLETED"` only after all artifacts (`base_model.joblib`, `calibrator.joblib`, Stage C/D `.npy`, `threshold.json`, `manifest.json`, `report.json`, `provenance.json`) succeed.

---

## 6. Crash / Interruption & Regression Test Results

```bash
REDIS_URL=redis://localhost:6379/0 \
PYTHONPATH=ml/src:services/ingestion/src \
.venv-m2/bin/pytest \
  tests/m3/unit/test_m3_controlled_core_experiment.py \
  tests/m3/unit/test_m3_train_fraud.py \
  tests/m3/unit/test_m3_metrics.py \
  tests/m3/unit/test_m3_phase7_parity.py -v
```

- **Result:** **`58 passed, 36 warnings in 39.27s`** (`0` failed, `0` skipped; exit code `0`):
  - `tests/m3/unit/test_m3_controlled_core_experiment.py`: `4 passed` (synthetic data + `_StubModel`; verifies Task 2B boundaries/counts, gap-preserving history, Stage A-only encoder, A->B->C->D isolation, dataset/manifest SHA-256 mismatches, feature order/dtype mismatches, config hash stability, `EVALUATION_CLAIMED` crash retry rejection, and `COMPLETED` retry rejection)
  - `tests/m3/unit/test_m3_train_fraud.py`: `30 passed`
  - `tests/m3/unit/test_m3_metrics.py`: `20 passed`
  - `tests/m3/unit/test_m3_phase7_parity.py`: `4 passed`

---

## 7. Remaining Limitations & Safety Confirmation

- **Remaining Limitations:** Real Stage A model training, Stage B calibration, Stage C threshold selection, and Stage D evaluation remain unexecuted pending explicit owner authorization.
- **Safety Confirmation:** Confirmed — zero real model training, calibration, threshold selection, Stage D predictions/evaluation, MLflow alias/registration mutations, ADR/manifest/gate changes, Git operations, or frozen M2 modifications occurred.
