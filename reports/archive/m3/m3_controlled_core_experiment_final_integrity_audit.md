# AegisFlow M3 — Final Experiment Runner Concurrency & Integrity Audit (Task 5B)

**Date:** December 4, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow` (`feature/m3-fraud-models` @ `6e235602d1dd84723cc378d2df8553255bfd52da`)  
**Frozen M2:** `/Users/hariprasathc/Projects/aegisflow-release-m2` (`release/m2` @ `db30d9fc8c457016bb64b39d13797453d8bb74a6`, untouched)  
**Scope:** Strictly read-only audit of [controlled_core_experiment.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/training/controlled_core_experiment.py), plus one new multiprocessing concurrency test in [test_m3_controlled_core_experiment.py](file:///Users/hariprasathc/Projects/aegisflow/tests/m3/unit/test_m3_controlled_core_experiment.py). Zero real training, calibration, prediction, threshold selection, or Stage D evaluation executed.

---

## 1. Executive Verdict

**Verdict: `READY`** *(for single-process sequential experiment execution; `LOW` finding documented below for hypothetical multi-threaded calls on the same `ControlledExperimentRunner` instance).*

---

## 2. Stage D Concurrency Safety Audit

- **Cross-Process Mutual Exclusion (`PASS`):** `ControlledExperimentRunner.__init__()` ([controlled_core_experiment.py](file:///Users/hariprasathc/Projects/aegisflow/ml/src/aegis_ml/training/controlled_core_experiment.py#L487-L508)) executes `self.experiment_dir.mkdir(parents=True, exist_ok=False)` (`L494`), which is an atomic OS-level `mkdir` syscall. Two independent processes racing with the same `experiment_id` cannot both construct a runner; the loser fails immediately with `FileExistsError`. Concurrent artifact writes and second-runner bypasses are therefore prevented across processes.
- **Interrupted / Stale Process Safety (`PASS`):** `evaluate_stage_d_once()` (`L537-L560`) reads `stage_d_state.json`, rejects any state other than `"NOT_STARTED"`, and atomically writes `"EVALUATION_CLAIMED"` via `tempfile.mkstemp` + `os.replace` **before** Stage D prediction or evaluation. A crash after `"EVALUATION_CLAIMED"` leaves `"EVALUATION_CLAIMED"` on disk and blocks all retries (`RuntimeError`), never auto-resetting.
- **Same-Instance Multi-Threaded TOCTOU (`LOW` Finding — Not Implemented):** Inside `evaluate_stage_d_once()` (`L537-L560`), `read_stage_d_state()` followed by `_atomic_write_json(self._state_path, "EVALUATION_CLAIMED")` has no `threading.Lock` or `O_CREAT | O_EXCL` claim file (`stage_d.claim`). While two separate processes cannot share `experiment_dir`, two threads calling `evaluate_stage_d_once()` on the *same* `ControlledExperimentRunner` instance simultaneously could race between `L537` and `L549`.
  - **Exact Minimal Correction (deferred):** Wrap `evaluate_stage_d_once()` in a `self._eval_lock = threading.Lock()` and claim via `os.open(self.experiment_dir / "stage_d.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)`.

---

## 3. Dataset & Manifest Identity Verification (`PASS`)

- **Dataset SHA-256:** `compute_file_sha256()` (`L226-L232`) hashes raw file bytes in 1 MiB chunks; `load_and_validate_source_data()` (`L248-L270`) and `prepare_four_stage_core_data()` (`L305-L309`) enforce `APPROVED_DATASET_SHA256` (`02d5014856934cec6be9f39f236dfeba2cd9a6a77e74e02c61af8b141b3a7aee`) **before** feature construction.
- **Manifest SHA-256, Order & Dtypes:** `prepare_four_stage_core_data()` (`L297-L348`) enforces `feature_schema_version == "mvp_prod_v2_core"`, `APPROVED_CORE_MANIFEST_SHA256` (`5acc481ef96e48cec1b342cbc4fa1329cfcf3e968a65613acaf85e268a11b490`), exact 23-feature ordering, zero B2 features, and `np.float64` dtypes for all 23 columns.

---

## 4. Artifact & Crash Integrity (`PASS`)

- Existing directories fail closed (`mkdir(exist_ok=False)`).
- All state files and artifacts (`base_model.joblib`, `calibrator.joblib`, Stage C/D `.npy`, `threshold.json`, `manifest.json`, `report.json`, `provenance.json`) are written atomically via `tempfile.mkstemp` + `os.replace`.
- `stage_d_state.json` transitions to `"COMPLETED"` only after all artifacts persist (`L699-L707`).

---

## 5. Concurrency & Runner Test Results

```bash
PYTHONPATH=ml/src:services/ingestion/src \
.venv-m2/bin/pytest tests/m3/unit/test_m3_controlled_core_experiment.py -v
```

- **Result:** **`5 passed, 16 warnings in 4.48s`** (`0` failed, `0` skipped; exit code `0`), including `test_concurrent_processes_cannot_claim_same_experiment_id` (4 spawned processes racing at a `Barrier`: `1` succeeds with `NOT_STARTED`, `3` fail closed with `FileExistsError`).

---

## 6. Safety Confirmation

Confirmed: zero edits to `controlled_core_experiment.py`, zero real model training, calibration, prediction, threshold selection, Stage D evaluation, MLflow alias mutations, Git operations, or frozen M2 modifications occurred.
