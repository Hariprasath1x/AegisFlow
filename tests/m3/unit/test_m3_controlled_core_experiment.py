"""Unit tests for the isolated 4-stage controlled core-only experiment runner (Task 5)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from aegis_ml.features.prod_contract import B2_FEATURES, MVP_PROD_V2_CORE_FEATURES
from aegis_ml.training.controlled_core_experiment import (
    APPROVED_CORE_MANIFEST_SHA256,
    APPROVED_DATASET_SHA256,
    TASK_2B_STAGE_BOUNDARIES,
    ControlledExperimentConfig,
    ControlledExperimentRunner,
    PreparedFourStageData,
    StageBoundary,
    load_and_validate_source_data,
    prepare_four_stage_core_data,
)


class _StubModel:
    """Deterministic stub classifier; never trains real XGBoost/LightGBM."""

    def __init__(self, n_estimators: int, seed: int) -> None:
        self.n_estimators = n_estimators
        self.seed = seed
        self.fit_rows: int = 0
        self.fit_cols: list[str] = []
        self.fit_calls: int = 0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_StubModel":
        self.fit_calls += 1
        self.fit_rows = len(X)
        self.fit_cols = list(X.columns)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # Deterministic monotonic score in [0.05, 0.95] from amount
        amt = X["amount"].to_numpy(dtype=float)
        p1 = np.clip(amt / (amt.max() + 10.0), 0.05, 0.95)
        return np.column_stack([1.0 - p1, p1])


def _synthetic_boundaries() -> dict[str, StageBoundary]:
    return {
        "A": StageBoundary("A", pd.Timestamp("2026-01-01 00:00:00+00:00"), pd.Timestamp("2026-01-10 23:59:59+00:00")),
        "B": StageBoundary("B", pd.Timestamp("2026-02-11 00:00:00+00:00"), pd.Timestamp("2026-02-17 23:59:59+00:00")),
        "C": StageBoundary("C", pd.Timestamp("2026-03-21 00:00:00+00:00"), pd.Timestamp("2026-03-30 23:59:59+00:00")),
        "D": StageBoundary("D", pd.Timestamp("2026-05-01 00:00:00+00:00"), pd.Timestamp("2026-05-14 23:59:59+00:00")),
    }


def _make_synthetic_df() -> pd.DataFrame:
    """Build synthetic transactions across A, gap A->B, B, gap B->C, C, gap C->D, D."""
    rows = []
    idx = 0
    windows = [
        ("2026-01-01", 10, "A"),
        ("2026-01-15", 10, "gap_ab"),  # Gap transactions for shared account history
        ("2026-02-11", 7, "B"),
        ("2026-03-01", 10, "gap_bc"),
        ("2026-03-21", 10, "C"),
        ("2026-04-05", 10, "gap_cd"),
        ("2026-05-01", 14, "D"),
    ]
    for start_s, days, tag in windows:
        base = pd.Timestamp(f"{start_s} 06:00:00+00:00")
        for d in range(days):
            for rep in range(3):
                ts = base + timedelta(days=d, hours=rep * 2)
                is_fraud = int((idx % 5) == 0)
                rows.append(
                    {
                        "transaction_id": f"tx-{tag}-{idx}",
                        "ts": ts,
                        "account_id": "acct-shared" if rep == 0 else f"acct-{idx % 4}",
                        "amount": float(100.0 if is_fraud else 10.0 + (idx % 20)),
                        "channel": "card" if idx % 3 else ("transfer" if tag == "A" else "wallet"),
                        "is_fraud": is_fraud,
                    }
                )
                idx += 1
    return pd.DataFrame(rows)


def test_task_2b_contract_constants_and_validation_rejections():
    """Verify exact Task 2B UTC boundaries/counts and fail-closed config/timestamp checks."""
    assert TASK_2B_STAGE_BOUNDARIES["A"].expected_rows == 80_334
    assert TASK_2B_STAGE_BOUNDARIES["A"].expected_positives == 2_139
    assert TASK_2B_STAGE_BOUNDARIES["B"].expected_rows == 19_699
    assert TASK_2B_STAGE_BOUNDARIES["B"].expected_positives == 796
    assert TASK_2B_STAGE_BOUNDARIES["C"].expected_rows == 38_015
    assert TASK_2B_STAGE_BOUNDARIES["C"].expected_positives == 1_310
    assert TASK_2B_STAGE_BOUNDARIES["D"].expected_rows == 37_121
    assert TASK_2B_STAGE_BOUNDARIES["D"].expected_positives == 1_250

    # Early stopping is prohibited
    with pytest.raises(ValueError, match="Early stopping is prohibited"):
        ControlledExperimentConfig(
            experiment_id="bad-es",
            model_family="xgboost",
            n_estimators=100,
            hyperparameters={"early_stopping_rounds": 10},
        )

    # Naive timestamps and duplicate IDs fail closed
    df = _make_synthetic_df()
    df_naive = df.copy()
    df_naive["ts"] = df_naive["ts"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        load_and_validate_source_data("unused", df_override=df_naive, enforce_sha256=False)

    df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        load_and_validate_source_data("unused", df_override=df_dup, enforce_sha256=False)

    # Overlapping / <31d gap rejected
    bad_bounds = _synthetic_boundaries()
    bad_bounds["B"] = StageBoundary(
        "B",
        pd.Timestamp("2026-01-20 00:00:00+00:00"),
        pd.Timestamp("2026-01-25 00:00:00+00:00"),
    )
    cfg_bad = ControlledExperimentConfig(
        experiment_id="bad-gap",
        model_family="xgboost",
        n_estimators=50,
        enforce_expected_counts=False,
        enforce_dataset_sha256=False,
        stage_boundaries=bad_bounds,
    )
    df_ok, sha = load_and_validate_source_data("unused", df_override=df, enforce_sha256=False)
    with pytest.raises(ValueError, match="less than required"):
        prepare_four_stage_core_data(df_ok, cfg_bad, dataset_sha256=sha)

    # Unexpected row count rejected when enforce_expected_counts=True
    cfg_strict = ControlledExperimentConfig(
        experiment_id="strict-count",
        model_family="xgboost",
        n_estimators=50,
        enforce_expected_counts=True,
        enforce_dataset_sha256=False,
        stage_boundaries=TASK_2B_STAGE_BOUNDARIES,
    )
    with pytest.raises(ValueError, match="No rows found|row count"):
        prepare_four_stage_core_data(df_ok, cfg_strict, dataset_sha256=sha)


def test_chronological_history_across_gaps_and_stage_a_encoder_only(tmp_path: Path):
    """Verify gap rows feed historical features without resetting state or leaking encoder."""
    df = _make_synthetic_df()
    df_ok, sha = load_and_validate_source_data("unused", df_override=df, enforce_sha256=False)
    cfg = ControlledExperimentConfig(
        experiment_id="hist-check",
        model_family="xgboost",
        n_estimators=50,
        artifact_root=str(tmp_path),
        enforce_expected_counts=False,
        enforce_dataset_sha256=False,
        stage_boundaries=_synthetic_boundaries(),
    )
    prep = prepare_four_stage_core_data(df_ok, cfg, dataset_sha256=sha)

    # Exact 23 core features, no B2 features
    for Xk in (prep.X_A, prep.X_B, prep.X_C, prep.X_D):
        assert list(Xk.columns) == list(MVP_PROD_V2_CORE_FEATURES)
        assert all(b2 not in Xk.columns for b2 in B2_FEATURES)
        assert all(Xk[c].dtype == np.float64 for c in Xk.columns)

    # Channel 'wallet' only appears in B/C/D/gaps, never in A -> must NOT be in channel_mapping
    assert "wallet" not in prep.channel_mapping["channel"]
    assert "card" in prep.channel_mapping["channel"]
    assert "transfer" in prep.channel_mapping["channel"]

    # 'acct-shared' appears in A (10 rows), gap_ab (10 rows), B (7 rows) -> first B row must see 20 prior txns!
    first_b_shared_idx = df_ok.loc[
        (df_ok["ts"] >= cfg.stage_boundaries["B"].start)
        & (df_ok["ts"] <= cfg.stage_boundaries["B"].end)
        & (df_ok["account_id"] == "acct-shared")
    ].index[0]
    assert prep.X_B.loc[first_b_shared_idx, "prior_txn_count"] == 20.0


def test_isolation_guards_one_time_stage_d_and_atomic_artifacts(tmp_path: Path):
    """Verify A->B->C->D isolation, one-time Stage D guard, atomic artifacts, and no overwrite."""
    df = _make_synthetic_df()
    df_ok, sha = load_and_validate_source_data("unused", df_override=df, enforce_sha256=False)
    cfg = ControlledExperimentConfig(
        experiment_id="iso-run-1",
        model_family="lightgbm",
        n_estimators=75,
        seed=42,
        artifact_root=str(tmp_path),
        enforce_expected_counts=False,
        enforce_dataset_sha256=False,
        stage_boundaries=_synthetic_boundaries(),
    )
    prep = prepare_four_stage_core_data(df_ok, cfg, dataset_sha256=sha)
    runner = ControlledExperimentRunner(cfg)
    assert runner.read_stage_d_state() == "NOT_STARTED"

    # Out-of-order calls rejected
    with pytest.raises(RuntimeError, match="Stage A"):
        runner.calibrate_stage_b(prep)
    with pytest.raises(RuntimeError, match="Stage A and Stage B"):
        runner.select_threshold_stage_c(prep)
    with pytest.raises(RuntimeError, match="must be frozen"):
        runner.evaluate_stage_d_once(prep)

    stub_holder: list[_StubModel] = []

    def _build_stub(c: ControlledExperimentConfig, _y: np.ndarray) -> _StubModel:
        m = _StubModel(c.n_estimators, c.seed)
        stub_holder.append(m)
        return m

    with patch("aegis_ml.training.registry.register_candidate") as reg_spy:
        runner.fit_stage_a(prep, model_builder=_build_stub)
        assert stub_holder[0].fit_calls == 1
        assert stub_holder[0].fit_rows == len(prep.X_A)

        runner.calibrate_stage_b(prep)
        thr = runner.select_threshold_stage_c(prep)
        res = runner.evaluate_stage_d_once(prep)
        assert res["metrics"]["threshold"] == thr
        reg_spy.assert_not_called()

    # Second Stage D evaluation fails closed
    with pytest.raises(RuntimeError, match="COMPLETED"):
        runner.evaluate_stage_d_once(prep)

    # Reusing same experiment_id fails closed
    with pytest.raises(FileExistsError, match="refusing overwrite"):
        ControlledExperimentRunner(cfg)

    exp_dir = tmp_path / "iso-run-1"
    for fname in (
        "base_model.joblib",
        "calibrator.joblib",
        "probs_stage_c.npy",
        "y_stage_c.npy",
        "probs_stage_d.npy",
        "y_stage_d.npy",
        "threshold.json",
        "manifest.json",
        "report.json",
        "provenance.json",
        "stage_d_state.json",
    ):
        assert (exp_dir / fname).is_file(), f"Missing artifact {fname}"
    assert runner.read_stage_d_state() == "COMPLETED"

    prov = json.loads((exp_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["experiment_id"] == "iso-run-1"
    assert prov["dataset_sha256"] == sha
    assert prov["manifest_sha256"] == prep.manifest["manifest_sha256"]
    assert prov["config_sha256"] == cfg.config_sha256()
    assert prov["n_estimators"] == 75
    assert prov["seed"] == 42


def test_dataset_manifest_dtype_config_hash_and_crash_state_machine(tmp_path: Path):
    """Verify fail-closed SHA-256/order/dtype checks, config hash stability, and crash-safe Stage D state."""
    df = _make_synthetic_df()

    # 1. Dataset SHA-256 mismatch fails closed
    with pytest.raises(ValueError, match="Dataset SHA-256 mismatch"):
        load_and_validate_source_data(
            "unused", df_override=df, expected_sha256=APPROVED_DATASET_SHA256, enforce_sha256=True
        )
    df_ok, sha = load_and_validate_source_data("unused", df_override=df, enforce_sha256=False)

    cfg_sha_mismatch = ControlledExperimentConfig(
        experiment_id="bad-ds-sha",
        model_family="xgboost",
        n_estimators=50,
        artifact_root=str(tmp_path),
        enforce_expected_counts=False,
        enforce_dataset_sha256=True,
        expected_dataset_sha256=APPROVED_DATASET_SHA256,
        stage_boundaries=_synthetic_boundaries(),
    )
    with pytest.raises(ValueError, match="Dataset SHA-256 mismatch"):
        prepare_four_stage_core_data(df_ok, cfg_sha_mismatch, dataset_sha256=sha)

    # 2. Manifest SHA-256 mismatch fails closed
    cfg_bad_manifest = ControlledExperimentConfig(
        experiment_id="bad-man-sha",
        model_family="xgboost",
        n_estimators=50,
        artifact_root=str(tmp_path),
        enforce_expected_counts=False,
        enforce_dataset_sha256=False,
        expected_manifest_sha256="0" * 64,
        stage_boundaries=_synthetic_boundaries(),
    )
    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        prepare_four_stage_core_data(df_ok, cfg_bad_manifest, dataset_sha256=sha)

    # 3. Feature order & dtype mismatch fail closed
    cfg_ok = ControlledExperimentConfig(
        experiment_id="order-dtype-ok",
        model_family="xgboost",
        n_estimators=50,
        artifact_root=str(tmp_path),
        enforce_expected_counts=False,
        enforce_dataset_sha256=False,
        stage_boundaries=_synthetic_boundaries(),
    )
    assert APPROVED_CORE_MANIFEST_SHA256 == cfg_ok.expected_manifest_sha256
    with patch("aegis_ml.training.controlled_core_experiment.build_core_matrix") as mock_bcm:
        bad_order = pd.DataFrame({c: np.zeros(len(df_ok)) for c in reversed(MVP_PROD_V2_CORE_FEATURES)}, index=df_ok.index)
        mock_bcm.return_value = (bad_order, {"channel": {"card": 1.0}})
        with pytest.raises(ValueError, match="column order mismatch"):
            prepare_four_stage_core_data(df_ok, cfg_ok, dataset_sha256=sha)

        bad_dtype = pd.DataFrame({c: np.zeros(len(df_ok), dtype=np.float32) for c in MVP_PROD_V2_CORE_FEATURES}, index=df_ok.index)
        mock_bcm.return_value = (bad_dtype, {"channel": {"card": 1.0}})
        with pytest.raises(ValueError, match="dtype"):
            prepare_four_stage_core_data(df_ok, cfg_ok, dataset_sha256=sha)

    # 4. Configuration hash stability & explicit resolved hyperparameters
    cfg_a = ControlledExperimentConfig(experiment_id="c1", model_family="xgboost", n_estimators=100, seed=42)
    cfg_b = ControlledExperimentConfig(experiment_id="c2", model_family="xgboost", n_estimators=100, seed=42)
    cfg_c = ControlledExperimentConfig(experiment_id="c3", model_family="xgboost", n_estimators=101, seed=42)
    assert cfg_a.config_sha256() == cfg_b.config_sha256()
    assert cfg_a.config_sha256() != cfg_c.config_sha256()
    assert cfg_a.resolved_hyperparameters()["early_stopping_rounds"] is None

    # 5. Crash after EVALUATION_CLAIMED prevents retry and is not treated as COMPLETED
    prep = prepare_four_stage_core_data(df_ok, cfg_ok, dataset_sha256=sha)
    runner = ControlledExperimentRunner(cfg_ok)
    runner.fit_stage_a(prep, model_builder=lambda c, _y: _StubModel(c.n_estimators, c.seed))
    runner.calibrate_stage_b(prep)
    runner.select_threshold_stage_c(prep)

    with patch.object(runner, "_persist_artifacts", side_effect=RuntimeError("simulated crash")):
        with pytest.raises(RuntimeError, match="simulated crash"):
            runner.evaluate_stage_d_once(prep)

    assert runner.read_stage_d_state() == "EVALUATION_CLAIMED"
    assert not (runner.experiment_dir / "report.json").exists()
    with pytest.raises(RuntimeError, match="EVALUATION_CLAIMED"):
        runner.evaluate_stage_d_once(prep)


def _mp_init_worker(artifact_root: str, exp_id: str, barrier: Any, q: Any) -> None:
    try:
        cfg = ControlledExperimentConfig(
            experiment_id=exp_id,
            model_family="xgboost",
            n_estimators=50,
            artifact_root=artifact_root,
            enforce_expected_counts=False,
            enforce_dataset_sha256=False,
            stage_boundaries=_synthetic_boundaries(),
        )
        barrier.wait(timeout=5.0)
        runner = ControlledExperimentRunner(cfg)
        q.put(("ok", runner.read_stage_d_state()))
    except FileExistsError:
        q.put(("exists_error", None))
    except Exception as exc:
        q.put(("other_error", repr(exc)))


def test_concurrent_processes_cannot_claim_same_experiment_id(tmp_path: Path):
    """Verify atomic mkdir prevents two independent processes from claiming the same experiment_id."""
    ctx = multiprocessing.get_context("spawn")
    n_workers = 4
    barrier = ctx.Barrier(n_workers)
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_mp_init_worker, args=(str(tmp_path), "mp-race-1", barrier, q))
        for _ in range(n_workers)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=15.0)
        assert p.exitcode == 0

    outcomes = [q.get(timeout=2.0) for _ in range(n_workers)]
    assert outcomes.count(("ok", "NOT_STARTED")) == 1
    assert outcomes.count(("exists_error", None)) == n_workers - 1


class _FixedCalibrator:
    """Picklable deterministic calibrator returning pre-specified Stage D probabilities."""

    def __init__(self, probs_d: np.ndarray) -> None:
        self._probs_d = probs_d

    def transform(self, _raw: np.ndarray) -> np.ndarray:
        return self._probs_d


def _run_synthetic_stage_d_with_probs(
    tmp_path: Path,
    exp_id: str,
    y_d: np.ndarray,
    probs_d: np.ndarray,
    *,
    frozen_threshold: float = 0.5,
    df_d_amounts: np.ndarray | None = None,
) -> tuple[dict[str, Any], float, Path]:
    """Run ControlledExperimentRunner through Stage D with deterministic Stage D probabilities."""
    df = _make_synthetic_df()
    df_ok, sha = load_and_validate_source_data("unused", df_override=df, enforce_sha256=False)
    cfg = ControlledExperimentConfig(
        experiment_id=exp_id,
        model_family="lightgbm",
        n_estimators=50,
        seed=42,
        artifact_root=str(tmp_path),
        enforce_expected_counts=False,
        enforce_dataset_sha256=False,
        stage_boundaries=_synthetic_boundaries(),
    )
    prep = prepare_four_stage_core_data(df_ok, cfg, dataset_sha256=sha)
    reps = (len(y_d) // len(prep.df_D)) + 1
    df_d_sized = pd.concat([prep.df_D] * reps, ignore_index=True).iloc[: len(y_d)].copy()
    x_d_sized = pd.concat([prep.X_D] * reps, ignore_index=True).iloc[: len(y_d)].copy()
    if df_d_amounts is not None:
        df_d_sized["amount"] = df_d_amounts
    prep = replace(prep, df_D=df_d_sized, X_D=x_d_sized, y_D=y_d)
    runner = ControlledExperimentRunner(cfg)
    runner.fit_stage_a(prep, model_builder=lambda c, _y: _StubModel(c.n_estimators, c.seed))
    runner.calibrate_stage_b(prep)
    thr = runner.select_threshold_stage_c(prep)
    runner._frozen_threshold = float(frozen_threshold)
    runner._calibrator = _FixedCalibrator(probs_d)  # type: ignore[assignment]
    res = runner.evaluate_stage_d_once(prep)
    return res, thr, tmp_path / exp_id


def test_stage_d_gate_prevents_false_pass_when_frozen_fpr_exceeds_1pct(tmp_path: Path):
    """Test 1: Frozen-threshold recall >= 0.50 at FPR > 0.01 must NOT pass recall_at_1pct_fpr."""
    y_d = np.array([1] * 10 + [0] * 100, dtype=int)
    # 2 negatives at 0.9; 6 positives + 3 negatives at 0.6; 4 positives at 0.2; 95 negatives at 0.1
    # Frozen thr=0.5 -> recall=0.60 (>=0.50), fpr=0.05 (>0.01); max recall at FPR<=0.01 is 0.0 (<0.50)
    probs_d = np.array([0.6] * 6 + [0.2] * 4 + [0.9] * 2 + [0.6] * 3 + [0.1] * 95, dtype=float)
    res, _thr, _exp_dir = _run_synthetic_stage_d_with_probs(tmp_path, "med01-false-pass", y_d, probs_d)

    m = res["metrics"]
    assert m["frozen_threshold_recall"] == pytest.approx(0.60)
    assert m["frozen_threshold_fpr"] == pytest.approx(0.05)
    assert m["recall_at_1pct_fpr"] == pytest.approx(0.0)
    assert res["gates"]["recall_at_1pct_fpr"][0] is False


def test_stage_d_gate_passes_when_constrained_recall_meets_floor(tmp_path: Path):
    """Test 2: Valid recall >= 0.50 at FPR <= 0.01 passes recall_at_1pct_fpr against unchanged >= 0.50 floor."""
    y_d = np.array([1] * 10 + [0] * 100, dtype=int)
    # 6 positives at 0.9, 4 positives at 0.2; 2 negatives at 0.3, 98 negatives at 0.1
    # At thr=0.9 -> FPR=0.0 <= 0.01, recall=0.60; at thr=0.2 -> FPR=0.02 > 0.01
    probs_d = np.array([0.9] * 6 + [0.2] * 4 + [0.3] * 2 + [0.1] * 98, dtype=float)
    res, _thr, _exp_dir = _run_synthetic_stage_d_with_probs(tmp_path, "med01-valid-pass", y_d, probs_d)

    m = res["metrics"]
    assert m["recall_at_1pct_fpr"] == pytest.approx(0.60)
    assert res["gates"]["recall_at_1pct_fpr"][0] is True


def test_stage_d_keeps_stage_c_threshold_frozen_and_distinguishes_metrics(tmp_path: Path):
    """Test 3: Frozen-threshold recall and recall_at_1pct_fpr can differ while Stage C threshold stays frozen."""
    y_d = np.array([1] * 10 + [0] * 100, dtype=int)
    probs_d = np.array([0.9] * 4 + [0.6] * 4 + [0.2] * 2 + [0.7] * 3 + [0.1] * 97, dtype=float)
    # Frozen thr=0.5 -> recall=0.80, fpr=0.03; at FPR<=0.01 (thr>0.7) -> recall=0.40
    res, _thr, exp_dir = _run_synthetic_stage_d_with_probs(
        tmp_path, "med01-distinction", y_d, probs_d, frozen_threshold=0.5
    )

    m = res["metrics"]
    assert m["threshold"] == pytest.approx(0.5)
    assert m["frozen_threshold_recall"] == pytest.approx(0.80)
    assert m["recall_at_1pct_fpr"] == pytest.approx(0.40)
    assert m["frozen_threshold_recall"] != m["recall_at_1pct_fpr"]
    thr_json = json.loads((exp_dir / "threshold.json").read_text(encoding="utf-8"))
    assert thr_json["frozen_threshold"] != 0.9


def test_stage_d_other_gates_and_reporting_remain_consistent(tmp_path: Path):
    """Test 4: Other gates (lift_over_rules, pr_auc, ece) and report.json semantics remain consistent."""
    y_d = np.array([1] * 10 + [0] * 100, dtype=int)
    probs_d = np.array([0.9] * 6 + [0.2] * 4 + [0.1] * 100, dtype=float)
    res, _thr, exp_dir = _run_synthetic_stage_d_with_probs(tmp_path, "med01-report", y_d, probs_d)

    assert set(res["gates"].keys()) == {"recall_at_1pct_fpr", "lift_over_rules", "pr_auc", "ece"}
    report = json.loads((exp_dir / "report.json").read_text(encoding="utf-8"))
    for key in ("frozen_threshold_recall", "frozen_threshold_fpr", "recall_at_1pct_fpr"):
        assert key in report["metrics"]
    assert report["gates"]["recall_at_1pct_fpr"]["passed"] is True


def test_stage_d_lift_over_rules_prevents_false_pass_when_frozen_fpr_exceeds_1pct(tmp_path: Path):
    """Test A: Unconstrained frozen-threshold recall cannot cause a false lift_over_rules pass."""
    y_d = np.array([1] * 10 + [0] * 100, dtype=int)
    # R001 (amount > 50_000) fires on 4/10 positives and 0/100 negatives -> base_op recall = 0.40 at FPR = 0.0
    amounts_d = np.array([60_000.0] * 4 + [100.0] * 6 + [100.0] * 100, dtype=float)
    # Frozen thr=0.5 -> recall=0.80 (fpr=0.03 > 0.01) => apparent lift=1.00 >= 0.30
    # Constrained FPR<=0.01 -> recall=0.40 => true matched-FPR lift=0.00 < 0.30
    probs_d = np.array([0.9] * 4 + [0.6] * 4 + [0.2] * 2 + [0.7] * 3 + [0.1] * 97, dtype=float)
    res, _thr, _exp_dir = _run_synthetic_stage_d_with_probs(
        tmp_path,
        "med01-lift-false-pass",
        y_d,
        probs_d,
        frozen_threshold=0.5,
        df_d_amounts=amounts_d,
    )

    m = res["metrics"]
    assert m["rules_baseline_recall"] == pytest.approx(0.40)
    assert m["frozen_threshold_recall"] == pytest.approx(0.80)
    assert m["recall_at_1pct_fpr"] == pytest.approx(0.40)
    assert m["lift_over_rules"] < 0.30
    assert m["lift_over_rules"] == pytest.approx(0.0)
    assert res["gates"]["lift_over_rules"][0] is False


def test_stage_d_lift_over_rules_uses_constrained_recall_at_matched_fpr(tmp_path: Path):
    """Test B: lift_over_rules uses constrained_op['recall'] at matched <= 1% FPR and passes >= 0.30."""
    y_d = np.array([1] * 10 + [0] * 100, dtype=int)
    # R001 fires on 4/10 positives -> base_op recall = 0.40 at FPR = 0.0
    amounts_d = np.array([60_000.0] * 4 + [100.0] * 6 + [100.0] * 100, dtype=float)
    # Frozen thr=0.95 -> frozen_threshold_recall = 0.0; constrained FPR<=0.01 -> recall = 0.60
    probs_d = np.array([0.9] * 6 + [0.2] * 4 + [0.3] * 2 + [0.1] * 98, dtype=float)
    res, _thr, _exp_dir = _run_synthetic_stage_d_with_probs(
        tmp_path,
        "med01-lift-matched-fpr",
        y_d,
        probs_d,
        frozen_threshold=0.95,
        df_d_amounts=amounts_d,
    )

    m = res["metrics"]
    assert m["rules_baseline_recall"] == pytest.approx(0.40)
    assert m["frozen_threshold_recall"] == pytest.approx(0.0)
    assert m["recall_at_1pct_fpr"] == pytest.approx(0.60)
    assert m["frozen_threshold_recall"] != m["recall_at_1pct_fpr"]
    expected_lift = (m["recall_at_1pct_fpr"] - m["rules_baseline_recall"]) / m["rules_baseline_recall"]
    assert expected_lift == pytest.approx(0.50)
    assert m["lift_over_rules"] == pytest.approx(expected_lift)
    assert res["gates"]["lift_over_rules"][0] is True
