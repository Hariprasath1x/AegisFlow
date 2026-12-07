"""Focused unit tests for AegisFlow M3 Stage 3.3 controlled experiments."""
from __future__ import annotations

import json
from unittest.mock import patch

import mlflow
import numpy as np
import pandas as pd
import pytest

from aegis_ml.models.fraud_models import train_lightgbm
from aegis_ml.training.stage_3_3_experiments import (
    evaluate_frozen_candidate_on_test,
    run_single_experiment,
    select_best_candidate,
    split_calibration_and_threshold,
)


def _make_synthetic_prepared(n_fit=200, n_val=60, n_cal=90, n_test=80, seed=42):
    rng = np.random.default_rng(seed)
    cols = [f"f{i}" for i in range(6)]
    total = n_fit + n_val + n_cal + n_test
    X_all = pd.DataFrame(rng.normal(size=(total, 6)), columns=cols)
    # Inject modest signal in f0
    logits = 2.5 * X_all["f0"].to_numpy() - 1.8
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_all = (rng.uniform(size=total) < probs).astype(int)
    # Ensure both classes exist in every slice
    for start, end in [
        (0, n_fit),
        (n_fit, n_fit + n_val),
        (n_fit + n_val, n_fit + n_val + 60),
        (n_fit + n_val + 60, n_fit + n_val + n_cal),
        (n_fit + n_val + n_cal, total),
    ]:
        y_all[start] = 0
        y_all[start + 1] = 1

    idx_fit = slice(0, n_fit)
    idx_val = slice(n_fit, n_fit + n_val)
    idx_cal = slice(n_fit + n_val, n_fit + n_val + n_cal)
    idx_test = slice(n_fit + n_val + n_cal, total)

    test_df = pd.DataFrame({"amount": rng.uniform(10.0, 500.0, size=n_test)}, index=X_all.index[idx_test])
    return {
        "X_fit": X_all.iloc[idx_fit],
        "y_fit": y_all[idx_fit],
        "X_val": X_all.iloc[idx_val],
        "y_val": y_all[idx_val],
        "X_cal": X_all.iloc[idx_cal],
        "y_cal": y_all[idx_cal],
        "X_test": X_all.iloc[idx_test],
        "y_test": y_all[idx_test],
        "test": test_df,
    }


def test_split_calibration_and_threshold_chronological_and_disjoint():
    prep = _make_synthetic_prepared(n_cal=90)
    cal_split = split_calibration_and_threshold(prep["X_cal"], prep["y_cal"], cal_fit_fraction=2.0 / 3.0)

    X_cf, X_th = cal_split["X_cal_fit"], cal_split["X_thresh"]
    assert len(X_cf) == 60
    assert len(X_th) == 30
    assert set(X_cf.index).isdisjoint(set(X_th.index))
    assert list(X_cf.index) + list(X_th.index) == list(prep["X_cal"].index)


def test_train_lightgbm_respects_explicit_scale_pos_weight():
    prep = _make_synthetic_prepared()
    m1, _ = train_lightgbm(
        prep["X_fit"],
        prep["y_fit"],
        prep["X_val"],
        prep["y_val"],
        {"n_estimators": 10, "early_stopping_rounds": 5, "scale_pos_weight": 1.0},
    )
    m2, _ = train_lightgbm(
        prep["X_fit"],
        prep["y_fit"],
        prep["X_val"],
        prep["y_val"],
        {"n_estimators": 10, "early_stopping_rounds": 5, "scale_pos_weight": 6.04},
    )
    assert m1.get_params()["scale_pos_weight"] == 1.0
    assert m2.get_params()["scale_pos_weight"] == 6.04


def test_run_single_experiment_isolation_and_frozen_test(tmp_path):
    prep = _make_synthetic_prepared(n_fit=300, n_val=90, n_cal=150, n_test=100, seed=7)
    cal_split = split_calibration_and_threshold(prep["X_cal"], prep["y_cal"])

    # Remove X_test/y_test from prepared during run_single_experiment to prove test is never accessed
    dev_only_prep = {
        "X_fit": prep["X_fit"],
        "y_fit": prep["y_fit"],
        "X_val": prep["X_val"],
        "y_val": prep["y_val"],
    }
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    exp_dir = tmp_path / "artifacts" / "exp_test"

    prev_uri = mlflow.get_tracking_uri()
    try:
        summary = run_single_experiment(
            exp_id="exp_test",
            lgb_params={"n_estimators": 20, "num_leaves": 15, "min_child_samples": 10, "early_stopping_rounds": 5},
            prepared=dev_only_prep,
            cal_split=cal_split,
            artifact_subdir=exp_dir,
            tracking_uri=tracking_uri,
            experiment_name="test-stage-3-3",
        )

        assert (exp_dir / "model.joblib").exists()
        assert (exp_dir / "calibrator.joblib").exists()
        assert (exp_dir / "dev_summary.json").exists()
        assert summary["threshold_selection"]["thresh_fpr"] <= 0.01 + 1e-9
        assert np.isfinite(summary["threshold_selection"]["frozen_threshold"])

        mlflow.set_tracking_uri(tracking_uri)
        run = mlflow.tracking.MlflowClient().get_run(summary["mlflow_run_id"])
        assert run.data.params["exp_id"] == "exp_test"
        assert run.data.params["X_cal_fit_rows"] == "100"
        assert run.data.params["X_thresh_rows"] == "50"
    finally:
        mlflow.set_tracking_uri(prev_uri)
        mlflow.set_experiment("Default")

    # Evaluate frozen candidate once on X_test
    test_res = evaluate_frozen_candidate_on_test(
        summary,
        exp_dir,
        prep,
        rules_baseline_recall=0.01,
    )
    assert test_res["frozen_operating_point"]["threshold"] == summary["threshold_selection"]["frozen_threshold"]
    assert "pr_auc" in test_res["threshold_free"]
    assert len(test_res["gates"]) == 4


def test_select_best_candidate_uses_dev_metrics_only():
    s1 = {"exp_id": "a", "validation": {"val_pr_auc": 0.15}, "threshold_selection": {"thresh_recall": 0.10}}
    s2 = {"exp_id": "b", "validation": {"val_pr_auc": 0.22}, "threshold_selection": {"thresh_recall": 0.08}}
    assert select_best_candidate([s1, s2])["exp_id"] == "b"
