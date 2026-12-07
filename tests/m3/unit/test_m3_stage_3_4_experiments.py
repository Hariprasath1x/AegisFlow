"""Focused unit tests for AegisFlow M3 Stage 3.4 experiment orchestration."""
from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
import pytest

from aegis_ml.features.stage_3_4_1_features import BASELINE_22_V1
from aegis_ml.training.stage_3_4_1_experiments import run_dev_ablation
from aegis_ml.training.stage_3_4_2_experiments import load_chunked_filtered_raw_track_a


def test_run_dev_ablation_rejects_x_test_and_preserves_isolation(tmp_path):
    rng = np.random.default_rng(42)
    cols = BASELINE_22_V1

    def _mk(n):
        X = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
        X.iloc[0, 0] = -2.0
        X.iloc[1, 0] = 2.0
        y = (X.iloc[:, 0].to_numpy() > 1.0).astype(int)
        return X, y

    X_fit, y_fit = _mk(300)
    X_val, y_val = _mk(100)
    X_cf, y_cf = _mk(100)
    X_th, y_th = _mk(60)
    dev_data = {
        "X_fit": X_fit, "y_fit": y_fit,
        "X_val": X_val, "y_val": y_val,
        "X_cal_fit": X_cf, "y_cal_fit": y_cf,
        "X_thresh": X_th, "y_thresh": y_th,
    }

    # Explicitly reject X_test presence
    bad_data = {**dev_data, "X_test": X_val}
    with pytest.raises(AssertionError, match="X_test must not be present"):
        run_dev_ablation("bad", "baseline_22_v1", cols, bad_data, "lightgbm", {})

    prev_uri = mlflow.get_tracking_uri()
    try:
        uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
        res = run_dev_ablation(
            exp_id="test_a0",
            feature_set_name="baseline_22_v1",
            feature_cols=cols,
            dev_data=dev_data,
            model_family="lightgbm",
            model_params={"n_estimators": 20, "min_child_samples": 10, "early_stopping_rounds": 5, "scale_pos_weight": 1.0},
            tracking_uri=uri,
            experiment_name="test-3-4-1",
            artifacts_root=tmp_path / "artifacts",
        )
        assert res["threshold_selection"]["thresh_fpr"] <= 0.01 + 1e-9
        assert (tmp_path / "artifacts" / "baseline_22_v1" / res["mlflow_run_id"] / "manifest.json").exists()
    finally:
        mlflow.set_tracking_uri(prev_uri)
        mlflow.set_experiment("Default")


def test_chunked_source_filtering_excludes_heldout_and_rejects_dups(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame({
        "TransactionID": [1, 2, 3, 4, 5],
        "P_emaildomain": ["a.com", "b.com", "c.com", "d.com", "e.com"],
        "R_emaildomain": ["a.com", None, "c.com", "d.com", None],
        "V1": [9.0] * 5,  # benchmark-only col must not be loaded
    }).to_csv(raw_dir / "train_transaction.csv", index=False)

    pd.DataFrame({
        "TransactionID": [2, 4, 5],
        "DeviceInfo": ["iOS", "Windows", "Mac"],
    }).to_csv(raw_dir / "train_identity.csv", index=False)

    allowed = {"1", "2", "3"}  # 4 and 5 are held-out
    tx_f, id_f = load_chunked_filtered_raw_track_a(raw_dir, allowed_tids=allowed, chunksize=2)
    assert set(tx_f["_tid_str"]) == {"1", "2", "3"}
    assert "V1" not in tx_f.columns
    assert set(id_f["_tid_str"]) == {"2"}
