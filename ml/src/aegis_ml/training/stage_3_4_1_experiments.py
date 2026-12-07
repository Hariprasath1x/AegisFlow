"""AegisFlow M3 Stage 3.4.1: Development-Only Feature Ablation Runner.

Strictly excludes X_test. Prepares only mature training partitions (X_fit, X_val,
X_cal_fit, X_thresh), joins required raw IEEE-CIS columns 1:1 on TransactionID,
runs LightGBM (scale_pos_weight=1.0) and XGBoost ablations, and logs to MLflow.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from ..evaluation.metrics import evaluate_frozen_threshold, select_deployment_threshold
from ..features.stage_3_4_1_features import (
    build_stage_3_4_1_candidate_columns,
    feature_manifest,
)
from ..models.calibration import Calibrator, expected_calibration_error
from ..models.fraud_models import train_lightgbm, train_xgboost
from .matrix import build, encode_categoricals
from .splits import strict_maturity_mask, time_split, training_cutoff
from .stage_3_3_experiments import split_calibration_and_threshold

ISOLATED_MLFLOW_URI = (
    "sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db"
)
EXPERIMENT_NAME = "aegisflow-m3-stage-3-4-1-features"
ARTIFACTS_ROOT = pathlib.Path("artifacts/fraud/stage_3_4_1")

RAW_TX_COLS = [
    "TransactionID",
    "card2",
    "card3",
    "P_emaildomain",
    "R_emaildomain",
    "C1",
    "C13",
    "C14",
    "D1",
    "D10",
    "D15",
    "V45",
    "V87",
    "V201",
    "M4",
    "M6",
]


def prepare_dev_only(
    params: dict[str, Any],
    parquet_path: str | pathlib.Path = "data/processed/ieee_transactions.parquet",
    raw_dir: str | pathlib.Path = "data/raw/ieee",
) -> dict[str, Any]:
    """Load mature training rows ONLY (X_test strictly excluded) and build dev matrices."""
    df = pd.read_parquet(parquet_path)
    if not df["ts"].is_monotonic_increasing:
        df = df.sort_values("ts").reset_index(drop=True)

    df["split"] = time_split(
        df["ts"],
        params["train_weeks"],
        params["test_weeks"],
        params["embargo_hours"],
    )
    training_as_of = training_cutoff(
        df["ts"],
        params["train_weeks"],
        params["embargo_hours"],
    )
    mature_mask = strict_maturity_mask(
        df["ts"],
        as_of=training_as_of,
        horizon_days=params["label_horizon_days"],
    )

    # Strictly retain mature training rows ONLY; drop test/immature/embargo rows immediately
    train_df = (
        df[(df["split"] == "train") & mature_mask]
        .sort_values("ts")
        .reset_index(drop=True)
    )
    if len(train_df) == 0:
        raise ValueError("Mature training split is empty")

    # Join required raw IEEE-CIS columns 1:1 on TransactionID
    raw_path = pathlib.Path(raw_dir)
    tx_raw = pd.read_csv(raw_path / "train_transaction.csv", usecols=RAW_TX_COLS)
    if tx_raw["TransactionID"].duplicated().any():
        raise ValueError("Duplicate TransactionID in train_transaction.csv")
    tx_raw["_tid_str"] = tx_raw["TransactionID"].astype(str)

    id_raw = pd.read_csv(
        raw_path / "train_identity.csv", usecols=["TransactionID", "DeviceInfo"]
    )
    if id_raw["TransactionID"].duplicated().any():
        raise ValueError("Duplicate TransactionID in train_identity.csv")
    id_raw["_tid_str"] = id_raw["TransactionID"].astype(str)
    id_raw["has_identity_record"] = 1

    train_df["_tid_str"] = train_df["transaction_id"].astype(str)
    n_before = len(train_df)
    merged = train_df.merge(
        tx_raw.drop(columns=["TransactionID"]), on="_tid_str", how="left"
    ).merge(
        id_raw.drop(columns=["TransactionID"]), on="_tid_str", how="left"
    )
    if len(merged) != n_before:
        raise AssertionError(f"Join altered row count: {n_before} -> {len(merged)}")
    if not merged["transaction_id"].is_unique:
        raise AssertionError("Duplicate transaction_id after join")
    merged["has_identity_record"] = merged["has_identity_record"].fillna(0).astype(int)

    n_train = len(merged)
    cut_val = int(n_train * (1.0 - params["val_fraction"] - params["calibration_fraction"]))
    cut_cal = int(n_train * (1.0 - params["calibration_fraction"]))

    # Fit baseline categorical frequency encoder strictly on X_fit
    _, base_mapping = encode_categoricals(merged.iloc[:cut_val])
    entity_col = params.get("entity_column", "benchmark_entity_id")

    X_base, _ = build(
        merged,
        mapping=base_mapping,
        entity_column=entity_col,
        active_only=True,
    )

    fit_mask = np.zeros(n_train, dtype=bool)
    fit_mask[:cut_val] = True
    X_cand, cand_encoders = build_stage_3_4_1_candidate_columns(
        merged, fit_mask=fit_mask, entity_col=entity_col
    )

    X_all = pd.concat([X_base, X_cand], axis=1)
    y_all = merged["is_fraud"].to_numpy()

    X_cal_full = X_all.iloc[cut_cal:]
    y_cal_full = y_all[cut_cal:]
    cal_split = split_calibration_and_threshold(X_cal_full, y_cal_full, 2.0 / 3.0)

    return {
        "X_fit": X_all.iloc[:cut_val],
        "y_fit": y_all[:cut_val],
        "X_val": X_all.iloc[cut_val:cut_cal],
        "y_val": y_all[cut_val:cut_cal],
        "X_cal_fit": cal_split["X_cal_fit"],
        "y_cal_fit": cal_split["y_cal_fit"],
        "X_thresh": cal_split["X_thresh"],
        "y_thresh": cal_split["y_thresh"],
        "candidate_encoders": cand_encoders,
        "partition_timestamps": {
            "X_fit": (str(merged["ts"].iloc[0]), str(merged["ts"].iloc[cut_val - 1])),
            "X_val": (str(merged["ts"].iloc[cut_val]), str(merged["ts"].iloc[cut_cal - 1])),
            "X_cal_full": (str(merged["ts"].iloc[cut_cal]), str(merged["ts"].iloc[-1])),
        },
    }


def run_dev_ablation(
    exp_id: str,
    feature_set_name: str,
    feature_cols: list[str],
    dev_data: dict[str, Any],
    model_family: str,
    model_params: dict[str, Any],
    tracking_uri: str = ISOLATED_MLFLOW_URI,
    experiment_name: str = EXPERIMENT_NAME,
    artifacts_root: pathlib.Path = ARTIFACTS_ROOT,
    max_fpr: float = 0.01,
) -> dict[str, Any]:
    """Run one development-only ablation (LightGBM or XGBoost) without touching X_test."""
    if "X_test" in dev_data or "y_test" in dev_data:
        raise AssertionError("X_test must not be present in Stage 3.4.1 dev_data")

    X_fit = dev_data["X_fit"][feature_cols]
    y_fit = dev_data["y_fit"]
    X_val = dev_data["X_val"][feature_cols]
    y_val = dev_data["y_val"]
    X_cal_fit = dev_data["X_cal_fit"][feature_cols]
    y_cal_fit = dev_data["y_cal_fit"]
    X_thresh = dev_data["X_thresh"][feature_cols]
    y_thresh = dev_data["y_thresh"]

    manifest = feature_manifest(feature_set_name, feature_cols)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    t0 = time.perf_counter()
    if model_family == "lightgbm":
        model, val_raw = train_lightgbm(X_fit, y_fit, X_val, y_val, model_params)
        best_iter = int(getattr(model, "best_iteration_", 0) or model.booster_.num_trees())
        num_trees = int(model.booster_.num_trees())
        spw = float(model.get_params()["scale_pos_weight"])
    elif model_family == "xgboost":
        model, val_raw = train_xgboost(X_fit, y_fit, X_val, y_val, model_params)
        best_iter = int(getattr(model, "best_iteration", 0) or 0) + 1
        num_trees = best_iter
        spw = float(model.get_params()["scale_pos_weight"])
    else:
        raise ValueError(f"Unsupported model_family: {model_family}")
    train_duration_s = time.perf_counter() - t0

    val_pr_auc = float(average_precision_score(y_val, val_raw))
    val_roc_auc = float(roc_auc_score(y_val, val_raw))

    calibrator = Calibrator().fit(model.predict_proba(X_cal_fit)[:, 1], y_cal_fit)
    thresh_probs = calibrator.transform(model.predict_proba(X_thresh)[:, 1])
    frozen_thr = select_deployment_threshold(y_thresh, thresh_probs, max_fpr=max_fpr)
    thresh_eval = evaluate_frozen_threshold(y_thresh, thresh_probs, frozen_thr)
    thresh_preds = (thresh_probs >= frozen_thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_thresh, thresh_preds, labels=[0, 1]).ravel()

    summary = {
        "exp_id": exp_id,
        "feature_set": feature_set_name,
        "model_family": model_family,
        "manifest": manifest,
        "versions": {
            "python": sys.version.split()[0],
            "lightgbm": lgb.__version__,
            "xgboost": xgb.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "mlflow": mlflow.__version__,
        },
        "partitions": {
            "X_fit": len(X_fit),
            "X_fit_pos": int(y_fit.sum()),
            "X_val": len(X_val),
            "X_val_pos": int(y_val.sum()),
            "X_cal_fit": len(X_cal_fit),
            "X_cal_fit_pos": int(y_cal_fit.sum()),
            "X_thresh": len(X_thresh),
            "X_thresh_pos": int(y_thresh.sum()),
        },
        "training": {
            "train_duration_s": round(train_duration_s, 3),
            "best_iteration": best_iter,
            "num_trees": num_trees,
            "scale_pos_weight": spw,
        },
        "validation": {
            "val_pr_auc": val_pr_auc,
            "val_roc_auc": val_roc_auc,
        },
        "threshold_selection": {
            "frozen_threshold": float(frozen_thr),
            "thresh_recall": thresh_eval["recall"],
            "thresh_fpr": thresh_eval["fpr"],
            "thresh_precision": thresh_eval["precision"],
            "thresh_flag_rate": thresh_eval["flag_rate"],
            "thresh_pr_auc": float(average_precision_score(y_thresh, thresh_probs)),
            "thresh_roc_auc": float(roc_auc_score(y_thresh, thresh_probs)),
            "thresh_ece": float(expected_calibration_error(y_thresh, thresh_probs)),
            "thresh_brier": float(brier_score_loss(y_thresh, thresh_probs)),
            "thresh_cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
    }

    with mlflow.start_run(run_name=f"{exp_id}_{model_family}") as run:
        mlflow.log_params({
            "exp_id": exp_id,
            "feature_set": feature_set_name,
            "feature_count": len(feature_cols),
            "manifest_sha256": manifest["sha256"],
            "model_family": model_family,
            "scale_pos_weight": spw,
            "seed": model_params.get("seed", 42),
            "X_fit_rows": len(X_fit),
            "X_val_rows": len(X_val),
            "X_cal_fit_rows": len(X_cal_fit),
            "X_thresh_rows": len(X_thresh),
        })
        mlflow.log_metrics({
            "train_duration_s": summary["training"]["train_duration_s"],
            "best_iteration": best_iter,
            "num_trees": num_trees,
            "val_pr_auc": val_pr_auc,
            "val_roc_auc": val_roc_auc,
            "frozen_threshold": float(frozen_thr),
            "thresh_recall_at_1pct_fpr": thresh_eval["recall"],
            "thresh_fpr": thresh_eval["fpr"],
            "thresh_pr_auc": summary["threshold_selection"]["thresh_pr_auc"],
            "thresh_ece": summary["threshold_selection"]["thresh_ece"],
        })
        run_id = run.info.run_id
        summary["mlflow_run_id"] = run_id

    run_dir = artifacts_root / feature_set_name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, run_dir / "model.joblib")
    joblib.dump(calibrator, run_dir / "calibrator.joblib")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (run_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
