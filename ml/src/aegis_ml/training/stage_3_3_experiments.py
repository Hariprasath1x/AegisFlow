"""AegisFlow M3 Stage 3.3: Controlled LightGBM Experiments & Leakage-Safe Thresholding.

Runs sequential, isolated LightGBM experiments against the immutable Policy A / Design B
split, using a chronological 2/3 - 1/3 subdivision of X_cal into X_cal_fit (isotonic
calibration fitting) and X_thresh (operating-threshold selection at <= 1% FPR).
Never touches X_test during candidate training, calibration, thresholding, or selection.
"""
from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from ..evaluation.gates import check_gate
from ..evaluation.metrics import (
    evaluate_frozen_threshold,
    lift_over,
    recall_at_fpr,
    select_deployment_threshold,
)
from ..models.calibration import Calibrator, expected_calibration_error
from ..models.fraud_models import pos_weight, train_lightgbm

ISOLATED_MLFLOW_URI = (
    "sqlite:////Users/hariprasathc/Projects/aegisflow/.mlflow_isolated/mlflow.db"
)
EXPERIMENT_NAME = "aegisflow-m3-stage-3-3"
STAGE_3_3_ARTIFACTS_DIR = pathlib.Path("artifacts/fraud/stage_3_3")


def split_calibration_and_threshold(
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    cal_fit_fraction: float = 2.0 / 3.0,
) -> dict[str, Any]:
    """Chronologically subdivide X_cal into calibration-fitting and threshold-selection sets.

    Preserves temporal ordering without modifying X_fit, X_val, or X_test.
    """
    if not (0.0 < cal_fit_fraction < 1.0):
        raise ValueError(f"cal_fit_fraction must be in (0, 1), got {cal_fit_fraction}")
    if len(X_cal) != len(y_cal):
        raise ValueError(f"Length mismatch: X_cal ({len(X_cal)}) != y_cal ({len(y_cal)})")

    n_cal = len(X_cal)
    cut = int(n_cal * cal_fit_fraction)
    if cut <= 0 or (n_cal - cut) <= 0:
        raise ValueError(f"Insufficient calibration rows ({n_cal}) for split")

    X_cal_fit = X_cal.iloc[:cut]
    y_cal_fit = np.asarray(y_cal[:cut])
    X_thresh = X_cal.iloc[cut:]
    y_thresh = np.asarray(y_cal[cut:])

    if len(set(y_cal_fit)) < 2 or len(set(y_thresh)) < 2:
        raise ValueError(
            "Both X_cal_fit and X_thresh must contain both classes (0 and 1)"
        )
    if not set(X_cal_fit.index).isdisjoint(set(X_thresh.index)):
        raise AssertionError("X_cal_fit and X_thresh indices must be disjoint")

    return {
        "X_cal_fit": X_cal_fit,
        "y_cal_fit": y_cal_fit,
        "X_thresh": X_thresh,
        "y_thresh": y_thresh,
    }


def _confusion_dict(y_true: np.ndarray, preds: np.ndarray) -> dict[str, int]:
    """Return TP/FP/TN/FN dictionary from binary arrays."""
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def run_single_experiment(
    exp_id: str,
    lgb_params: dict[str, Any],
    prepared: dict[str, Any],
    cal_split: dict[str, Any],
    artifact_subdir: pathlib.Path,
    tracking_uri: str = ISOLATED_MLFLOW_URI,
    experiment_name: str = EXPERIMENT_NAME,
    max_fpr: float = 0.01,
) -> dict[str, Any]:
    """Execute one controlled LightGBM experiment using development partitions only."""
    artifact_subdir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    X_fit, y_fit = prepared["X_fit"], prepared["y_fit"]
    X_val, y_val = prepared["X_val"], prepared["y_val"]
    X_cal_fit, y_cal_fit = cal_split["X_cal_fit"], cal_split["y_cal_fit"]
    X_thresh, y_thresh = cal_split["X_thresh"], cal_split["y_thresh"]

    effective_spw = lgb_params.get("scale_pos_weight")
    if effective_spw is None:
        effective_spw = pos_weight(y_fit)

    t0 = time.perf_counter()
    model, val_raw = train_lightgbm(X_fit, y_fit, X_val, y_val, lgb_params)
    train_duration_s = time.perf_counter() - t0

    best_iter = int(getattr(model, "best_iteration_", 0) or model.booster_.num_trees())
    num_trees = int(model.booster_.num_trees())
    eval_history = getattr(model, "evals_result_", {}).get("valid_0", {})

    val_pr_auc = float(average_precision_score(y_val, val_raw))
    val_roc_auc = float(roc_auc_score(y_val, val_raw))

    # Fit isotonic calibration strictly on X_cal_fit
    calibrator = Calibrator().fit(model.predict_proba(X_cal_fit)[:, 1], y_cal_fit)

    # Select operating threshold strictly on calibrated X_thresh predictions
    thresh_probs = calibrator.transform(model.predict_proba(X_thresh)[:, 1])
    frozen_threshold = select_deployment_threshold(y_thresh, thresh_probs, max_fpr=max_fpr)
    thresh_eval = evaluate_frozen_threshold(y_thresh, thresh_probs, frozen_threshold)
    thresh_preds = (thresh_probs >= frozen_threshold).astype(int)

    summary = {
        "exp_id": exp_id,
        "params": {
            **lgb_params,
            "effective_scale_pos_weight": float(effective_spw),
        },
        "partitions": {
            "X_fit": len(X_fit),
            "X_val": len(X_val),
            "X_cal_fit": len(X_cal_fit),
            "X_thresh": len(X_thresh),
        },
        "training": {
            "train_duration_s": round(train_duration_s, 3),
            "best_iteration": best_iter,
            "num_trees": num_trees,
            "best_val_ap_lgb": float(
                model.best_score_.get("valid_0", {}).get("average_precision", val_pr_auc)
            ),
            "best_val_logloss_lgb": float(
                model.best_score_.get("valid_0", {}).get("binary_logloss", 0.0)
            ),
        },
        "validation": {
            "val_pr_auc": val_pr_auc,
            "val_roc_auc": val_roc_auc,
        },
        "threshold_selection": {
            "frozen_threshold": float(frozen_threshold),
            "thresh_recall": thresh_eval["recall"],
            "thresh_fpr": thresh_eval["fpr"],
            "thresh_precision": thresh_eval["precision"],
            "thresh_flag_rate": thresh_eval["flag_rate"],
            "thresh_pr_auc": float(average_precision_score(y_thresh, thresh_probs)),
            "thresh_roc_auc": float(roc_auc_score(y_thresh, thresh_probs)),
            "thresh_ece": float(expected_calibration_error(y_thresh, thresh_probs)),
            "thresh_brier": float(brier_score_loss(y_thresh, thresh_probs)),
            "thresh_cm": _confusion_dict(y_thresh, thresh_preds),
        },
    }

    with mlflow.start_run(run_name=exp_id) as run:
        mlflow.log_params({
            "exp_id": exp_id,
            "num_leaves": lgb_params.get("num_leaves", 63),
            "min_child_samples": lgb_params.get("min_child_samples", 50),
            "scale_pos_weight": float(effective_spw),
            "learning_rate": lgb_params.get("learning_rate", 0.05),
            "n_estimators": lgb_params.get("n_estimators", 800),
            "subsample": lgb_params.get("subsample", 0.8),
            "colsample_bytree": lgb_params.get("colsample_bytree", 0.8),
            "early_stopping_rounds": lgb_params.get("early_stopping_rounds", 60),
            "seed": lgb_params.get("seed", 42),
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
            "frozen_threshold": float(frozen_threshold),
            "thresh_recall_at_1pct_fpr": thresh_eval["recall"],
            "thresh_fpr": thresh_eval["fpr"],
            "thresh_precision": thresh_eval["precision"],
            "thresh_pr_auc": summary["threshold_selection"]["thresh_pr_auc"],
            "thresh_ece": summary["threshold_selection"]["thresh_ece"],
            "thresh_brier": summary["threshold_selection"]["thresh_brier"],
        })
        summary["mlflow_run_id"] = run.info.run_id

    joblib.dump(model, artifact_subdir / "model.joblib")
    joblib.dump(calibrator, artifact_subdir / "calibrator.joblib")
    (artifact_subdir / "dev_summary.json").write_text(json.dumps(summary, indent=2))
    (artifact_subdir / "eval_history.json").write_text(json.dumps(eval_history, indent=2))
    return summary


def select_best_candidate(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Select best LightGBM candidate strictly using development metrics (never X_test).

    Primary criterion: X_val PR-AUC (generalization ranking); tie-breaker: X_thresh recall.
    """
    if not summaries:
        raise ValueError("summaries must not be empty")
    return max(
        summaries,
        key=lambda s: (
            s["validation"]["val_pr_auc"],
            s["threshold_selection"]["thresh_recall"],
        ),
    )


def evaluate_frozen_candidate_on_test(
    exp_summary: dict[str, Any],
    artifact_subdir: pathlib.Path,
    prepared: dict[str, Any],
    rules_baseline_recall: float,
    max_fpr: float = 0.01,
) -> dict[str, Any]:
    """Evaluate a frozen (model, calibrator, threshold) candidate once on X_test."""
    model = joblib.load(artifact_subdir / "model.joblib")
    calibrator = joblib.load(artifact_subdir / "calibrator.joblib")
    frozen_threshold = float(exp_summary["threshold_selection"]["frozen_threshold"])

    X_test, y_test = prepared["X_test"], prepared["y_test"]
    test_df = prepared["test"]
    amounts = test_df["amount"].to_numpy()

    probs_test = calibrator.transform(model.predict_proba(X_test)[:, 1])

    # 1. Threshold-free test metrics
    test_pr_auc = float(average_precision_score(y_test, probs_test))
    test_roc_auc = float(roc_auc_score(y_test, probs_test))
    test_ece = float(expected_calibration_error(y_test, probs_test))
    test_brier = float(brier_score_loss(y_test, probs_test))

    # 2. Frozen-threshold test metrics (deployment methodology)
    frozen_eval = evaluate_frozen_threshold(y_test, probs_test, frozen_threshold)
    frozen_preds = (probs_test >= frozen_threshold).astype(int)
    frozen_lift = lift_over(rules_baseline_recall, frozen_eval["recall"])

    total_fraud_dollars = float(amounts[y_test == 1].sum())
    caught_fraud_dollars = float(amounts[(y_test == 1) & (frozen_preds == 1)].sum())
    missed_fraud_dollars = total_fraud_dollars - caught_fraud_dollars

    # 3. Retrospective test-derived 1% FPR diagnostic (for historical comparison only)
    retro = recall_at_fpr(y_test, probs_test, max_fpr=max_fpr)
    retro_lift = lift_over(rules_baseline_recall, retro["recall"])

    gates = [
        check_gate("recall_at_1pct_fpr", frozen_eval["recall"]),
        check_gate("lift_over_rules", frozen_lift),
        check_gate("pr_auc", test_pr_auc),
        check_gate("ece", test_ece),
    ]

    return {
        "exp_id": exp_summary["exp_id"],
        "threshold_free": {
            "pr_auc": test_pr_auc,
            "roc_auc": test_roc_auc,
            "ece": test_ece,
            "brier": test_brier,
        },
        "frozen_operating_point": {
            **frozen_eval,
            "lift_over_rules": frozen_lift,
            "confusion_matrix": _confusion_dict(y_test, frozen_preds),
            "total_fraud_dollars": total_fraud_dollars,
            "caught_fraud_dollars": caught_fraud_dollars,
            "missed_fraud_dollars": missed_fraud_dollars,
            "fraud_dollar_capture_rate": (
                caught_fraud_dollars / total_fraud_dollars if total_fraud_dollars > 0 else 0.0
            ),
        },
        "retrospective_diagnostic": {
            **retro,
            "lift_over_rules": retro_lift,
        },
        "gates": [{"gate": msg.split("=")[0], "pass": ok, "detail": msg} for ok, msg in gates],
    }
