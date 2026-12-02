"""DVC stage: train champion and challenger, calibrate, evaluate, register.

python -m aegis_ml.training.train_fraud
Order matters and is not negotiable: split by time -> build features point-in-time
-> fit the frequency encoder on TRAIN only -> train -> fit the calibrator on a
held-out slice of TRAIN -> evaluate once on TEST. Any other order leaks.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any
import mlflow
import numpy as np
import pandas as pd
import yaml

from ..evaluation import rules_baseline
from ..evaluation.fairness import disparate_impact, group_rates
from ..evaluation.gates import check_gate
from ..evaluation.metrics import (
    amount_bands,
    best_threshold,
    cohort_slices,
    cost_curve,
    lift_over,
    pr_auc,
    recall_at_fpr,
)
from ..evaluation.reports import clean_for_json, line_chart, write_report
from ..features.prod_contract import (
    FEATURE_SCHEMA_VERSION,
    MVP_PROD_V2_CORE_FEATURES,
    TRAINING_MANIFEST,
    build_core_matrix,
    fit_channel_encoder,
    frequency_encoding_sha256,
    prod_feature_manifest,
)
from ..models.calibration import Calibrator, expected_calibration_error, reliability
from ..models.fraud_models import train_lightgbm, train_xgboost
from .matrix import (
    CATEGORICAL,
    build,
    encode_categoricals,
    feature_names,
    load_transactions,
)
from .splits import (
    check_no_time_leak,
    label_delay_mask,
    strict_maturity_mask,
    time_split,
    training_cutoff,
)

try:
    from .registry import register_candidate
except ImportError:
    register_candidate = None

OUT = pathlib.Path("artifacts/fraud")


def prepare(params: dict[str, Any], df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Prepare time-split and leak-checked training, validation, calibration, and test matrices."""
    if df is None:
        df = load_transactions()
    else:
        df = df.copy()

    val_fraction = float(params.get("val_fraction", 0.10))
    calibration_fraction = float(params.get("calibration_fraction", 0.15))

    if not np.isfinite(val_fraction) or not (0.0 < val_fraction < 1.0):
        raise ValueError(
            f"val_fraction must be a finite float in (0.0, 1.0), got {val_fraction}"
        )
    if not np.isfinite(calibration_fraction) or not (0.0 < calibration_fraction < 1.0):
        raise ValueError(
            f"calibration_fraction must be a finite float in (0.0, 1.0), got {calibration_fraction}"
        )
    if val_fraction + calibration_fraction >= 1.0:
        raise ValueError(
            f"Sum of val_fraction ({val_fraction}) and calibration_fraction ({calibration_fraction}) "
            f"must be strictly less than 1.0, got {val_fraction + calibration_fraction}"
        )

    if not df["ts"].is_monotonic_increasing:
        df = df.sort_values("ts").reset_index(drop=True)

    df["split"] = time_split(
        df["ts"],
        params["train_weeks"],
        params["test_weeks"],
        params["embargo_hours"],
    )
    # Derive training observation cutoff exclusively from training boundary and embargo,
    # never from the maximum timestamp in a dataframe containing test rows.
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
    # Policy A: Filter training to strict timestamp-mature transactions.
    # Immature training rows, embargo rows, and M4-reserved rows remain excluded.
    # Test rows are preserved for evaluation.
    df = (
        df[(df["split"] == "test") | ((df["split"] == "train") & mature_mask)]
        .sort_values("ts")
        .reset_index(drop=True)
    )
    train, test = df[df.split == "train"], df[df.split == "test"]
    problems = check_no_time_leak(train["ts"], test["ts"])
    if problems:
        raise AssertionError("time leakage: " + "; ".join(problems))

    if len(train) == 0:
        raise ValueError("Train split is empty")
    if len(test) == 0:
        raise ValueError("Test split is empty")

    n_train = len(train)
    cut_val = int(n_train * (1.0 - val_fraction - calibration_fraction))
    cut_cal = int(n_train * (1.0 - calibration_fraction))

    if cut_val <= 0 or (cut_cal - cut_val) <= 0 or (n_train - cut_cal) <= 0:
        raise ValueError(
            f"Insufficient training rows ({n_train}) for the requested fractions "
            f"(val_fraction={val_fraction}, calibration_fraction={calibration_fraction}). "
            f"Partition sizes: fit={cut_val}, val={cut_cal - cut_val}, cal={n_train - cut_cal}."
        )

    y_fit = train["is_fraud"].to_numpy()[:cut_val]
    y_val = train["is_fraud"].to_numpy()[cut_val:cut_cal]
    y_cal = train["is_fraud"].to_numpy()[cut_cal:]
    y_test = test["is_fraud"].to_numpy()

    # Class sufficiency validation across all training partitions
    unique_fit = set(y_fit)
    if len(unique_fit) < 2 or unique_fit != {0, 1}:
        raise ValueError(
            f"Fitting partition does not contain both classes (0 and 1); "
            f"found classes: {sorted(list(unique_fit))}. Binary classification cannot be trained."
        )

    unique_val = set(y_val)
    if len(unique_val) < 2 or unique_val != {0, 1}:
        raise ValueError(
            f"Validation partition does not contain both classes (0 and 1); "
            f"found classes: {sorted(list(unique_val))}. Early stopping with PR-AUC requires both positive and negative samples."
        )

    unique_cal = set(y_cal)
    if len(unique_cal) < 2 or unique_cal != {0, 1}:
        raise ValueError(
            f"Calibration partition does not contain both classes (0 and 1); "
            f"found classes: {sorted(list(unique_cal))}. Isotonic calibration requires both positive and negative samples."
        )

    # Fit frequency encoder exclusively on the fitting partition (first cut_val rows)
    train_fit = train.iloc[:cut_val]
    entity_col = params.get(
        "entity_column",
        "benchmark_entity_id" if "benchmark_entity_id" in df.columns else "account_id",
    )
    active_only = params.get("active_features_only", False)
    manifest_name = params.get("feature_manifest")

    combined = pd.concat([train, test]).sort_values("ts", kind="stable")
    if manifest_name == FEATURE_SCHEMA_VERSION:
        mapping = fit_channel_encoder(train_fit)
        X_combined, _ = build_core_matrix(
            combined,
            mapping=mapping,
            entity_column=entity_col,
        )
    else:
        _, mapping = encode_categoricals(train_fit)
        X_combined, _ = build(
            combined,
            mapping=mapping,
            entity_column=entity_col,
            active_only=active_only,
        )

    X_train = X_combined.loc[train.index]
    X_test = X_combined.loc[test.index]

    return {
        "df": df,
        "train": train,
        "test": test,
        "mapping": mapping,
        "X_fit": X_train.iloc[:cut_val],
        "y_fit": y_fit,
        "X_val": X_train.iloc[cut_val:cut_cal],
        "y_val": y_val,
        "X_cal": X_train.iloc[cut_cal:],
        "y_cal": y_cal,
        "X_test": X_test,
        "y_test": y_test,
    }


def evaluate(
    name: str,
    y_test: np.ndarray,
    probs: np.ndarray,
    test: pd.DataFrame,
    baseline_recall: float,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate calibrated predictions on test data across metrics and cost curve."""
    at_fpr = recall_at_fpr(y_test, probs, params["max_fpr"])
    curve = cost_curve(
        y_test,
        probs,
        test["amount"].to_numpy(),
        params["review_cost"],
        params["friction_cost"],
    )
    return {
        "model": name,
        "recall_at_1pct_fpr": at_fpr["recall"],
        "threshold_at_1pct_fpr": at_fpr["threshold"],
        "pr_auc": pr_auc(y_test, probs),
        "lift_over_rules": lift_over(baseline_recall, at_fpr["recall"]),
        "ece": expected_calibration_error(y_test, probs),
        "cost_optimal": best_threshold(curve),
        "cost_curve": curve,
    }


def main(argv: list[str] | None = None) -> int:
    """Run end-to-end training, calibration, evaluation, reporting, and gating."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--manifest", choices=["default", FEATURE_SCHEMA_VERSION], default="default")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    params = yaml.safe_load(open(a.params))["fraud"]
    if a.manifest == FEATURE_SCHEMA_VERSION:
        params["feature_manifest"] = FEATURE_SCHEMA_VERSION
        out_dir = pathlib.Path(a.out_dir) if a.out_dir else (OUT / TRAINING_MANIFEST)
    else:
        out_dir = pathlib.Path(a.out_dir) if a.out_dir else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    d = prepare(params)
    test, y_test = d["test"], d["y_test"]
    cols_to_add = [c for c in d["X_test"].columns if c not in test.columns]
    enriched_test = pd.concat([test, d["X_test"][cols_to_add]], axis=1)
    base_scores = rules_baseline.score(enriched_test)
    base = recall_at_fpr(y_test, base_scores, params["max_fpr"])

    active_only = params.get("active_features_only", False)
    if a.manifest == FEATURE_SCHEMA_VERSION:
        manifest_meta = prod_feature_manifest()
        f_names = list(MVP_PROD_V2_CORE_FEATURES)
        freq_sha = frequency_encoding_sha256(d["mapping"])
        reg_metadata: dict[str, Any] = {
            "feature_schema_version": manifest_meta["feature_schema_version"],
            "training_manifest": manifest_meta["training_manifest"],
            "manifest_sha256": manifest_meta["manifest_sha256"],
            "frequency_encoding_sha256": freq_sha,
            "dataset_path": "data/processed/ieee_transactions.parquet",
        }
    else:
        f_names = feature_names(active_only=active_only)
        reg_metadata = {}

    with mlflow.start_run(run_name="fraud-champion-challenger") as run:
        mlflow.log_params({
            **{k: v for k, v in params.items() if not isinstance(v, dict)},
            "features": len(f_names),
            "train_rows": len(d["X_fit"]),
            "val_rows": len(d["X_val"]),
            "cal_rows": len(d["X_cal"]),
            "test_rows": len(d["X_test"]),
            "test_fraud_rate": float(y_test.mean()),
        })
        mlflow.log_metric("rules_baseline_recall", base["recall"])
        results, models, calibrated = {}, {}, {}
        for name, fn, key in (
            ("xgboost", train_xgboost, "xgboost"),
            ("lightgbm", train_lightgbm, "lightgbm"),
        ):
            model, _ = fn(d["X_fit"], d["y_fit"], d["X_val"], d["y_val"], params[key])
            cal = Calibrator().fit(model.predict_proba(d["X_cal"])[:, 1], d["y_cal"])
            probs = cal.transform(model.predict_proba(d["X_test"])[:, 1])
            models[name], calibrated[name] = model, cal
            results[name] = evaluate(name, y_test, probs, test, base["recall"], params)
            results[name]["_probs"] = probs
            mlflow.log_metrics({
                f"{name}_{k}": v
                for k, v in results[name].items()
                if isinstance(v, float)
            })

        champion = max(results, key=lambda n: results[n]["recall_at_1pct_fpr"])
        test_probs = {n: results[n]["_probs"] for n in ("xgboost", "lightgbm")}
        r = results[champion]
        probs = r.pop("_probs")
        results[[n for n in results if n != champion][0]].pop("_probs", None)
        mlflow.set_tag("champion", champion)
        mlflow.log_metrics({k: v for k, v in r.items() if isinstance(v, float)})

        flags = probs >= r["threshold_at_1pct_fpr"]
        cohorts = {
            **amount_bands(test["amount"]),
            **{
                f"channel_{c}": (test["channel"] == c).to_numpy()
                for c in test["channel"].unique()[:4]
            },
        }
        slices = cohort_slices(y_test, probs, cohorts, params["max_fpr"])
        rates = group_rates(y_test, flags, cohorts)
        di = disparate_impact(rates)

        gates = [
            check_gate("recall_at_1pct_fpr", r["recall_at_1pct_fpr"]),
            check_gate("lift_over_rules", r["lift_over_rules"]),
            check_gate("pr_auc", r["pr_auc"]),
            check_gate("ece", r["ece"]),
        ]
        gate_rows = [(detail.split("=")[0], ok, detail) for ok, detail in gates]
        report = write_report(
            "reports/m3_fraud.html",
            "AegisFlow M3 - fraud model evaluation",
            [
                {
                    "heading": f"Champion: {champion}",
                    "metrics": {
                        k: v
                        for k, v in r.items()
                        if isinstance(v, (int, float, str))
                    },
                    "note": (
                        "Accuracy is deliberately absent. At a 3.5% fraud rate, "
                        "approving everything scores 96.5%."
                    ),
                },
                {"heading": "Rules baseline (what we must beat)", "metrics": base},
                {
                    "heading": "Calibration",
                    "rows": reliability(y_test, probs),
                    "svg": line_chart(
                        {
                            "predicted = observed": [(0, 0), (1, 1)],
                            "observed": [
                                (x["predicted"], x["observed"])
                                for x in reliability(y_test, probs)
                            ],
                        },
                        (0, 1),
                        (0, 1),
                        "predicted probability",
                        "observed fraud rate",
                    ),
                },
                {
                    "heading": "Cost curve",
                    "metrics": r["cost_optimal"],
                    "svg": line_chart(
                        {
                            "total cost": [
                                (c["flag_rate"], c["total_cost"])
                                for c in r["cost_curve"]
                            ]
                        },
                        (0, 1),
                        (0, max(c["total_cost"] for c in r["cost_curve"])),
                        "flag rate",
                        "expected cost",
                    ),
                    "note": (
                        "The cost-optimal threshold is what M4's threshold API is "
                        "seeded with; it is almost never 0.5."
                    ),
                },
                {
                    "heading": "Cohort slices (recall at 1% FPR)",
                    "rows": [
                        {
                            "cohort": k,
                            **{
                                kk: vv
                                for kk, vv in v.items()
                                if kk in ("n", "recall", "fpr")
                            },
                        }
                        for k, v in slices.items()
                    ],
                },
                {
                    "heading": "Disparate-impact screen",
                    "metrics": di,
                    "note": (
                        "A gap that tracks the cohort fraud rate is expected. An "
                        "unexplained gap goes in the model card, not in a silent fix."
                    ),
                },
            ],
            gates=gate_rows,
            out_json="reports/m3_fraud.json",
        )
        mlflow.log_artifact(report)
        payload = {
            "champion": champion,
            "feature_names": f_names,
            "categorical": ["channel"] if a.manifest == FEATURE_SCHEMA_VERSION else CATEGORICAL,
            "frequency_encoding": d["mapping"],
            **reg_metadata,
            "results": {
                n: {k: v for k, v in res.items() if k != "cost_curve"}
                for n, res in results.items()
            },
            "baseline": base,
            "disparate_impact": di,
        }
        cleaned_payload = clean_for_json(payload)
        (out_dir / "metrics.json").write_text(json.dumps(cleaned_payload, indent=2))
        mlflow.log_dict(cleaned_payload, "model_meta.json")

        # Stage 3 Section 10: Retain diagnostic candidate models and outputs before gate evaluation
        import joblib
        joblib.dump(models["xgboost"], out_dir / "xgboost_model.joblib")
        joblib.dump(calibrated["xgboost"], out_dir / "xgboost_calibrator.joblib")
        joblib.dump(models["lightgbm"], out_dir / "lightgbm_model.joblib")
        joblib.dump(calibrated["lightgbm"], out_dir / "lightgbm_calibrator.joblib")
        np.save(out_dir / "probs_xgboost.npy", test_probs["xgboost"])
        np.save(out_dir / "probs_lightgbm.npy", test_probs["lightgbm"])
        np.save(out_dir / "y_test.npy", y_test)
        (out_dir / "feature_names.json").write_text(json.dumps(f_names, indent=2))

        try:
            mlflow.sklearn.log_model(models["xgboost"], artifact_path="candidates/xgboost")
            mlflow.sklearn.log_model(calibrated["xgboost"].iso, artifact_path="candidates/xgboost_calibrator")
            mlflow.sklearn.log_model(models["lightgbm"], artifact_path="candidates/lightgbm")
            mlflow.sklearn.log_model(calibrated["lightgbm"].iso, artifact_path="candidates/lightgbm_calibrator")
        except Exception:
            pass

        failed = [detail for ok, detail in gates if not ok]
        if failed:
            print("GATE FAILED: " + "; ".join(failed))
            return 1

        if register_candidate is not None:
            print(
                register_candidate(
                    run.info.run_id,
                    models[champion],
                    calibrated[champion],
                    f_names,
                    r,
                    frequency_encoding=d["mapping"],
                    metadata=reg_metadata or None,
                ).reason
            )
        else:
            print("Step 3.11 candidate registration deferred (registry module not yet implemented).")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
