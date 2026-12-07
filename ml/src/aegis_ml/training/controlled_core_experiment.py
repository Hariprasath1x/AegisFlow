"""Isolated Four-Stage Controlled Core-Only Experiment Runner (Tasks 2B, 3A, 4, 5).

Strictly implements:
- `mvp_prod_v2_core` (`23` ordered features, `core_train`) with zero B2/extended features.
- Exact Task 2B UTC boundaries for Stages A, B, C, and D (`>= 31d` inter-stage gaps).
- Chronological prefix feature construction (`[ts_min, Stage D end]`) so gap-period
  transactions preserve historical state without leaking into supervised stages.
- Single predeclared fixed model configuration on Stage A (no early stopping, no tuning).
- Stage B calibration, Stage C threshold selection, and one-time Stage D evaluation guard.
- Isolated atomic artifact persistence with full provenance and zero MLflow alias mutation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
from typing import Any, Callable, Literal, Mapping
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aegis_ml.evaluation import rules_baseline
from aegis_ml.evaluation.gates import check_gate
from aegis_ml.evaluation.metrics import (
    evaluate_frozen_threshold,
    lift_over,
    pr_auc,
    recall_at_fpr,
    select_deployment_threshold,
)
from aegis_ml.features.prod_contract import (
    B2_FEATURES,
    FEATURE_SCHEMA_VERSION,
    MVP_PROD_V2_CORE_FEATURES,
    build_core_matrix,
    fit_channel_encoder,
    frequency_encoding_sha256,
    get_prod_manifest,
)
from aegis_ml.models.calibration import Calibrator, expected_calibration_error
from aegis_ml.models.fraud_models import _validate_binary_labels, pos_weight
from aegis_ml.training.matrix import load_transactions


@dataclass(frozen=True)
class StageBoundary:
    """Exact inclusive UTC timestamp bounds and expected counts for one stage."""

    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    expected_rows: int | None = None
    expected_positives: int | None = None


TASK_2B_STAGE_BOUNDARIES: dict[str, StageBoundary] = {
    "A": StageBoundary(
        name="A",
        start=pd.Timestamp("2017-12-02 00:00:00+00:00"),
        end=pd.Timestamp("2017-12-20 23:59:51+00:00"),
        expected_rows=80_334,
        expected_positives=2_139,
    ),
    "B": StageBoundary(
        name="B",
        start=pd.Timestamp("2018-01-21 00:00:18+00:00"),
        end=pd.Timestamp("2018-01-27 23:59:29+00:00"),
        expected_rows=19_699,
        expected_positives=796,
    ),
    "C": StageBoundary(
        name="C",
        start=pd.Timestamp("2018-02-28 00:00:03+00:00"),
        end=pd.Timestamp("2018-03-09 23:59:48+00:00"),
        expected_rows=38_015,
        expected_positives=1_310,
    ),
    "D": StageBoundary(
        name="D",
        start=pd.Timestamp("2018-04-14 00:01:09+00:00"),
        end=pd.Timestamp("2018-04-27 23:59:46+00:00"),
        expected_rows=37_121,
        expected_positives=1_250,
    ),
}

DEFAULT_ARTIFACT_ROOT = Path("artifacts/fraud/controlled_core_experiments")
MIN_INTERSTAGE_GAP = pd.Timedelta(days=31)  # 30d label maturity + 24h feature embargo
APPROVED_DATASET_SHA256 = "02d5014856934cec6be9f39f236dfeba2cd9a6a77e74e02c61af8b141b3a7aee"
APPROVED_CORE_MANIFEST_SHA256 = "5acc481ef96e48cec1b342cbc4fa1329cfcf3e968a65613acaf85e268a11b490"

DEFAULT_FIXED_HYPERPARAMETERS: dict[str, dict[str, Any]] = {
    "xgboost": {
        "max_depth": 8,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 20,
        "reg_lambda": 5.0,
        "reg_alpha": 1.0,
        "scale_pos_weight": 1.0,
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "early_stopping_rounds": None,
        "n_jobs": 4,
    },
    "lightgbm": {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "reg_alpha": 1.0,
        "scale_pos_weight": 1.0,
        "early_stopping_rounds": None,
        "n_jobs": 4,
        "verbose": -1,
    },
}


@dataclass(frozen=True)
class ControlledExperimentConfig:
    """Predeclared, immutable configuration for one controlled 4-stage core experiment."""

    experiment_id: str
    model_family: Literal["xgboost", "lightgbm"]
    n_estimators: int
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    max_fpr: float = 0.01
    entity_column: str = "benchmark_entity_id"
    dataset_path: str = "data/processed/ieee_transactions.parquet"
    artifact_root: str = str(DEFAULT_ARTIFACT_ROOT)
    enforce_expected_counts: bool = True
    enforce_dataset_sha256: bool = True
    expected_dataset_sha256: str = APPROVED_DATASET_SHA256
    expected_manifest_sha256: str = APPROVED_CORE_MANIFEST_SHA256
    stage_boundaries: dict[str, StageBoundary] = field(
        default_factory=lambda: dict(TASK_2B_STAGE_BOUNDARIES)
    )

    def __post_init__(self) -> None:
        if not self.experiment_id or "/" in self.experiment_id or "\\" in self.experiment_id:
            raise ValueError(f"Invalid experiment_id: {self.experiment_id!r}")
        if self.model_family not in ("xgboost", "lightgbm"):
            raise ValueError(f"Unsupported model_family: {self.model_family!r}")
        if self.n_estimators <= 0:
            raise ValueError(f"n_estimators must be positive, got {self.n_estimators}")
        if "early_stopping_rounds" in self.hyperparameters and self.hyperparameters["early_stopping_rounds"] is not None:
            raise ValueError("Early stopping is prohibited in the controlled 4-stage experiment")
        if not (0.0 < self.max_fpr < 1.0):
            raise ValueError(f"max_fpr must be in (0, 1), got {self.max_fpr}")
        if set(self.stage_boundaries.keys()) != {"A", "B", "C", "D"}:
            raise ValueError("stage_boundaries must define exact keys A, B, C, D")

    def resolved_hyperparameters(self) -> dict[str, Any]:
        """Return complete explicit hyperparameters with zero mutable library defaults."""
        merged = dict(DEFAULT_FIXED_HYPERPARAMETERS[self.model_family])
        merged.update(self.hyperparameters)
        merged["early_stopping_rounds"] = None
        return merged

    def config_sha256(self) -> str:
        """Compute deterministic SHA-256 of the complete predeclared experiment configuration."""
        payload = {
            "model_family": self.model_family,
            "n_estimators": self.n_estimators,
            "seed": self.seed,
            "max_fpr": self.max_fpr,
            "hyperparameters": self.resolved_hyperparameters(),
            "expected_dataset_sha256": self.expected_dataset_sha256,
            "expected_manifest_sha256": self.expected_manifest_sha256,
            "stage_boundaries": {
                k: {"start": str(v.start), "end": str(v.end)}
                for k, v in sorted(self.stage_boundaries.items())
            },
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PreparedFourStageData:
    """Validated, chronologically constructed 23-feature partitions for Stages A, B, C, D."""

    X_A: pd.DataFrame
    y_A: np.ndarray
    X_B: pd.DataFrame
    y_B: np.ndarray
    X_C: pd.DataFrame
    y_C: np.ndarray
    X_D: pd.DataFrame
    y_D: np.ndarray
    df_D: pd.DataFrame
    channel_mapping: dict[str, dict[str, float]]
    stage_stats: dict[str, dict[str, Any]]
    boundary_gaps_days: dict[str, float]
    manifest: dict[str, Any]
    dataset_sha256: str


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_stage_boundaries(boundaries: Mapping[str, StageBoundary]) -> None:
    order = ("A", "B", "C", "D")
    for key in order:
        b = boundaries[key]
        if b.start.tzinfo is None or b.end.tzinfo is None:
            raise ValueError(f"Stage {key} boundaries must be timezone-aware UTC timestamps")
        if b.start >= b.end:
            raise ValueError(f"Stage {key} start ({b.start}) must be strictly before end ({b.end})")
    for prev_k, next_k in zip(order[:-1], order[1:]):
        gap = boundaries[next_k].start - boundaries[prev_k].end
        if gap < MIN_INTERSTAGE_GAP:
            raise ValueError(
                f"Stage {prev_k} -> {next_k} gap ({gap}) is less than required {MIN_INTERSTAGE_GAP}"
            )


def load_and_validate_source_data(
    dataset_path: str | Path,
    *,
    df_override: pd.DataFrame | None = None,
    expected_sha256: str | None = APPROVED_DATASET_SHA256,
    enforce_sha256: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Load source transactions, validate UTC timestamps/uniqueness/SHA-256."""
    if df_override is not None:
        df = df_override.copy()
        ds_sha = hashlib.sha256(
            pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
        ).hexdigest()
        if enforce_sha256 and expected_sha256 and ds_sha != expected_sha256:
            raise ValueError(
                f"Dataset SHA-256 mismatch: got {ds_sha}, expected {expected_sha256}"
            )
    else:
        p = Path(dataset_path)
        if not p.is_file():
            raise FileNotFoundError(f"Dataset not found: {p}")
        ds_sha = compute_file_sha256(p)
        if enforce_sha256 and expected_sha256 and ds_sha != expected_sha256:
            raise ValueError(
                f"Dataset SHA-256 mismatch for {p}: got {ds_sha}, expected {expected_sha256}"
            )
        df = load_transactions(p) if "path" in load_transactions.__code__.co_varnames else pd.read_parquet(p)

    if "ts" not in df.columns:
        raise KeyError("Dataset missing required 'ts' column")
    if df["ts"].isna().any():
        raise ValueError("Dataset contains missing timestamps (NaT)")

    ts_parsed = pd.to_datetime(df["ts"], utc=False)
    if getattr(ts_parsed.dt, "tz", None) is None:
        raise ValueError("Dataset 'ts' column must be timezone-aware UTC")
    df["ts"] = ts_parsed.dt.tz_convert("UTC")

    id_col = "transaction_id" if "transaction_id" in df.columns else ("id" if "id" in df.columns else None)
    if id_col is not None and df[id_col].duplicated().any():
        raise ValueError(f"Dataset contains duplicate {id_col} values")

    if not df["ts"].is_monotonic_increasing:
        sort_cols = ["ts", id_col] if id_col else ["ts"]
        df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return df, ds_sha


def prepare_four_stage_core_data(
    df: pd.DataFrame,
    config: ControlledExperimentConfig,
    *,
    dataset_sha256: str = "",
) -> PreparedFourStageData:
    """Construct chronological 23-feature core matrices over [ts_min, Stage D end] and slice A/B/C/D."""
    _validate_stage_boundaries(config.stage_boundaries)
    boundaries = config.stage_boundaries
    manifest = get_prod_manifest(FEATURE_SCHEMA_VERSION)
    if manifest["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ValueError(f"Unexpected manifest schema version: {manifest['feature_schema_version']!r}")
    if manifest["manifest_sha256"] != config.expected_manifest_sha256:
        raise ValueError(
            f"Manifest SHA-256 mismatch: got {manifest['manifest_sha256']}, "
            f"expected {config.expected_manifest_sha256}"
        )
    if config.enforce_dataset_sha256 and dataset_sha256 != config.expected_dataset_sha256:
        raise ValueError(
            f"Dataset SHA-256 mismatch: got {dataset_sha256!r}, expected {config.expected_dataset_sha256!r}"
        )
    core_cols = list(MVP_PROD_V2_CORE_FEATURES)

    ts = df["ts"]
    prefix_mask = ts <= boundaries["D"].end
    prefix_df = df.loc[prefix_mask].copy()
    if len(prefix_df) == 0:
        raise ValueError("No rows found up to Stage D end boundary")

    stage_masks: dict[str, pd.Series] = {}
    for k in ("A", "B", "C", "D"):
        b = boundaries[k]
        stage_masks[k] = (prefix_df["ts"] >= b.start) & (prefix_df["ts"] <= b.end)

    # Verify strict pairwise disjointness
    total_assigned = sum(stage_masks[k].astype(int) for k in ("A", "B", "C", "D"))
    if (total_assigned > 1).any():
        raise ValueError("Overlapping Stage A/B/C/D partition assignments detected")

    stage_a_df = prefix_df.loc[stage_masks["A"]]
    if len(stage_a_df) == 0:
        raise ValueError("Stage A partition is empty")

    # Fit channel encoder exclusively on Stage A rows
    channel_mapping = fit_channel_encoder(stage_a_df)

    # Build chronological core features across the FULL prefix (preserving gap-period history)
    entity_col = config.entity_column if config.entity_column in prefix_df.columns else "account_id"
    X_prefix, _ = build_core_matrix(
        prefix_df,
        mapping=channel_mapping,
        entity_column=entity_col,
        manifest_name=FEATURE_SCHEMA_VERSION,
    )
    if list(X_prefix.columns) != core_cols:
        raise ValueError("Core feature matrix column order mismatch")
    for b2_col in B2_FEATURES:
        if b2_col in X_prefix.columns:
            raise ValueError(f"Extended/B2 feature {b2_col!r} must not appear in core matrix")
    for col in core_cols:
        if X_prefix[col].dtype != np.float64:
            raise ValueError(f"Core feature {col!r} dtype {X_prefix[col].dtype} != expected float64")

    stage_stats: dict[str, dict[str, Any]] = {}
    partitions_X: dict[str, pd.DataFrame] = {}
    partitions_y: dict[str, np.ndarray] = {}
    for k in ("A", "B", "C", "D"):
        m = stage_masks[k]
        sub_df = prefix_df.loc[m]
        Xk = X_prefix.loc[m].copy()
        yk = _validate_binary_labels(sub_df["is_fraud"].to_numpy(), f"y_{k}")
        if config.enforce_expected_counts:
            b = boundaries[k]
            if b.expected_rows is not None and len(Xk) != b.expected_rows:
                raise ValueError(f"Stage {k} row count {len(Xk)} != expected {b.expected_rows}")
            if b.expected_positives is not None and int(yk.sum()) != b.expected_positives:
                raise ValueError(
                    f"Stage {k} positive count {int(yk.sum())} != expected {b.expected_positives}"
                )
        partitions_X[k] = Xk
        partitions_y[k] = yk
        stage_stats[k] = {
            "rows": int(len(Xk)),
            "positives": int(yk.sum()),
            "negatives": int((yk == 0).sum()),
            "prevalence": float(yk.mean()) if len(yk) else 0.0,
            "min_ts": str(sub_df["ts"].min()),
            "max_ts": str(sub_df["ts"].max()),
        }

    boundary_gaps = {
        f"{p}->{nx}": float((boundaries[nx].start - boundaries[p].end).total_seconds() / 86400.0)
        for p, nx in (("A", "B"), ("B", "C"), ("C", "D"))
    }
    return PreparedFourStageData(
        X_A=partitions_X["A"],
        y_A=partitions_y["A"],
        X_B=partitions_X["B"],
        y_B=partitions_y["B"],
        X_C=partitions_X["C"],
        y_C=partitions_y["C"],
        X_D=partitions_X["D"],
        y_D=partitions_y["D"],
        df_D=prefix_df.loc[stage_masks["D"]].copy(),
        channel_mapping=channel_mapping,
        stage_stats=stage_stats,
        boundary_gaps_days=boundary_gaps,
        manifest=manifest,
        dataset_sha256=dataset_sha256,
    )


def fit_fixed_stage_a_model(
    X_A: pd.DataFrame,
    y_A: np.ndarray,
    config: ControlledExperimentConfig,
    *,
    model_builder: Callable[[ControlledExperimentConfig, np.ndarray], Any] | None = None,
) -> Any:
    """Fit exactly one predeclared fixed model configuration on Stage A (no early stopping)."""
    y_arr = _validate_binary_labels(y_A, "y_A")
    if len(X_A) != len(y_arr):
        raise ValueError("X_A and y_A length mismatch")
    if list(X_A.columns) != list(MVP_PROD_V2_CORE_FEATURES):
        raise ValueError("X_A columns must match MVP_PROD_V2_CORE_FEATURES")

    if model_builder is not None:
        model = model_builder(config, y_arr)
        model.fit(X_A, y_arr)
        return model

    hp = config.resolved_hyperparameters()
    if config.model_family == "xgboost":
        import xgboost as xgb

        model = xgb.XGBClassifier(
            n_estimators=config.n_estimators,
            max_depth=hp["max_depth"],
            learning_rate=hp["learning_rate"],
            subsample=hp["subsample"],
            colsample_bytree=hp["colsample_bytree"],
            min_child_weight=hp["min_child_weight"],
            reg_lambda=hp["reg_lambda"],
            reg_alpha=hp["reg_alpha"],
            scale_pos_weight=float(hp["scale_pos_weight"]),
            eval_metric=hp["eval_metric"],
            tree_method=hp["tree_method"],
            early_stopping_rounds=None,
            random_state=config.seed,
            n_jobs=hp["n_jobs"],
        )
        model.fit(X_A, y_arr, verbose=False)
        return model

    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        objective=hp["objective"],
        n_estimators=config.n_estimators,
        learning_rate=hp["learning_rate"],
        num_leaves=hp["num_leaves"],
        min_child_samples=hp["min_child_samples"],
        subsample=hp["subsample"],
        subsample_freq=hp["subsample_freq"],
        colsample_bytree=hp["colsample_bytree"],
        reg_lambda=hp["reg_lambda"],
        reg_alpha=hp["reg_alpha"],
        scale_pos_weight=float(hp["scale_pos_weight"]),
        random_state=config.seed,
        n_jobs=hp["n_jobs"],
        verbose=hp["verbose"],
    )
    model.fit(X_A, y_arr)
    return model


class ControlledExperimentRunner:
    """Stateful orchestrator enforcing A -> B -> C -> one-time D isolation."""

    def __init__(self, config: ControlledExperimentConfig) -> None:
        self.config = config
        self.experiment_dir = Path(config.artifact_root) / config.experiment_id
        if self.experiment_dir.exists():
            raise FileExistsError(
                f"Experiment directory already exists (refusing overwrite): {self.experiment_dir}"
            )
        self.experiment_dir.mkdir(parents=True, exist_ok=False)
        self._state_path = self.experiment_dir / "stage_d_state.json"
        self._atomic_write_json(
            self._state_path,
            {
                "experiment_id": self.config.experiment_id,
                "state": "NOT_STARTED",
                "config_sha256": self.config.config_sha256(),
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        self._model: Any | None = None
        self._calibrator: Calibrator | None = None
        self._frozen_threshold: float | None = None
        self._probs_C: np.ndarray | None = None
        self._stage_d_evaluated: bool = False

    def read_stage_d_state(self) -> str:
        """Read persistent Stage D state (`NOT_STARTED` | `EVALUATION_CLAIMED` | `COMPLETED`)."""
        if not self._state_path.is_file():
            raise RuntimeError(f"Missing Stage D state file: {self._state_path}")
        data = json.loads(self._state_path.read_text(encoding="utf-8"))
        state = data.get("state")
        if state not in ("NOT_STARTED", "EVALUATION_CLAIMED", "COMPLETED"):
            raise RuntimeError(f"Corrupt Stage D state {state!r} in {self._state_path}")
        return str(state)

    def fit_stage_a(
        self,
        prepared: PreparedFourStageData,
        *,
        model_builder: Callable[[ControlledExperimentConfig, np.ndarray], Any] | None = None,
    ) -> Any:
        if self._model is not None:
            raise RuntimeError("Stage A model has already been fitted and frozen")
        self._model = fit_fixed_stage_a_model(
            prepared.X_A, prepared.y_A, self.config, model_builder=model_builder
        )
        return self._model

    def calibrate_stage_b(self, prepared: PreparedFourStageData) -> Calibrator:
        if self._model is None:
            raise RuntimeError("Stage A model must be fitted before Stage B calibration")
        if self._calibrator is not None:
            raise RuntimeError("Stage B calibrator has already been fitted and frozen")
        raw_b = self._model.predict_proba(prepared.X_B)[:, 1]
        cal = Calibrator().fit(raw_b, prepared.y_B)
        self._calibrator = cal
        return cal

    def select_threshold_stage_c(self, prepared: PreparedFourStageData) -> float:
        if self._model is None or self._calibrator is None:
            raise RuntimeError("Stage A and Stage B must complete before Stage C threshold selection")
        if self._frozen_threshold is not None:
            raise RuntimeError("Stage C threshold has already been selected and frozen")
        raw_c = self._model.predict_proba(prepared.X_C)[:, 1]
        probs_c = self._calibrator.transform(raw_c)
        thr = select_deployment_threshold(prepared.y_C, probs_c, max_fpr=self.config.max_fpr)
        self._probs_C = probs_c
        self._frozen_threshold = float(thr)
        return self._frozen_threshold

    def evaluate_stage_d_once(self, prepared: PreparedFourStageData) -> dict[str, Any]:
        if self._model is None or self._calibrator is None or self._frozen_threshold is None:
            raise RuntimeError("Stages A, B, and C must be frozen before Stage D evaluation")
        current_state = self.read_stage_d_state()
        if current_state != "NOT_STARTED":
            raise RuntimeError(
                f"Stage D cannot be evaluated in state {current_state!r}; "
                "explicit owner investigation required"
            )
        if self._stage_d_evaluated:
            raise RuntimeError("Stage D has already been evaluated once for this experiment")

        # Atomically claim Stage D BEFORE prediction or evaluation (never auto-reset on crash)
        self._atomic_write_json(
            self._state_path,
            {
                "experiment_id": self.config.experiment_id,
                "state": "EVALUATION_CLAIMED",
                "config_sha256": self.config.config_sha256(),
                "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )

        raw_d = self._model.predict_proba(prepared.X_D)[:, 1]
        probs_d = self._calibrator.transform(raw_d)

        frozen_res = evaluate_frozen_threshold(prepared.y_D, probs_d, self._frozen_threshold)
        constrained_op = recall_at_fpr(prepared.y_D, probs_d, max_fpr=0.01)
        cols_to_add = [c for c in prepared.X_D.columns if c not in prepared.df_D.columns]
        enriched_d = pd.concat([prepared.df_D, prepared.X_D[cols_to_add]], axis=1)
        base_scores = rules_baseline.score(enriched_d)
        base_op = recall_at_fpr(prepared.y_D, base_scores, self.config.max_fpr)

        metrics = {
            **frozen_res,
            "frozen_threshold_recall": float(frozen_res["recall"]),
            "frozen_threshold_fpr": float(frozen_res["fpr"]),
            "recall_at_1pct_fpr": float(constrained_op["recall"]),
            "pr_auc": float(pr_auc(prepared.y_D, probs_d)),
            "roc_auc": float(roc_auc_score(prepared.y_D, probs_d)),
            "lift_over_rules": float(lift_over(base_op["recall"], constrained_op["recall"])),
            "ece": float(expected_calibration_error(prepared.y_D, probs_d)),
            "rules_baseline_recall": float(base_op["recall"]),
        }
        gate_results = {
            name: check_gate(name, metrics[name])
            for name in ("recall_at_1pct_fpr", "lift_over_rules", "pr_auc", "ece")
        }

        self._stage_d_evaluated = True
        self._persist_artifacts(prepared, probs_d, metrics, gate_results)
        return {"metrics": metrics, "gates": gate_results}

    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _atomic_write_json(self, target: Path, obj: Any) -> None:
        self._atomic_write_bytes(target, json.dumps(obj, indent=2, default=str).encode("utf-8"))

    def _atomic_write_npy(self, target: Path, arr: np.ndarray) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.")
        os.close(fd)
        try:
            with open(tmp_name, "wb") as f:
                np.save(f, arr)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _atomic_write_joblib(self, target: Path, obj: Any) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.")
        os.close(fd)
        try:
            joblib.dump(obj, tmp_name)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _persist_artifacts(
        self,
        prepared: PreparedFourStageData,
        probs_d: np.ndarray,
        metrics: dict[str, Any],
        gate_results: dict[str, tuple[bool, str]],
    ) -> None:
        if not self.experiment_dir.is_dir():
            raise FileNotFoundError(f"Experiment directory missing: {self.experiment_dir}")

        self._atomic_write_joblib(self.experiment_dir / "base_model.joblib", self._model)
        self._atomic_write_joblib(self.experiment_dir / "calibrator.joblib", self._calibrator)
        self._atomic_write_npy(self.experiment_dir / "probs_stage_c.npy", self._probs_C)  # type: ignore[arg-type]
        self._atomic_write_npy(self.experiment_dir / "y_stage_c.npy", prepared.y_C)
        self._atomic_write_npy(self.experiment_dir / "probs_stage_d.npy", probs_d)
        self._atomic_write_npy(self.experiment_dir / "y_stage_d.npy", prepared.y_D)

        self._atomic_write_json(
            self.experiment_dir / "threshold.json",
            {
                "frozen_threshold": self._frozen_threshold,
                "max_fpr": self.config.max_fpr,
                "selected_on_stage": "C",
                "stage_c_rows": prepared.stage_stats["C"]["rows"],
                "stage_c_positives": prepared.stage_stats["C"]["positives"],
            },
        )
        self._atomic_write_json(
            self.experiment_dir / "manifest.json",
            {
                **prepared.manifest,
                "feature_dtypes": {c: str(prepared.X_A[c].dtype) for c in prepared.X_A.columns},
                "frequency_encoding": prepared.channel_mapping,
                "frequency_encoding_sha256": frequency_encoding_sha256(prepared.channel_mapping),
            },
        )
        self._atomic_write_json(
            self.experiment_dir / "report.json",
            {
                "experiment_id": self.config.experiment_id,
                "metrics": metrics,
                "gates": {k: {"passed": ok, "detail": d} for k, (ok, d) in gate_results.items()},
            },
        )
        self._atomic_write_json(
            self.experiment_dir / "provenance.json",
            {
                "experiment_id": self.config.experiment_id,
                "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "run_uuid": str(uuid.uuid4()),
                "dataset_path": self.config.dataset_path,
                "dataset_sha256": prepared.dataset_sha256,
                "manifest_sha256": prepared.manifest["manifest_sha256"],
                "stage_boundaries": {k: asdict(v) for k, v in self.config.stage_boundaries.items()},
                "stage_stats": prepared.stage_stats,
                "boundary_gaps_days": prepared.boundary_gaps_days,
                "model_family": self.config.model_family,
                "n_estimators": self.config.n_estimators,
                "hyperparameters": self.config.resolved_hyperparameters(),
                "config_sha256": self.config.config_sha256(),
                "seed": self.config.seed,
                "calibration_method": "IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)",
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "pandas_version": pd.__version__,
                "joblib_version": joblib.__version__,
            },
        )
        self._atomic_write_json(
            self._state_path,
            {
                "experiment_id": self.config.experiment_id,
                "state": "COMPLETED",
                "config_sha256": self.config.config_sha256(),
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
