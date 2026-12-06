"""MLflow champion/challenger registry loader with ADR-0006 §7.3 manifest validation."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from aegis_ml.features.prod_contract import (
    FEATURE_SCHEMA_VERSION,
    frequency_encoding_sha256,
    get_prod_manifest,
    validate_model_manifest_compatibility,
)


class RegistryLoadError(Exception):
    """Raised fail-closed when required model aliases, artifacts, or manifests fail validation."""

    def __init__(self, detail: str, *, code: str = "REGISTRY_ERROR") -> None:
        self.code = code
        super().__init__(detail)


@dataclass(frozen=True)
class LoadedModelBundle:
    """Validated model, calibrator, manifest metadata, and threshold loaded from one MLflow run."""

    alias: str
    version: str
    run_id: str
    model: Any
    calibrator: Any
    feature_names: tuple[str, ...]
    feature_schema_version: str
    manifest_sha256: str
    frequency_encoding: dict[str, Any]
    frequency_encoding_sha256: str
    threshold: float


def _load_json_artifact(client: Any, run_id: str, artifact_path: str) -> dict[str, Any]:
    try:
        local_path = client.download_artifacts(run_id, artifact_path)
        return json.loads(Path(local_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise RegistryLoadError(f"Missing or unreadable artifact {artifact_path!r} for run {run_id}: {exc}") from exc


def load_model_bundle(
    client: Any,
    alias: str,
    *,
    model_name: str = "aegisflow-fraud",
    serving_manifest: Mapping[str, Any] | None = None,
    mlflow_module: Any | None = None,
) -> LoadedModelBundle:
    """Load and validate a registered model + calibrator + columns.json + frequency_encoding.json."""
    if mlflow_module is None:
        import mlflow as mlflow_module  # noqa: N811

    manifest = (
        dict(serving_manifest)
        if serving_manifest is not None
        else get_prod_manifest(os.getenv("SERVING_FEATURE_SCHEMA_VERSION", FEATURE_SCHEMA_VERSION))
    )
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
    except Exception as exc:
        err_code = getattr(exc, "error_code", None)
        msg = str(exc).lower()
        if isinstance(exc, KeyError) or err_code in ("RESOURCE_DOES_NOT_EXIST", "NOT_FOUND") or "not found" in msg or "does not exist" in msg:
            raise RegistryLoadError(f"Model alias {model_name}@{alias} unavailable: {exc}", code="ALIAS_NOT_FOUND") from exc
        raise RegistryLoadError(f"Model alias {model_name}@{alias} lookup failed: {exc}") from exc
    if mv is None:
        raise RegistryLoadError(f"Model alias {model_name}@{alias} returned None", code="ALIAS_NOT_FOUND")

    version = str(mv.version)
    run_id = getattr(mv, "run_id", None)
    if not run_id:
        raise RegistryLoadError(f"Model {model_name}@{alias} v{version} missing run_id")

    columns_meta = _load_json_artifact(client, run_id, "model/columns.json")
    try:
        validate_model_manifest_compatibility(columns_meta, manifest)
    except ValueError as exc:
        raise RegistryLoadError(f"Compatibility gate failed for {model_name}@{alias} v{version}: {exc}") from exc

    freq_enc = _load_json_artifact(client, run_id, "model/frequency_encoding.json")
    if not isinstance(freq_enc, dict) or not isinstance(freq_enc.get("channel"), dict) or not freq_enc["channel"]:
        raise RegistryLoadError(
            f"Invalid or missing 'channel' mapping in frequency_encoding.json for {model_name}@{alias} v{version}"
        )
    for ch_k, ch_v in freq_enc["channel"].items():
        if isinstance(ch_v, bool) or not isinstance(ch_v, (int, float)) or not math.isfinite(float(ch_v)) or not (0.0 <= float(ch_v) <= 1.0):
            raise RegistryLoadError(
                f"Invalid frequency encoding value for channel {ch_k!r}: {ch_v!r}"
            )
    actual_freq_sha = frequency_encoding_sha256(freq_enc)
    expected_freq_sha = columns_meta.get("frequency_encoding_sha256")
    if (
        not isinstance(expected_freq_sha, str)
        or len(expected_freq_sha) != 64
        or any(c not in "0123456789abcdef" for c in expected_freq_sha)
    ):
        raise RegistryLoadError(
            f"Missing or malformed frequency_encoding_sha256 in columns.json for {model_name}@{alias} v{version}"
        )
    if expected_freq_sha != actual_freq_sha:
        raise RegistryLoadError(
            f"frequency_encoding_sha256 mismatch for {model_name}@{alias} v{version}: "
            f"{actual_freq_sha} != {expected_freq_sha}"
        )

    tags = getattr(mv, "tags", None) or {}
    raw_thresh = columns_meta.get("threshold") or tags.get("threshold_at_1pct_fpr")
    if raw_thresh is None:
        raise RegistryLoadError(f"Model {model_name}@{alias} v{version} missing decision threshold")
    try:
        threshold = float(raw_thresh)
    except (TypeError, ValueError) as exc:
        raise RegistryLoadError(f"Invalid threshold {raw_thresh!r} for {model_name}@{alias} v{version}") from exc
    if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise RegistryLoadError(f"Non-finite or out-of-range threshold {threshold!r}")

    try:
        model = mlflow_module.sklearn.load_model(f"models:/{model_name}@{alias}")
    except Exception as exc:
        raise RegistryLoadError(f"Failed to load model {model_name}@{alias}: {exc}") from exc

    # Verify calibrator belongs to the exact same run_id as the registered model
    try:
        cal_run_id = columns_meta.get("calibrator_run_id") or getattr(mv, "run_id", None)
        if cal_run_id != run_id:
            raise RegistryLoadError("Model and calibrator run_id mismatch")
        calibrator = mlflow_module.sklearn.load_model(f"runs:/{run_id}/calibrator")
    except RegistryLoadError:
        raise
    except Exception as exc:
        raise RegistryLoadError(f"Failed to load calibrator for run {run_id}: {exc}") from exc

    return LoadedModelBundle(
        alias=alias,
        version=version,
        run_id=run_id,
        model=model,
        calibrator=calibrator,
        feature_names=tuple(columns_meta["feature_names"]),
        feature_schema_version=str(columns_meta["feature_schema_version"]),
        manifest_sha256=str(columns_meta["manifest_sha256"]),
        frequency_encoding=freq_enc,
        frequency_encoding_sha256=actual_freq_sha,
        threshold=threshold,
    )
