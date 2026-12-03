"""Scoring decision logic: deterministic rules + calibrated champion + shadow challenger + SHAP."""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np
import pandas as pd

from aegis_ml.evaluation import rules_baseline
from aegis_ml.models import fraud_models
from .registry_loader import LoadedModelBundle
from .schemas import ReasonCode, ScoreRequest, ScoreResponse, validate_and_build_feature_df


def _predict_calibrated_score(bundle: LoadedModelBundle, feature_df: pd.DataFrame) -> float:
    raw_probs = bundle.model.predict_proba(feature_df)[:, 1]
    raw_score = float(raw_probs[0])
    if not math.isfinite(raw_score):
        raise ValueError(f"Model {bundle.alias} produced non-finite raw probability: {raw_score!r}")

    if hasattr(bundle.calibrator, "transform"):
        cal_probs = bundle.calibrator.transform(np.asarray([raw_score], dtype=np.float64))
    else:
        cal_probs = bundle.calibrator.predict(np.asarray([raw_score], dtype=np.float64))
    cal_score = float(cal_probs[0])
    if not math.isfinite(cal_score):
        raise ValueError(f"Calibrator {bundle.alias} produced non-finite probability: {cal_score!r}")
    return cal_score


_EXPLAINER_LOCK = threading.Lock()
_EXPLAINER_CACHE: dict[tuple[str, str, str], Any] = {}


def _get_explainer(bundle: LoadedModelBundle) -> Any:
    key = (bundle.run_id, bundle.alias, bundle.version)
    explainer = _EXPLAINER_CACHE.get(key)
    if explainer is not None:
        return explainer
    with _EXPLAINER_LOCK:
        explainer = _EXPLAINER_CACHE.get(key)
        if explainer is None:
            explainer = fraud_models.shap_explainer(bundle.model)
            _EXPLAINER_CACHE[key] = explainer
        return explainer


def _compute_reason_codes(
    bundle: LoadedModelBundle,
    feature_df: pd.DataFrame,
    k: int = 5,
) -> list[ReasonCode]:
    try:
        explainer = _get_explainer(bundle)
        reasons = fraud_models.top_reason_codes(explainer, feature_df, list(bundle.feature_names), k=k)
        out: list[ReasonCode] = []
        for item in reasons:
            fval = item.get("value")
            clean_val = None if (fval is None or (isinstance(fval, float) and math.isnan(fval))) else float(fval)
            out.append(
                ReasonCode(
                    feature=str(item["feature"]),
                    shap_value=float(item["shap_value"]),
                    feature_value=clean_val,
                )
            )
        return out
    except Exception:
        return []


def _encode_channel(bundle: LoadedModelBundle, channel: str) -> float:
    channel_map = bundle.frequency_encoding.get("channel")
    if not isinstance(channel_map, dict):
        raise ValueError(f"Model {bundle.alias} missing 'channel' frequency encoding")
    return float(channel_map.get(str(channel), 0.0))


def evaluate_decision(
    req: ScoreRequest,
    *,
    champion: LoadedModelBundle,
    challenger: LoadedModelBundle | None = None,
) -> ScoreResponse:
    """Evaluate deterministic rules, calibrated champion score, shadow challenger, and SHAP."""
    feature_df = validate_and_build_feature_df(req.features, champion.feature_names)
    # Authoritatively apply champion's validated frequency encoding (cannot be overridden by caller)
    feature_df["cat__channel"] = _encode_channel(champion, req.channel)

    # Evaluate deterministic rules independently of ML score
    rules_df = feature_df.copy()
    rules_df["amount"] = float(req.amount)
    rule_hits = rules_baseline.explain(rules_df)[0]
    rule_forced_decline = len(rule_hits) > 0

    champion_score = _predict_calibrated_score(champion, feature_df)
    decision: str = "DECLINE" if (rule_forced_decline or champion_score >= champion.threshold) else "APPROVE"

    challenger_score: float | None = None
    challenger_version: str | None = None
    if challenger is not None:
        chal_df = feature_df.copy()
        chal_df["cat__channel"] = _encode_channel(challenger, req.channel)
        challenger_score = _predict_calibrated_score(challenger, chal_df)
        challenger_version = challenger.version

    reason_codes = _compute_reason_codes(champion, feature_df, k=5)

    return ScoreResponse(
        transaction_id=req.transaction_id,
        decision=decision,  # type: ignore[arg-type]
        champion_score=champion_score,
        champion_version=champion.version,
        threshold=champion.threshold,
        rule_hits=rule_hits,
        rule_forced_decline=rule_forced_decline,
        challenger_score=challenger_score,
        challenger_version=challenger_version,
        reason_codes=reason_codes,
        feature_schema_version=champion.feature_schema_version,
        manifest_sha256=champion.manifest_sha256,
    )
