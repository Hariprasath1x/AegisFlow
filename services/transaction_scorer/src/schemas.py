"""Pydantic schemas and fail-closed feature-vector validation for transaction_scorer."""

from __future__ import annotations

import math
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal, Mapping, Sequence
from uuid import UUID

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator


def validate_and_build_feature_df(
    features: Mapping[str, Any],
    expected_names: Sequence[str],
) -> pd.DataFrame:
    """Validate exact feature keys/order, map None -> np.nan, and reject non-finite values."""
    if not isinstance(features, Mapping):
        raise ValueError("features must be a mapping")
    expected = list(expected_names)
    actual_keys = list(features.keys())
    missing = [k for k in expected if k not in features]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")
    extra = [k for k in actual_keys if k not in expected]
    if extra:
        raise ValueError(f"Unexpected extra feature(s): {extra}")
    if actual_keys != expected:
        raise ValueError("Feature ordering mismatch against manifest")

    row: dict[str, int | float] = {}
    int_features = {"prior_txn_count_30d", "prior_amount_sum_minor_30d"}
    for name in expected:
        val = features[name]
        if val is None:
            row[name] = float("nan")
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError(f"Feature {name!r} must be numeric or null, got {type(val).__name__}")
        if name in int_features and isinstance(val, (int, np.integer)):
            row[name] = int(val)
            continue
        fval = float(val)
        if math.isinf(fval):
            raise ValueError(f"Feature {name!r} must not be infinite ({fval!r})")
        row[name] = fval

    return pd.DataFrame([row], columns=expected)


class ScoreRequest(BaseModel):
    """Synchronous scoring request sent from ingestion to transaction_scorer."""

    transaction_id: UUID
    account_id: UUID
    ts: datetime
    amount: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    channel: Literal["card", "transfer", "wallet"]
    features: dict[str, int | float | None]

    @field_validator("features", mode="before")
    @classmethod
    def validate_feature_values(cls, v: Any) -> Any:
        if not isinstance(v, Mapping):
            raise ValueError("features must be an object mapping feature names to float or null")
        for k, val in v.items():
            if val is None:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Feature {k!r} must be a finite number or null")
            if math.isinf(float(val)):
                raise ValueError(f"Feature {k!r} cannot be infinite")
        return v


class ReasonCode(BaseModel):
    """Top SHAP reason code entry."""

    feature: str
    shap_value: float
    feature_value: float | None = None


class ScoreResponse(BaseModel):
    """Synchronous scoring response returned to ingestion."""

    transaction_id: UUID
    decision: Literal["APPROVE", "REVIEW", "DECLINE"]
    champion_score: float
    champion_version: str
    threshold: float
    rule_hits: list[str]
    rule_forced_decline: bool
    challenger_score: float | None = None
    challenger_version: str | None = None
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    feature_schema_version: str
    manifest_sha256: str
