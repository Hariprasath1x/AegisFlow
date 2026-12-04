"""Canonical Production Feature Identity Contract & Online/Offline Parity (ADR-0006 §§7, 12).

Defines `mvp_prod_v2_core` (23 ordered features) and `core_train` training manifest:
- Single authoritative ordered feature list
- Deterministic manifest & frequency-encoding SHA-256 digests
- Fail-closed model/serving compatibility gate (§7.3)
- Offline `core_train` matrix builder (point-in-time, fit-only categorical encoding)
- Online `mvp_prod_v2_core` feature vector assembly (Redis Lua + committed Welford state)
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from aegis_ml.features import definitions as D
from aegis_ml.features.offline import build_offline_features
from aegis_ml.features.stage_3_4_1_features import compute_strictly_prior_entity_stats
from aegis_ml.features.stage_3_4_2_features import compute_stage_3_4_2_behavioral_features


FEATURE_SCHEMA_VERSION = "mvp_prod_v2_core"
TRAINING_MANIFEST = "core_train"

EXTENDED_FEATURE_SCHEMA_VERSION = "mvp_prod_v2_extended"
EXTENDED_TRAINING_MANIFEST = "extended_train"

MVP_PROD_V2_CORE_FEATURES: tuple[str, ...] = (
    # Group 1: 14 M2 IEEE-compatible active features
    "txn_count_1m",
    "amount_sum_minor_1m",
    "txn_count_1h",
    "amount_sum_minor_1h",
    "txn_count_24h",
    "amount_sum_minor_24h",
    "txn_count_7d",
    "amount_sum_minor_7d",
    "distinct_devices_24h",
    "device_accounts_7d",
    "amount_zscore",
    "seconds_since_prev",
    "hour_of_day",
    "day_of_week",
    # Group 2: 4 Stateless TransactionIn features
    "amount",
    "log_amount",
    "amount_cents",
    "cat__channel",
    # Group 3: 5 Strictly-prior (ts < t) account-scoped behavioral features
    "prior_txn_count",
    "amount_to_prior_mean_ratio",
    "prior_velocity_ratio_1h_to_7d",
    "prior_amount_std",
    "amount_to_prior_max_ratio",
)

B2_FEATURES: tuple[str, ...] = (
    # Group 4: 3 Strictly-prior (ts < t) 30d rolling account-scoped B2 features
    "prior_txn_count_30d",
    "prior_amount_sum_minor_30d",
    "prior_amount_mean_30d",
)

MVP_PROD_V2_EXTENDED_FEATURES: tuple[str, ...] = MVP_PROD_V2_CORE_FEATURES + B2_FEATURES

SUPPORTED_PROD_MANIFESTS: dict[str, tuple[tuple[str, ...], str]] = {
    FEATURE_SCHEMA_VERSION: (MVP_PROD_V2_CORE_FEATURES, TRAINING_MANIFEST),
    EXTENDED_FEATURE_SCHEMA_VERSION: (MVP_PROD_V2_EXTENDED_FEATURES, EXTENDED_TRAINING_MANIFEST),
}


def get_prod_manifest(schema_version: str = FEATURE_SCHEMA_VERSION) -> dict[str, Any]:
    """Return canonical manifest metadata for a supported production schema version."""
    if schema_version not in SUPPORTED_PROD_MANIFESTS:
        raise ValueError(
            f"Unsupported feature_schema_version {schema_version!r}; "
            f"expected one of {sorted(SUPPORTED_PROD_MANIFESTS)}"
        )
    cols, train_manifest = SUPPORTED_PROD_MANIFESTS[schema_version]
    return prod_feature_manifest(schema_version, cols, training_manifest=train_manifest)


def prod_feature_manifest(
    name: str = FEATURE_SCHEMA_VERSION,
    cols: Sequence[str] = MVP_PROD_V2_CORE_FEATURES,
    *,
    training_manifest: str = TRAINING_MANIFEST,
) -> dict[str, Any]:
    """Build deterministic manifest metadata with full SHA-256 for compatibility gating."""
    col_list = list(cols)
    if len(col_list) != len(set(col_list)):
        raise ValueError("Feature manifest contains duplicate feature names")
    payload = json.dumps(
        {"feature_schema_version": name, "features": col_list},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "feature_schema_version": name,
        "name": name,
        "training_manifest": training_manifest,
        "count": len(col_list),
        "features": col_list,
        "manifest_sha256": digest,
        "sha256": digest[:16],
    }


def frequency_encoding_sha256(mapping: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 of fitted frequency-encoding mapping."""
    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_model_manifest_compatibility(
    model_meta: Mapping[str, Any],
    serving_manifest: Mapping[str, Any],
) -> None:
    """Enforce ADR-0006 §7.3 compatibility gate; fail closed on any mismatch."""
    m_ver = model_meta.get("feature_schema_version")
    s_ver = serving_manifest.get("feature_schema_version")
    if not m_ver or m_ver != s_ver:
        raise ValueError(f"feature_schema_version mismatch: model={m_ver!r} != serving={s_ver!r}")

    m_sha = model_meta.get("manifest_sha256")
    s_sha = serving_manifest.get("manifest_sha256")
    if not m_sha or m_sha != s_sha:
        raise ValueError(f"manifest_sha256 mismatch: model={m_sha!r} != serving={s_sha!r}")

    m_feats = list(model_meta.get("feature_names") or model_meta.get("features") or [])
    s_feats = list(serving_manifest.get("feature_names") or serving_manifest.get("features") or [])
    if not m_feats or m_feats != s_feats:
        raise ValueError("feature_names ordering/content mismatch between model and serving manifest")


def fit_channel_encoder(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Fit channel frequency encoder exclusively on training rows."""
    if "channel" not in df.columns:
        raise KeyError("Required column 'channel' missing from input DataFrame")
    return {"channel": {str(k): float(v) for k, v in df["channel"].astype(str).value_counts(normalize=True).items()}}


def build_core_matrix(
    df: pd.DataFrame,
    *,
    as_of_column: str = "ts",
    mapping: Mapping[str, Mapping[str, float]] | None = None,
    fit_df: pd.DataFrame | None = None,
    entity_column: str = "account_id",
    manifest_name: str = FEATURE_SCHEMA_VERSION,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Assemble the `mvp_prod_v2_core` (23) or `mvp_prod_v2_extended` (26) offline matrix."""
    if manifest_name not in SUPPORTED_PROD_MANIFESTS:
        raise ValueError(
            f"Unsupported feature_schema_version {manifest_name!r}; "
            f"expected one of {sorted(SUPPORTED_PROD_MANIFESTS)}"
        )
    target_cols = SUPPORTED_PROD_MANIFESTS[manifest_name][0]
    for req in (as_of_column, "amount", "channel", entity_column):
        if req not in df.columns:
            raise KeyError(f"Required column {req!r} missing from input DataFrame")

    if mapping is not None and fit_df is not None:
        raise ValueError("Cannot supply both mapping and fit_df to build_core_matrix()")

    if mapping is not None:
        if "channel" not in mapping:
            raise ValueError("Supplied mapping must include 'channel'")
        fitted_mapping = {"channel": {str(k): float(v) for k, v in mapping["channel"].items()}}
    elif fit_df is not None:
        fitted_mapping = fit_channel_encoder(fit_df)
    else:
        fitted_mapping = fit_channel_encoder(df)

    if len(df) == 0:
        empty_cols: dict[str, np.ndarray] = {}
        for col in target_cols:
            if col in ("prior_txn_count_30d", "prior_amount_sum_minor_30d"):
                empty_cols[col] = np.array([], dtype=np.int64)
            else:
                empty_cols[col] = np.array([], dtype=float)
        return pd.DataFrame(empty_cols, index=df.index), fitted_mapping

    work = df.copy(deep=False)
    if as_of_column != "ts":
        work["ts"] = work[as_of_column]
    if entity_column != "account_id":
        work["account_id"] = work[entity_column]
    if "id" not in work.columns:
        if "transaction_id" in work.columns:
            work["id"] = work["transaction_id"].astype(str)
        elif "txn_id" in work.columns:
            work["id"] = work["txn_id"].astype(str)
        else:
            work["id"] = np.arange(len(work), dtype=np.int64).astype(str)
    if "device_id" not in work.columns:
        work["device_id"] = None

    pos_col = "__core_pos__"
    work[pos_col] = np.arange(len(work), dtype=np.int64)
    pit_raw = build_offline_features(work)
    pit = pit_raw.sort_values(by=pos_col, kind="mergesort")
    pit.index = df.index

    amt_float = pd.to_numeric(df["amount"], errors="coerce").astype(float)
    amt_minor = np.round(amt_float * 100.0).astype(np.int64)
    stateless = pd.DataFrame(
        {
            "amount": amt_float,
            "log_amount": np.log1p(amt_float),
            "amount_cents": (amt_minor % 100).astype(float),
            "cat__channel": df["channel"].astype(str).map(fitted_mapping["channel"]).fillna(0.0).astype(float),
        },
        index=df.index,
    )

    id_col = "transaction_id" if "transaction_id" in df.columns else ("id" if "id" in df.columns else pos_col)
    stats_df = compute_strictly_prior_entity_stats(
        work,
        entity_col="account_id",
        ts_col="ts",
        id_col=id_col,
        amount_col="amount",
    )
    stats_df.index = df.index

    beh_df = compute_stage_3_4_2_behavioral_features(
        work,
        entity_col="account_id",
        ts_col="ts",
        id_col=id_col,
        amount_col="amount",
    )
    beh_df.index = df.index

    pit_cols = list(MVP_PROD_V2_CORE_FEATURES[:14])
    beh_cols = ["prior_velocity_ratio_1h_to_7d", "prior_amount_std", "amount_to_prior_max_ratio"]
    if manifest_name == EXTENDED_FEATURE_SCHEMA_VERSION:
        beh_cols = beh_cols + list(B2_FEATURES)
    combined = pd.concat(
        [
            pit[pit_cols],
            stateless[["amount", "log_amount", "amount_cents", "cat__channel"]],
            stats_df[["prior_txn_count", "amount_to_prior_mean_ratio"]],
            beh_df[beh_cols],
        ],
        axis=1,
    )
    out_df = combined[list(target_cols)].copy()
    int_cols = {"prior_txn_count_30d", "prior_amount_sum_minor_30d"}
    for col in out_df.columns:
        out_df[col] = out_df[col].astype(np.int64 if col in int_cols else float)
    return out_df, fitted_mapping


def build_extended_matrix(
    df: pd.DataFrame,
    *,
    as_of_column: str = "ts",
    mapping: Mapping[str, Mapping[str, float]] | None = None,
    fit_df: pd.DataFrame | None = None,
    entity_column: str = "account_id",
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Assemble the 26-feature `mvp_prod_v2_extended` / `extended_train` offline matrix."""
    return build_core_matrix(
        df,
        as_of_column=as_of_column,
        mapping=mapping,
        fit_df=fit_df,
        entity_column=entity_column,
        manifest_name=EXTENDED_FEATURE_SCHEMA_VERSION,
    )


def compute_online_core_features(
    r: Any,
    txn: Any,
    *,
    channel_mapping: Mapping[str, float] | None = None,
    committed_state: Mapping[str, Any] | None = None,
    prior_vel_1h_count: int = 0,
    prior_vel_7d_count: int = 0,
    prior_txn_count_30d: int | None = None,
    prior_amount_sum_minor_30d: int | None = None,
    prior_amount_mean_30d: float | None = None,
    feature_schema_version: str = FEATURE_SCHEMA_VERSION,
) -> dict[str, float]:
    """Compute `mvp_prod_v2_core` (23) or `mvp_prod_v2_extended` (26) features online."""
    from ingestion import online_features

    txn_dict = txn.model_dump() if hasattr(txn, "model_dump") else dict(txn)
    m2_feats = online_features.update(r, txn_dict)
    amt_minor = D.amount_minor(txn.amount)
    amt_float = float(txn.amount)

    state = committed_state or {}
    wc = int(state.get("w_count", 0))
    w_mean_minor = float(state.get("w_mean_minor", 0.0))
    w_m2_minor = float(state.get("w_m2_minor", 0.0))
    max_amt_minor = int(state.get("max_amt_minor", 0))

    prior_mean_ratio = (
        float(amt_minor / w_mean_minor) if (wc > 0 and w_mean_minor > 0.0) else float("nan")
    )
    prior_vel_ratio = (
        float(prior_vel_1h_count / prior_vel_7d_count) if prior_vel_7d_count > 0 else 0.0
    )
    prior_std = (
        float(math.sqrt(max(w_m2_minor / (wc - 1), 0.0)) / 100.0) if wc >= 2 else float("nan")
    )
    prior_max_ratio = (
        float(amt_minor / max_amt_minor) if (wc > 0 and max_amt_minor > 0) else float("nan")
    )

    out: dict[str, float] = {
        "txn_count_1m": float(m2_feats["txn_count_1m"]),
        "amount_sum_minor_1m": float(m2_feats["amount_sum_minor_1m"]),
        "txn_count_1h": float(m2_feats["txn_count_1h"]),
        "amount_sum_minor_1h": float(m2_feats["amount_sum_minor_1h"]),
        "txn_count_24h": float(m2_feats["txn_count_24h"]),
        "amount_sum_minor_24h": float(m2_feats["amount_sum_minor_24h"]),
        "txn_count_7d": float(m2_feats["txn_count_7d"]),
        "amount_sum_minor_7d": float(m2_feats["amount_sum_minor_7d"]),
        "distinct_devices_24h": float(m2_feats["distinct_devices_24h"]),
        "device_accounts_7d": float(m2_feats["device_accounts_7d"]),
        "amount_zscore": float(m2_feats["amount_zscore"]),
        "seconds_since_prev": float(m2_feats["seconds_since_prev"]),
        "hour_of_day": float(m2_feats["hour_of_day"]),
        "day_of_week": float(m2_feats["day_of_week"]),
        "amount": amt_float,
        "log_amount": float(math.log1p(amt_float)),
        "amount_cents": float(amt_minor % 100),
        "cat__channel": float((channel_mapping or {}).get(str(txn.channel), 0.0)),
        "prior_txn_count": float(wc),
        "amount_to_prior_mean_ratio": prior_mean_ratio,
        "prior_velocity_ratio_1h_to_7d": prior_vel_ratio,
        "prior_amount_std": prior_std,
        "amount_to_prior_max_ratio": prior_max_ratio,
    }
    if feature_schema_version == EXTENDED_FEATURE_SCHEMA_VERSION:
        c30 = int(prior_txn_count_30d or 0)
        s30 = int(prior_amount_sum_minor_30d or 0)
        if prior_amount_mean_30d is not None:
            m30 = float(prior_amount_mean_30d)
        else:
            m30 = float((s30 / 100.0) / c30) if c30 > 0 else float("nan")
        out["prior_txn_count_30d"] = int(c30)
        out["prior_amount_sum_minor_30d"] = int(s30)
        out["prior_amount_mean_30d"] = float(m30)
    elif feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported feature_schema_version {feature_schema_version!r}")
    return out
