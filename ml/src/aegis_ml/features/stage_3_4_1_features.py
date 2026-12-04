"""AegisFlow M3 Stage 3.4.1: Leakage-Safe Feature Engineering & Versioned Manifests.

Implements production_mappable_v1 (F01-F04, F07, F12) and ieee_benchmark_v1 (F05, F06,
F08-F11) separately from the immutable 22-feature baseline (baseline_22_v1).
All historical features use strictly prior events (include_current=False) with
deterministic ordering, and all frequency encoders are fit exclusively on X_fit.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from ..training.matrix import feature_names as baseline_feature_names

BASELINE_22_V1: list[str] = list(baseline_feature_names(active_only=True))

PRODUCTION_MAPPABLE_V1: list[str] = [
    "has_identity_record",          # F01
    "prior_txn_count",              # F02
    "amount_to_prior_mean_ratio",   # F03
    "amount_cents",                 # F04
    "email_P_R_match",              # F07
    "cat__device_info_freq",        # F12
]

IEEE_BENCHMARK_V1: list[str] = [
    "cat__card3_freq",              # F05
    "cat__card2_freq",              # F06
    "C1", "C13", "C14",             # F08
    "D1", "D10", "D15",             # F09 (raw numeric, negative values preserved)
    "D1_missing", "D10_missing", "D15_missing",
    "V45", "V87", "V201",           # F10
    "cat__M4_freq", "cat__M6_freq", # F11
]

ABLATION_FEATURE_SETS: dict[str, list[str]] = {
    "A0_baseline_22": BASELINE_22_V1,
    "A1_base_plus_F01": BASELINE_22_V1 + ["has_identity_record"],
    "A2_base_plus_F01_F04": BASELINE_22_V1 + [
        "has_identity_record",
        "prior_txn_count",
        "amount_to_prior_mean_ratio",
        "amount_cents",
    ],
    "A3_base_plus_F01_F04_F07": BASELINE_22_V1 + [
        "has_identity_record",
        "prior_txn_count",
        "amount_to_prior_mean_ratio",
        "amount_cents",
        "email_P_R_match",
    ],
    "A4_production_mappable_v1": BASELINE_22_V1 + PRODUCTION_MAPPABLE_V1,
    "B0_base_plus_F05_F06": BASELINE_22_V1 + ["cat__card3_freq", "cat__card2_freq"],
    "B1_base_plus_F08_C": BASELINE_22_V1 + ["C1", "C13", "C14"],
    "B2_base_plus_F09_D": BASELINE_22_V1 + [
        "D1", "D10", "D15", "D1_missing", "D10_missing", "D15_missing",
    ],
    "B3_base_plus_F10_V": BASELINE_22_V1 + ["V45", "V87", "V201"],
    "B4_base_plus_F11_M": BASELINE_22_V1 + ["cat__M4_freq", "cat__M6_freq"],
}


def feature_manifest(name: str, cols: list[str]) -> dict[str, Any]:
    """Build a deterministic manifest dictionary for a feature set."""
    payload = json.dumps({"name": name, "features": cols}, sort_keys=True)
    return {
        "name": name,
        "count": len(cols),
        "features": list(cols),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
    }


def compute_strictly_prior_entity_stats(
    df: pd.DataFrame,
    entity_col: str = "benchmark_entity_id",
    ts_col: str = "ts",
    id_col: str = "transaction_id",
    amount_col: str = "amount",
) -> pd.DataFrame:
    """Compute strictly prior entity count (F02) and amount-to-prior-mean ratio (F03).

    Uses timestamp-grouped processing (ts < t strictly): simultaneous transactions
    sharing timestamp t see identical state accumulated strictly before t and never
    consume each other's state. Returns NaN for F03 on cold-start or non-positive
    prior mean rather than a fake ratio.
    """
    n = len(df)
    if n == 0:
        return pd.DataFrame(
            {"prior_txn_count": np.array([], dtype=float), "amount_to_prior_mean_ratio": np.array([], dtype=float)},
            index=df.index,
        )

    ts_ns = pd.to_datetime(df[ts_col], utc=True).dt.as_unit("ns").astype("int64")
    work = pd.DataFrame({
        "_pos": np.arange(n, dtype=np.int64),
        "_ent": df[entity_col].astype(str).to_numpy(),
        "_ts_ns": ts_ns.to_numpy(),
        "_amt": pd.to_numeric(df[amount_col], errors="coerce").to_numpy(dtype=float),
    })
    work = work.sort_values(["_ts_ns", "_pos"], kind="mergesort")

    prior_count = np.zeros(n, dtype=float)
    amt_ratio = np.full(n, np.nan, dtype=float)

    counts: dict[str, int] = {}
    sums: dict[str, float] = {}

    ents = work["_ent"].to_numpy()
    ts_vals = work["_ts_ns"].to_numpy()
    amts = work["_amt"].to_numpy()
    positions = work["_pos"].to_numpy()

    i = 0
    while i < n:
        t_curr = ts_vals[i]
        j = i + 1
        while j < n and ts_vals[j] == t_curr:
            j += 1

        # Pass 1: score entire timestamp group using strictly prior state (ts < t_curr)
        for k in range(i, j):
            ent = ents[k]
            amt = amts[k]
            pos = positions[k]
            c = counts.get(ent, 0)
            s = sums.get(ent, 0.0)
            prior_count[pos] = float(c)
            if c > 0 and np.isfinite(amt):
                prior_mean = s / c
                if prior_mean > 0.0 and np.isfinite(prior_mean):
                    amt_ratio[pos] = float(amt / prior_mean)

        # Pass 2: update state with the complete timestamp group
        for k in range(i, j):
            ent = ents[k]
            amt = amts[k]
            if np.isfinite(amt):
                counts[ent] = counts.get(ent, 0) + 1
                sums[ent] = sums.get(ent, 0.0) + float(amt)

        i = j

    return pd.DataFrame(
        {"prior_txn_count": prior_count, "amount_to_prior_mean_ratio": amt_ratio},
        index=df.index,
    )


def compute_amount_cents(amounts: pd.Series | np.ndarray) -> np.ndarray:
    """Compute fractional cents in [0, 99] from transaction amount (F04)."""
    series = amounts if isinstance(amounts, pd.Series) else pd.Series(amounts)
    amt = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    cents = np.round((amt - np.floor(amt)) * 100.0)
    cents = np.where(np.isfinite(cents), np.clip(cents, 0.0, 99.0), np.nan)
    return cents


def compute_email_p_r_match(p_email: pd.Series, r_email: pd.Series) -> np.ndarray:
    """Encode purchaser vs recipient email domain into 3 explicit states (F07).

    0.0 = missing (either P_emaildomain or R_emaildomain is null/empty)
    1.0 = mismatch (both present and unequal)
    2.0 = match (both present and equal)
    """
    p = p_email.astype("string").str.strip()
    r = r_email.astype("string").str.strip()
    p_valid = p.notna() & (p != "") & (p != "nan") & (p != "None")
    r_valid = r.notna() & (r != "") & (r != "nan") & (r != "None")
    both_valid = p_valid & r_valid
    out = np.zeros(len(p), dtype=float)
    is_match = both_valid & (p.str.lower() == r.str.lower())
    is_mismatch = both_valid & (~is_match)
    out[is_mismatch.to_numpy()] = 1.0
    out[is_match.to_numpy()] = 2.0
    return out


def fit_frequency_encoders(
    df_fit: pd.DataFrame,
    columns: list[str],
) -> dict[str, dict[str, float]]:
    """Fit normalized category frequency dictionaries strictly on X_fit."""
    encoders: dict[str, dict[str, float]] = {}
    n = len(df_fit)
    for col in columns:
        if col not in df_fit.columns or n == 0:
            encoders[col] = {}
            continue
        s = df_fit[col].dropna().astype(str)
        vc = s.value_counts(dropna=True)
        encoders[col] = {str(k): float(v / n) for k, v in vc.items()}
    return encoders


def apply_frequency_encoders(
    df: pd.DataFrame,
    encoders: dict[str, dict[str, float]],
    col_to_feature: dict[str, str],
) -> pd.DataFrame:
    """Transform categorical columns using frozen X_fit frequency maps (unseen/missing -> 0.0)."""
    out = pd.DataFrame(index=df.index)
    for raw_col, feat_name in col_to_feature.items():
        mapping = encoders.get(raw_col, {})
        if raw_col not in df.columns:
            out[feat_name] = pd.Series(np.zeros(len(df), dtype=np.float64), index=out.index, dtype=np.float64)
            continue
        s = df[raw_col]
        vals = np.zeros(len(df), dtype=np.float64)
        notna_mask = s.notna()
        if bool(notna_mask.any()):
            mapped = s[notna_mask].astype(str).map(mapping).fillna(0.0).to_numpy(dtype=np.float64)
            vals[notna_mask.to_numpy(dtype=bool)] = mapped
        out[feat_name] = pd.Series(vals, index=out.index, dtype=np.float64)
    return out


def build_stage_3_4_1_candidate_columns(
    dev_df: pd.DataFrame,
    fit_mask: np.ndarray | pd.Series,
    entity_col: str = "benchmark_entity_id",
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Compute all Stage 3.4.1 candidate columns on the development frame.

    Frequency encoders are fit strictly on rows where fit_mask is True (X_fit).
    """
    fit_mask_series = (
        fit_mask
        if isinstance(fit_mask, pd.Series)
        else pd.Series(fit_mask, index=dev_df.index, dtype=bool)
    )
    fit_df = dev_df.loc[fit_mask_series]
    freq_cols = ["DeviceInfo", "card3", "card2", "M4", "M6"]
    encoders = fit_frequency_encoders(fit_df, freq_cols)

    col_map = {
        "DeviceInfo": "cat__device_info_freq",
        "card3": "cat__card3_freq",
        "card2": "cat__card2_freq",
        "M4": "cat__M4_freq",
        "M6": "cat__M6_freq",
    }
    freq_df = apply_frequency_encoders(dev_df, encoders, col_map)
    prior_df = compute_strictly_prior_entity_stats(dev_df, entity_col=entity_col)

    out = pd.DataFrame(index=dev_df.index)
    # Production-mappable v1
    out["has_identity_record"] = dev_df["has_identity_record"].astype(float)
    out["prior_txn_count"] = prior_df["prior_txn_count"]
    out["amount_to_prior_mean_ratio"] = prior_df["amount_to_prior_mean_ratio"]
    out["amount_cents"] = pd.Series(compute_amount_cents(dev_df["amount"]), index=out.index, dtype=np.float64)
    out["email_P_R_match"] = pd.Series(
        compute_email_p_r_match(dev_df["P_emaildomain"], dev_df["R_emaildomain"]),
        index=out.index,
        dtype=np.float64,
    )
    out["cat__device_info_freq"] = freq_df["cat__device_info_freq"]

    # IEEE benchmark v1
    out["cat__card3_freq"] = freq_df["cat__card3_freq"]
    out["cat__card2_freq"] = freq_df["cat__card2_freq"]
    for c in ("C1", "C13", "C14", "V45", "V87", "V201"):
        out[c] = pd.to_numeric(dev_df[c], errors="coerce").astype(np.float64)
    for d in ("D1", "D10", "D15"):
        raw_d = pd.to_numeric(dev_df[d], errors="coerce").to_numpy(dtype=np.float64)
        out[d] = pd.Series(raw_d, index=out.index, dtype=np.float64)
        out[f"{d}_missing"] = pd.Series(np.isnan(raw_d).astype(np.float64), index=out.index, dtype=np.float64)
    out["cat__M4_freq"] = freq_df["cat__M4_freq"]
    out["cat__M6_freq"] = freq_df["cat__M6_freq"]

    return out, encoders
