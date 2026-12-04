"""AegisFlow M3 Stage 3.4.2 (Track A): Production-Mappable Behavioral Feature Expansion.

Extends A4_production_mappable_v1 (28 features) with strictly prior behavioral features:
- F13: prior_velocity_ratio_1h_to_7d (short-window concentration ratio: prior_count_1h / prior_count_7d; 0.0 on cold start)
- B2:  prior_txn_count_30d, prior_amount_sum_minor_30d, prior_amount_mean_30d (30d rolling, integer minor units)
- B3:  prior_amount_std (Welford pre-update sample std in major units, ddof=1, min_history >= 2, NaN if < 2; M2 parity = sqrt(w_M2 / (n - 1)) / 100)
- B4:  amount_to_prior_max_ratio (current amount / strictly prior max amount, NaN on cold start)

Uses timestamp-grouped processing (ts < t strictly) so simultaneous transactions at timestamp t
never consume one another's state. Preserves A4_production_mappable_v1 and F03 NaN contracts.
No benchmark-only IEEE-CIS Vesta fields (C/D/V/M/card2/card3) are used.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np
import pandas as pd

from .stage_3_4_1_features import (
    ABLATION_FEATURE_SETS,
    BASELINE_22_V1,
    PRODUCTION_MAPPABLE_V1,
    feature_manifest,
)

A4_BASELINE_FEATURES: list[str] = list(ABLATION_FEATURE_SETS["A4_production_mappable_v1"])

STAGE_3_4_2_NEW_FEATURES: list[str] = [
    "prior_velocity_ratio_1h_to_7d",   # F13
    "prior_txn_count_30d",             # B2a
    "prior_amount_sum_minor_30d",      # B2b (integer minor units)
    "prior_amount_mean_30d",           # B2c (major units, NaN if prior_txn_count_30d == 0)
    "prior_amount_std",                # B3 (Welford sample std, NaN if prior_count < 2)
    "amount_to_prior_max_ratio",       # B4 (NaN on cold start)
]

STAGE_3_4_2_FEATURE_SETS: dict[str, list[str]] = {
    "A4_baseline": A4_BASELINE_FEATURES,
    "A4_plus_F13_velocity_ratio": A4_BASELINE_FEATURES + ["prior_velocity_ratio_1h_to_7d"],
    "A4_plus_B2_30d_rolling": A4_BASELINE_FEATURES + [
        "prior_txn_count_30d",
        "prior_amount_sum_minor_30d",
        "prior_amount_mean_30d",
    ],
    "A4_plus_B3_dispersion": A4_BASELINE_FEATURES + ["prior_amount_std"],
    "A4_plus_B4_prior_max_ratio": A4_BASELINE_FEATURES + ["amount_to_prior_max_ratio"],
    "A4_v2_all_behavioral": A4_BASELINE_FEATURES + STAGE_3_4_2_NEW_FEATURES,
}

WINDOW_1H_S = 3_600
WINDOW_7D_S = 7 * 86_400
WINDOW_30D_S = 30 * 86_400
WINDOW_1H_US = WINDOW_1H_S * 1_000_000
WINDOW_7D_US = WINDOW_7D_S * 1_000_000
WINDOW_30D_US = WINDOW_30D_S * 1_000_000


def compute_stage_3_4_2_behavioral_features(
    df: pd.DataFrame,
    entity_col: str = "benchmark_entity_id",
    ts_col: str = "ts",
    id_col: str = "transaction_id",
    amount_col: str = "amount",
) -> pd.DataFrame:
    """Compute strictly prior behavioral features (include_current=False) deterministically.

    Orders events by (ts, transaction_id, original_position), maintains per-entity
    deques for 1h/7d/30d windows and Welford/max accumulators, and restores original
    row ordering. Uses integer minor units (cents) for monetary rolling sums.
    """
    n = len(df)
    cols = list(STAGE_3_4_2_NEW_FEATURES)
    if n == 0:
        empty: dict[str, np.ndarray] = {}
        for c in cols:
            if c in ("prior_txn_count_30d", "prior_amount_sum_minor_30d"):
                empty[c] = np.array([], dtype=np.int64)
            else:
                empty[c] = np.array([], dtype=float)
        return pd.DataFrame(empty, index=df.index)

    ts_ns = pd.to_datetime(df[ts_col], utc=True).dt.as_unit("ns").astype("int64")
    ts_us = (ts_ns // 1_000).to_numpy(dtype=np.int64)
    amt_arr = pd.to_numeric(df[amount_col], errors="coerce").to_numpy(dtype=float)

    work = pd.DataFrame({
        "_pos": np.arange(n, dtype=np.int64),
        "_ent": df[entity_col].astype(str).to_numpy(),
        "_ts_ns": ts_ns.to_numpy(),
        "_ts_us": ts_us,
        "_amt": amt_arr,
    })
    work = work.sort_values(["_ts_ns", "_pos"], kind="mergesort")

    vel_ratio = np.zeros(n, dtype=float)
    cnt_30d = np.zeros(n, dtype=np.int64)
    sum_minor_30d = np.zeros(n, dtype=np.int64)
    mean_30d = np.full(n, np.nan, dtype=float)
    amt_std = np.full(n, np.nan, dtype=float)
    max_ratio = np.full(n, np.nan, dtype=float)

    q_1h: dict[str, deque[int]] = {}
    q_7d: dict[str, deque[int]] = {}
    q_30d: dict[str, deque[tuple[int, int]]] = {}
    q_30d_sum: dict[str, int] = {}

    w_count: dict[str, int] = {}
    w_mean: dict[str, float] = {}
    w_m2: dict[str, float] = {}
    ent_max: dict[str, float] = {}

    ents = work["_ent"].to_numpy()
    ts_vals = work["_ts_ns"].to_numpy()
    ts_us_vals = work["_ts_us"].to_numpy()
    amts = work["_amt"].to_numpy()
    positions = work["_pos"].to_numpy()

    i = 0
    while i < n:
        t_curr_ns = ts_vals[i]
        j = i + 1
        while j < n and ts_vals[j] == t_curr_ns:
            j += 1

        # Pass 1: score all rows in timestamp group [i, j) from strictly prior state (ts < t_curr)
        evicted_entities: set[str] = set()
        for k in range(i, j):
            ent = ents[k]
            t_u = int(ts_us_vals[k])
            amt = amts[k]
            pos = positions[k]

            if ent not in evicted_entities:
                dq1 = q_1h.setdefault(ent, deque())
                cutoff_1h_us = t_u - WINDOW_1H_US
                while dq1 and dq1[0] <= cutoff_1h_us:
                    dq1.popleft()

                dq7 = q_7d.setdefault(ent, deque())
                cutoff_7d_us = t_u - WINDOW_7D_US
                while dq7 and dq7[0] <= cutoff_7d_us:
                    dq7.popleft()

                dq30 = q_30d.setdefault(ent, deque())
                s30 = q_30d_sum.get(ent, 0)
                cutoff_30d_us = t_u - WINDOW_30D_US
                while dq30 and dq30[0][0] <= cutoff_30d_us:
                    _, old_minor = dq30.popleft()
                    s30 -= old_minor
                q_30d_sum[ent] = s30
                evicted_entities.add(ent)
            else:
                dq1 = q_1h[ent]
                dq7 = q_7d[ent]
                dq30 = q_30d[ent]
                s30 = q_30d_sum[ent]

            c1 = len(dq1)
            c7 = len(dq7)
            c30 = len(dq30)

            # F13: short-window concentration ratio (prior_count_1h / prior_count_7d)
            vel_ratio[pos] = float(c1 / c7) if c7 > 0 else 0.0

            # B2: 30d strictly prior rolling count (int), minor sum (int), and major mean (float)
            cnt_30d[pos] = int(c30)
            sum_minor_30d[pos] = int(s30)
            if c30 > 0:
                mean_30d[pos] = float((s30 / 100.0) / c30)

            # B3: Welford pre-update sample std (NaN if < 2 prior txns, 0.0 if zero variance)
            wc = w_count.get(ent, 0)
            if wc >= 2:
                m2_val = w_m2.get(ent, 0.0)
                var = max(m2_val / (wc - 1), 0.0)
                amt_std[pos] = float(math.sqrt(var))

            # B4: current amount / strictly prior max amount (NaN on cold start or <= 0 max)
            if wc > 0 and np.isfinite(amt):
                prev_max = ent_max.get(ent, 0.0)
                if prev_max > 0.0:
                    max_ratio[pos] = float(amt / prev_max)

        # Pass 2: update historical state with the complete timestamp group [i, j)
        for k in range(i, j):
            ent = ents[k]
            t_u = int(ts_us_vals[k])
            amt = amts[k]
            if np.isfinite(amt):
                minor = int(round(float(amt) * 100.0))
                q_1h[ent].append(t_u)
                q_7d[ent].append(t_u)
                q_30d[ent].append((t_u, minor))
                q_30d_sum[ent] = q_30d_sum.get(ent, 0) + minor

                wc = w_count.get(ent, 0)
                new_wc = wc + 1
                old_m = w_mean.get(ent, 0.0)
                delta = float(amt) - old_m
                new_m = old_m + delta / new_wc
                delta2 = float(amt) - new_m
                w_count[ent] = new_wc
                w_mean[ent] = new_m
                w_m2[ent] = w_m2.get(ent, 0.0) + delta * delta2

                if wc == 0 or float(amt) > ent_max.get(ent, -math.inf):
                    ent_max[ent] = float(amt)

        i = j

    return pd.DataFrame(
        {
            "prior_velocity_ratio_1h_to_7d": vel_ratio,
            "prior_txn_count_30d": cnt_30d,
            "prior_amount_sum_minor_30d": sum_minor_30d,
            "prior_amount_mean_30d": mean_30d,
            "prior_amount_std": amt_std,
            "amount_to_prior_max_ratio": max_ratio,
        },
        index=df.index,
    )
