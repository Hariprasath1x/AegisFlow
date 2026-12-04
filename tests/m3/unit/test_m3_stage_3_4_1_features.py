"""Focused unit tests for AegisFlow M3 Stage 3.4.1 feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aegis_ml.features.stage_3_4_1_features import (
    BASELINE_22_V1,
    IEEE_BENCHMARK_V1,
    PRODUCTION_MAPPABLE_V1,
    apply_frequency_encoders,
    build_stage_3_4_1_candidate_columns,
    compute_amount_cents,
    compute_email_p_r_match,
    compute_strictly_prior_entity_stats,
    feature_manifest,
    fit_frequency_encoders,
)
from aegis_ml.training.matrix import feature_names as baseline_feature_names


def test_baseline_22_immutability_and_manifest_consistency():
    assert BASELINE_22_V1 == list(baseline_feature_names(active_only=True))
    assert len(BASELINE_22_V1) == 22
    m1 = feature_manifest("production_mappable_v1", PRODUCTION_MAPPABLE_V1)
    m2 = feature_manifest("production_mappable_v1", PRODUCTION_MAPPABLE_V1)
    assert m1 == m2
    assert m1["count"] == 6
    m_bench = feature_manifest("ieee_benchmark_v1", IEEE_BENCHMARK_V1)
    assert m_bench["count"] == 16


def test_strictly_prior_entity_stats_cold_start_equal_ts_and_no_future_leak():
    ts = pd.to_datetime(
        [
            "2026-01-01 00:00:00Z",
            "2026-01-01 00:00:00Z",  # equal timestamp
            "2026-01-01 01:00:00Z",
            "2026-01-01 02:00:00Z",
        ]
    )
    df = pd.DataFrame({
        "transaction_id": ["tx_b", "tx_a", "tx_c", "tx_d"],
        "benchmark_entity_id": ["e1", "e1", "e1", "e2"],
        "ts": ts,
        "amount": [100.0, 50.0, 150.0, 200.0],
        "is_fraud": [0, 1, 0, 1],
    })
    res1 = compute_strictly_prior_entity_stats(df)
    # Strict PIT (ts < t): both tx_a and tx_b at 00:00:00Z must have cold-start state
    # Row 1 (tx_a): cold start -> count=0, ratio=NaN
    assert res1.loc[1, "prior_txn_count"] == 0.0
    assert np.isnan(res1.loc[1, "amount_to_prior_mean_ratio"])
    # Row 0 (tx_b): equal timestamp -> also cold start (count=0, ratio=NaN)
    assert res1.loc[0, "prior_txn_count"] == 0.0
    assert np.isnan(res1.loc[0, "amount_to_prior_mean_ratio"])
    # Row 2 (tx_c): prior is tx_a(50) + tx_b(100), mean=75 -> count=2, ratio=150/75=2.0
    assert res1.loc[2, "prior_txn_count"] == 2.0
    assert res1.loc[2, "amount_to_prior_mean_ratio"] == pytest.approx(2.0)
    # Row 3 (tx_d, entity e2): cold start -> count=0, ratio=NaN
    assert res1.loc[3, "prior_txn_count"] == 0.0
    assert np.isnan(res1.loc[3, "amount_to_prior_mean_ratio"])

    # Determinism & no future contamination: changing future tx_c amount cannot alter tx_a/tx_b
    df_future_mod = df.copy()
    df_future_mod.loc[2, "amount"] = 99999.0
    res2 = compute_strictly_prior_entity_stats(df_future_mod)
    assert np.isnan(res2.loc[0, "amount_to_prior_mean_ratio"])
    assert res2.loc[0, "prior_txn_count"] == 0.0
    assert res2.loc[1, "prior_txn_count"] == 0.0


def test_amount_cents_and_email_match_three_states():
    cents = compute_amount_cents(pd.Series([10.0, 10.99, 25.50, 0.25]))
    np.testing.assert_allclose(cents, [0.0, 99.0, 50.0, 25.0])

    p = pd.Series(["gmail.com", "gmail.com", "yahoo.com", None])
    r = pd.Series(["GMAIL.COM", "yahoo.com", None, "gmail.com"])
    match = compute_email_p_r_match(p, r)
    # match=2.0, mismatch=1.0, missing=0.0 (never classify missing as mismatch)
    np.testing.assert_allclose(match, [2.0, 1.0, 0.0, 0.0])


def test_frequency_encoders_fit_scope_and_unknown_fallback():
    df_fit = pd.DataFrame({"card3": ["150", "150", "185", None]})
    enc = fit_frequency_encoders(df_fit, ["card3"])
    assert enc["card3"]["150"] == pytest.approx(0.5)
    assert enc["card3"]["185"] == pytest.approx(0.25)

    df_val = pd.DataFrame({"card3": ["150", "999_unseen", None]})
    out = apply_frequency_encoders(df_val, enc, {"card3": "cat__card3_freq"})
    assert out["cat__card3_freq"].tolist() == [pytest.approx(0.5), 0.0, 0.0]


def test_candidate_columns_missingness_and_negative_d_preserved():
    n = 6
    dev_df = pd.DataFrame({
        "transaction_id": [f"t{i}" for i in range(n)],
        "benchmark_entity_id": ["e1"] * n,
        "ts": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC"),
        "amount": [10.0, 20.5, 30.0, 40.0, 50.0, 60.0],
        "has_identity_record": [1, 0, 1, 0, 1, 0],
        "P_emaildomain": ["a.com"] * n,
        "R_emaildomain": ["a.com", None, "b.com", None, "a.com", None],
        "DeviceInfo": ["iOS", "Windows", None, "Linux", "iOS", "Android"],
        "card3": [150.0] * n,
        "card2": [321.0] * n,
        "C1": [1.0] * n,
        "C13": [2.0] * n,
        "C14": [1.0] * n,
        "D1": [0.0, np.nan, 5.0, -10.0, 2.0, 3.0],
        "D10": [np.nan, 1.0, 2.0, 3.0, 4.0, 5.0],
        "D15": [-5.0, 0.0, 10.0, np.nan, 1.0, 2.0],
        "V45": [1.0, np.nan, 1.0, 2.0, 1.0, 1.0],
        "V87": [1.0] * n,
        "V201": [np.nan] * n,
        "M4": ["M0", "M1", "M0", None, "M2", "M0"],
        "M6": ["T", "F", None, "T", "F", "T"],
    })
    fit_mask = np.array([True, True, True, True, False, False])
    out, _ = build_stage_3_4_1_candidate_columns(dev_df, fit_mask=fit_mask)
    assert len(out) == n
    assert list(out.index) == list(dev_df.index)
    # Negative D values and NaN preserved; missingness indicators explicit
    assert out.loc[3, "D1"] == -10.0
    assert out.loc[1, "D1_missing"] == 1.0
    assert out.loc[0, "D1_missing"] == 0.0
    assert np.isnan(out.loc[1, "V45"])
    # Unseen DeviceInfo ("Android" only in non-fit row 5) gets 0.0 fallback
    assert out.loc[5, "cat__device_info_freq"] == 0.0
