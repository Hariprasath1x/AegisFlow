"""Focused unit tests for AegisFlow M3 Stage 3.4.2 Track A behavioral features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aegis_ml.features.stage_3_4_1_features import ABLATION_FEATURE_SETS, feature_manifest
from aegis_ml.features.stage_3_4_2_features import (
    A4_BASELINE_FEATURES,
    STAGE_3_4_2_FEATURE_SETS,
    STAGE_3_4_2_NEW_FEATURES,
    compute_stage_3_4_2_behavioral_features,
)


def test_a4_baseline_immutability_and_manifest_order():
    assert A4_BASELINE_FEATURES == list(ABLATION_FEATURE_SETS["A4_production_mappable_v1"])
    assert len(A4_BASELINE_FEATURES) == 28
    assert len(STAGE_3_4_2_NEW_FEATURES) == 6
    m1 = feature_manifest("A4_v2_all_behavioral", STAGE_3_4_2_FEATURE_SETS["A4_v2_all_behavioral"])
    m2 = feature_manifest("A4_v2_all_behavioral", STAGE_3_4_2_FEATURE_SETS["A4_v2_all_behavioral"])
    assert m1 == m2
    assert m1["count"] == 34


def test_strictly_prior_windows_30d_boundary_and_minor_units():
    # t0 = day 0, t1 = day 1, t2 = day 30 (t0 evicted from 30d window!), t3 = day 30 + 30m (within 1h of t2)
    ts = pd.to_datetime([
        "2026-01-01 00:00:00Z",
        "2026-01-02 00:00:00Z",
        "2026-01-31 00:00:00Z",  # exactly 30 days after t0 -> t0 evicted, t1 retained (29d ago)
        "2026-01-31 00:30:00Z",  # 30m after t2 -> t2 in 1h & 7d & 30d; t1 in 30d only
    ])
    df = pd.DataFrame({
        "transaction_id": ["tx0", "tx1", "tx2", "tx3"],
        "benchmark_entity_id": ["e1", "e1", "e1", "e1"],
        "ts": ts,
        "amount": [10.25, 20.50, 30.00, 60.00],
    })
    out = compute_stage_3_4_2_behavioral_features(df)

    # tx0: cold start
    assert out.loc[0, "prior_velocity_ratio_1h_to_7d"] == 0.0
    assert out.loc[0, "prior_txn_count_30d"] == 0.0
    assert out.loc[0, "prior_amount_sum_minor_30d"] == 0.0
    assert pd.isna(out.loc[0, "prior_amount_mean_30d"])
    assert pd.isna(out.loc[0, "prior_amount_std"])
    assert pd.isna(out.loc[0, "amount_to_prior_max_ratio"])

    # tx1: only tx0 (10.25) is prior, 24h ago -> in 7d & 30d, not 1h; std still NaN (count=1 < 2)
    assert out.loc[1, "prior_velocity_ratio_1h_to_7d"] == 0.0
    assert out.loc[1, "prior_txn_count_30d"] == 1.0
    assert out.loc[1, "prior_amount_sum_minor_30d"] == 1025.0
    assert out.loc[1, "prior_amount_mean_30d"] == pytest.approx(10.25)
    assert pd.isna(out.loc[1, "prior_amount_std"])
    assert out.loc[1, "amount_to_prior_max_ratio"] == pytest.approx(20.50 / 10.25)

    # tx2: tx0 (exactly 30d ago) is EVICTED from 30d window; tx1 (29d ago) is RETAINED
    assert out.loc[2, "prior_txn_count_30d"] == 1.0
    assert out.loc[2, "prior_amount_sum_minor_30d"] == 2050.0
    assert out.loc[2, "prior_amount_mean_30d"] == pytest.approx(20.50)
    # Welford std uses ALL strictly prior history (tx0=10.25, tx1=20.50) -> sample std = sqrt(((5.125)^2*2)/1) = 7.2478445
    assert out.loc[2, "prior_amount_std"] == pytest.approx(np.std([10.25, 20.50], ddof=1))
    assert out.loc[2, "amount_to_prior_max_ratio"] == pytest.approx(30.00 / 20.50)

    # tx3: 30m after tx2 -> 1h prior = 1 (tx2), 7d prior = 1 (tx2) -> ratio = 1.0; 30d prior = tx1 + tx2
    assert out.loc[3, "prior_velocity_ratio_1h_to_7d"] == pytest.approx(1.0)
    assert out.loc[3, "prior_txn_count_30d"] == 2.0
    assert out.loc[3, "prior_amount_sum_minor_30d"] == 5050.0
    assert out.loc[3, "prior_amount_mean_30d"] == pytest.approx(25.25)
    assert out.loc[3, "amount_to_prior_max_ratio"] == pytest.approx(60.00 / 30.00)


def test_equal_timestamps_entity_isolation_zero_variance_and_ordering():
    ts = pd.to_datetime([
        "2026-01-01 00:00:00Z",
        "2026-01-01 00:00:00Z",
        "2026-01-01 00:05:00Z",
        "2026-01-01 00:10:00Z",
    ])
    # Unsorted row order + two entities
    df = pd.DataFrame({
        "transaction_id": ["tx_b", "tx_a", "tx_c", "tx_other"],
        "benchmark_entity_id": ["e1", "e1", "e1", "e2"],
        "ts": ts,
        "amount": [100.0, 100.0, 100.0, 500.0],
    }, index=[10, 20, 30, 40])

    out = compute_stage_3_4_2_behavioral_features(df)
    assert list(out.index) == [10, 20, 30, 40]
    # Strict PIT (ts < t): at 00:00:00Z both tx_a (idx 20) and tx_b (idx 10) see 0 prior state
    assert out.loc[20, "prior_txn_count_30d"] == 0.0
    assert out.loc[10, "prior_txn_count_30d"] == 0.0
    assert out.loc[20, "prior_amount_sum_minor_30d"] == 0.0
    assert out.loc[10, "prior_amount_sum_minor_30d"] == 0.0
    assert out.loc[20, "prior_velocity_ratio_1h_to_7d"] == 0.0
    assert out.loc[10, "prior_velocity_ratio_1h_to_7d"] == 0.0
    assert pd.isna(out.loc[20, "prior_amount_std"])
    assert pd.isna(out.loc[10, "prior_amount_std"])
    # Zero variance at tx_c (idx 30): two prior txns both 100.0 -> std == 0.0
    assert out.loc[30, "prior_txn_count_30d"] == 2.0
    assert out.loc[30, "prior_amount_std"] == 0.0
    # Entity e2 isolated from e1
    assert out.loc[40, "prior_txn_count_30d"] == 0.0
    assert pd.isna(out.loc[40, "prior_amount_std"])

    # No future leakage & reproducibility
    df_fut = df.copy()
    df_fut.loc[30, "amount"] = 999999.0
    out_fut = compute_stage_3_4_2_behavioral_features(df_fut)
    pd.testing.assert_frame_equal(out.loc[[10, 20, 40]], out_fut.loc[[10, 20, 40]])


def test_equal_timestamp_pit_invariants_and_permutations():
    """Verify all 12 equal-timestamp PIT regression invariants."""
    t0 = pd.Timestamp("2026-01-01 00:00:00Z")
    t1 = pd.Timestamp("2026-01-01 00:05:00Z")
    t2 = pd.Timestamp("2026-01-01 02:00:00Z")
    t3 = pd.Timestamp("2026-01-09 00:00:00Z")  # 8 days after t0 (> 7d, <= 30d)
    t4 = pd.Timestamp("2026-02-05 00:00:00Z")  # 35 days after t0 (> 30d)

    # Burst at t0 (3 equal-ts txns), burst at t1 (2 equal-ts txns), plus later timestamps & entity e2
    amounts_list = [300.0, 100.0, 200.0, 500.0, 400.0, 600.0, 700.0, 800.0, 999.0, 888.0]
    df = pd.DataFrame({
        "transaction_id": ["tx_3", "tx_1", "tx_2", "tx_5", "tx_4", "tx_6", "tx_7", "tx_8", "other_1", "other_2"],
        "benchmark_entity_id": ["e1"] * 8 + ["e2", "e2"],
        "ts": [t0, t0, t0, t1, t1, t2, t3, t4, t0, t1],
        "amount": amounts_list,
    })
    out = compute_stage_3_4_2_behavioral_features(df)

    # 1 & 2: Cold-start equal timestamps & non-cold-start equal timestamps
    # At t0 (indices 0, 1, 2): all 3 see 0 prior state
    for idx in [0, 1, 2]:
        assert out.loc[idx, "prior_txn_count_30d"] == 0.0
        assert out.loc[idx, "prior_amount_sum_minor_30d"] == 0.0
        assert pd.isna(out.loc[idx, "prior_amount_mean_30d"])
        assert out.loc[idx, "prior_velocity_ratio_1h_to_7d"] == 0.0
        assert pd.isna(out.loc[idx, "prior_amount_std"])
        assert pd.isna(out.loc[idx, "amount_to_prior_max_ratio"])

    # At t1 (indices 3, 4): both see all 3 t0 txns (100, 200, 300), never each other
    expected_std_t0 = float(np.std([100.0, 200.0, 300.0], ddof=1))
    for idx in [3, 4]:
        assert out.loc[idx, "prior_txn_count_30d"] == 3.0
        assert out.loc[idx, "prior_amount_sum_minor_30d"] == pytest.approx(60000.0)
        assert out.loc[idx, "prior_amount_mean_30d"] == pytest.approx(200.0)
        assert out.loc[idx, "prior_velocity_ratio_1h_to_7d"] == pytest.approx(1.0)
        assert out.loc[idx, "prior_amount_std"] == pytest.approx(expected_std_t0)
        assert out.loc[idx, "amount_to_prior_max_ratio"] == pytest.approx(amounts_list[idx] / 300.0)

    # 3: All 3 at t0 + 2 at t1 = 5 prior txns visible at t2 (2h after t0 -> 1h window empty, 7d/30d have 5)
    assert out.loc[5, "prior_txn_count_30d"] == 5.0
    assert out.loc[5, "prior_amount_sum_minor_30d"] == pytest.approx(150000.0)
    assert out.loc[5, "prior_amount_mean_30d"] == pytest.approx(300.0)
    assert out.loc[5, "prior_velocity_ratio_1h_to_7d"] == pytest.approx(0.0)
    assert out.loc[5, "amount_to_prior_max_ratio"] == pytest.approx(600.0 / 500.0)

    # 4: At t3 (8 days after t0/t1/t2): 7d window empty, 30d window has all 6 prior txns
    assert out.loc[6, "prior_txn_count_30d"] == 6.0
    assert out.loc[6, "prior_amount_sum_minor_30d"] == pytest.approx(210000.0)
    assert out.loc[6, "prior_velocity_ratio_1h_to_7d"] == 0.0

    # 5: At t4 (35 days after t0..t2, 27 days after t3): 30d window has only t3 (count=1, sum_minor=70000),
    # while expanding Welford std and expanding prior_max include all 7 prior txns (100..700, max=700)
    assert out.loc[7, "prior_txn_count_30d"] == 1.0
    assert out.loc[7, "prior_amount_sum_minor_30d"] == pytest.approx(70000.0)
    assert out.loc[7, "prior_amount_std"] == pytest.approx(float(np.std([100, 200, 300, 400, 500, 600, 700], ddof=1)))
    assert out.loc[7, "amount_to_prior_max_ratio"] == pytest.approx(800.0 / 700.0)

    # 6: Reversing transaction_id order produces identical feature values
    df_rev_id = df.copy()
    df_rev_id["transaction_id"] = [f"zz_{i}" for i in range(len(df) - 1, -1, -1)]
    out_rev_id = compute_stage_3_4_2_behavioral_features(df_rev_id)
    pd.testing.assert_frame_equal(out, out_rev_id)

    # 7: Reversing DataFrame row order produces identical per-row values when aligned by original index
    df_rev_rows = df.iloc[::-1].copy()
    out_rev_rows = compute_stage_3_4_2_behavioral_features(df_rev_rows).sort_index()
    pd.testing.assert_frame_equal(out, out_rev_rows)


def test_welford_minor_unit_parity_with_m2_offline():
    """Verify B3 prior_amount_std matches M2 offline._compute_account_stats minor-unit Welford."""
    from aegis_ml.features.offline import _compute_account_stats

    amounts = [12.34, 56.78, 9.01, 250.00]
    ts = pd.to_datetime([
        "2026-01-01 00:00:00Z",
        "2026-01-01 00:10:00Z",
        "2026-01-01 00:20:00Z",
        "2026-01-01 00:30:00Z",
    ])
    df_342 = pd.DataFrame({
        "transaction_id": ["t1", "t2", "t3", "t4"],
        "benchmark_entity_id": ["acc_1"] * 4,
        "ts": ts,
        "amount": amounts,
    })
    out_342 = compute_stage_3_4_2_behavioral_features(df_342)

    df_m2 = pd.DataFrame({
        "transaction_id": ["t1", "t2", "t3", "t4"],
        "account_id": ["acc_1"] * 4,
        "ts": ts,
        "amount_minor": [round(a * 100) for a in amounts],
    })
    m2_stats = _compute_account_stats(df_m2)
    zscores = m2_stats["amount_zscore"]
    std_arr = out_342["prior_amount_std"].to_numpy(dtype=np.float64)

    for idx in range(len(amounts)):
        if idx < 2:
            assert np.isnan(std_arr[idx])
            assert zscores[idx] == 0.0
        else:
            prior_mean = float(np.mean(amounts[:idx]))
            z_from_342 = (amounts[idx] - prior_mean) / float(std_arr[idx])
            assert z_from_342 == pytest.approx(zscores[idx], rel=1e-9, abs=1e-12)
