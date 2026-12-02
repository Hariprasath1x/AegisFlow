"""Phase 7 tests: `mvp_prod_v2_core` canonical contract, online/offline feature parity,
`core_train` pipeline, compatibility gate, and registry metadata (ADR-0006 §§7, 12).
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import pytest
import redis

from aegis_ml.features.prod_contract import (
    FEATURE_SCHEMA_VERSION,
    MVP_PROD_V2_CORE_FEATURES,
    TRAINING_MANIFEST,
    build_core_matrix,
    compute_online_core_features,
    frequency_encoding_sha256,
    prod_feature_manifest,
    validate_model_manifest_compatibility,
)
from aegis_ml.training import registry, train_fraud
from ingestion import config
from ingestion.schemas import TransactionIn


REDIS_URL = os.getenv("REDIS_URL", config.REDIS_URL)


@pytest.fixture(scope="module")
def real_redis():
    client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    try:
        client.ping()
    except Exception as exc:
        pytest.skip(f"Redis unavailable ({exc}); skipping online/offline parity test.")
    return client


def test_mvp_prod_v2_core_contract_and_compatibility_gate():
    expected_23 = (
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
        "amount",
        "log_amount",
        "amount_cents",
        "cat__channel",
        "prior_txn_count",
        "amount_to_prior_mean_ratio",
        "prior_velocity_ratio_1h_to_7d",
        "prior_amount_std",
        "amount_to_prior_max_ratio",
    )
    assert len(MVP_PROD_V2_CORE_FEATURES) == 23
    assert MVP_PROD_V2_CORE_FEATURES == expected_23
    assert len(set(MVP_PROD_V2_CORE_FEATURES)) == 23

    m = prod_feature_manifest()
    assert m["feature_schema_version"] == "mvp_prod_v2_core"
    assert m["training_manifest"] == "core_train"
    assert m["count"] == 23
    assert m["features"] == list(expected_23)
    assert len(m["manifest_sha256"]) == 64

    # Compatibility gate passes on exact match
    validate_model_manifest_compatibility(
        {
            "feature_schema_version": m["feature_schema_version"],
            "manifest_sha256": m["manifest_sha256"],
            "feature_names": list(m["features"]),
        },
        m,
    )

    # Fails closed on version, sha256, or order mismatch
    with pytest.raises(ValueError, match="feature_schema_version"):
        validate_model_manifest_compatibility(
            {"feature_schema_version": "other", "manifest_sha256": m["manifest_sha256"], "feature_names": m["features"]},
            m,
        )
    with pytest.raises(ValueError, match="manifest_sha256"):
        validate_model_manifest_compatibility(
            {"feature_schema_version": FEATURE_SCHEMA_VERSION, "manifest_sha256": "deadbeef", "feature_names": m["features"]},
            m,
        )
    shuffled = list(m["features"])
    shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
    with pytest.raises(ValueError, match="feature_names"):
        validate_model_manifest_compatibility(
            {"feature_schema_version": FEATURE_SCHEMA_VERSION, "manifest_sha256": m["manifest_sha256"], "feature_names": shuffled},
            m,
        )


def test_online_offline_parity_all_23_features_real_redis(real_redis):
    acc_1 = uuid4()
    acc_2 = uuid4()
    dev_1 = uuid4()
    dev_2 = uuid4()
    t0 = datetime(2026, 7, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Deterministic sequence spanning cold-start, 1-prior, multi-prior, window boundaries, and device sharing
    events = [
        (uuid4(), acc_1, dev_1, t0, Decimal("10.25"), "card"),
        (uuid4(), acc_2, dev_1, t0 + timedelta(seconds=30), Decimal("50.00"), "transfer"),
        (uuid4(), acc_1, dev_1, t0 + timedelta(seconds=45), Decimal("20.50"), "card"),
        (uuid4(), acc_1, dev_2, t0 + timedelta(minutes=2), Decimal("30.75"), "wallet"),
        (uuid4(), acc_1, dev_1, t0 + timedelta(days=2), Decimal("15.00"), "card"),
    ]

    owned_keys = [
        *(f"feat:acct:{acc}" for acc in (acc_1, acc_2)),
        *(f"vel:acct:{acc}:{win}" for acc in (acc_1, acc_2) for win in ("1m", "1h", "24h", "7d")),
        *(f"dist:acct:{acc}:{dim}" for acc in (acc_1, acc_2) for dim in ("dev", "ip")),
        *(f"share:dev:{dev}" for dev in (dev_1, dev_2)),
        *(f"seen:txn:{tid}" for tid, *_ in events),
    ]
    real_redis.delete(*owned_keys)

    df = pd.DataFrame(
        [
            {
                "transaction_id": str(tid),
                "account_id": str(acc),
                "device_id": str(dev),
                "ts": ts,
                "amount": float(amt),
                "channel": ch,
            }
            for tid, acc, dev, ts, amt, ch in events
        ]
    )
    channel_map = {"channel": {"card": 0.6, "transfer": 0.2, "wallet": 0.2}}
    X_off, _ = build_core_matrix(df, mapping=channel_map)
    assert list(X_off.columns) == list(MVP_PROD_V2_CORE_FEATURES)

    # Track exact committed Welford state + prior 1h/7d counts per account strictly before each event
    w_state: dict[UUID, dict[str, Any]] = {}
    prior_ts_hist: dict[UUID, list[datetime]] = {}

    try:
        for idx, (tid, acc, dev, ts, amt, ch) in enumerate(events):
            txn = TransactionIn(
                id=tid,
                ts=ts,
                account_id=acc,
                device_id=dev,
                amount=amt,
                currency="INR",
                channel=ch,
                counterparty_id=acc_1 if ch == "transfer" else None,
            )
            st = w_state.get(acc, {"w_count": 0, "w_mean_minor": 0.0, "w_m2_minor": 0.0, "max_amt_minor": 0})
            hist = prior_ts_hist.get(acc, [])
            p_1h = sum(1 for pt in hist if (ts - pt).total_seconds() < 3_600)
            p_7d = sum(1 for pt in hist if (ts - pt).total_seconds() < 7 * 86_400)

            on_feats = compute_online_core_features(
                real_redis,
                txn,
                channel_mapping=channel_map["channel"],
                committed_state=st,
                prior_vel_1h_count=p_1h,
                prior_vel_7d_count=p_7d,
            )
            assert list(on_feats.keys()) == list(MVP_PROD_V2_CORE_FEATURES)

            off_row = X_off.iloc[idx]
            for col in MVP_PROD_V2_CORE_FEATURES:
                ov = on_feats[col]
                fv = float(off_row[col])
                if math.isnan(ov) and math.isnan(fv):
                    continue
                assert math.isclose(ov, fv, rel_tol=1e-9, abs_tol=1e-9), (
                    f"Parity mismatch at row {idx} col={col}: online={ov} vs offline={fv}"
                )

            # Advance committed behavioral state after scoring (simulating PG Txn 2 seal)
            minor = int(amt * 100)
            wc = st["w_count"] + 1
            old_m = st["w_mean_minor"]
            d1 = minor - old_m
            new_m = old_m + d1 / wc
            d2 = minor - new_m
            w_state[acc] = {
                "w_count": wc,
                "w_mean_minor": new_m,
                "w_m2_minor": st["w_m2_minor"] + d1 * d2,
                "max_amt_minor": max(st["max_amt_minor"], minor),
            }
            prior_ts_hist.setdefault(acc, []).append(ts)
    finally:
        real_redis.delete(*owned_keys)


def test_offline_core_matrix_timestamp_ties_pit_and_ordering():
    acc = "acct-tie-1"
    t0 = datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)
    t_tie = t0 + timedelta(minutes=5)
    t_future = t0 + timedelta(minutes=10)

    df = pd.DataFrame(
        [
            {"transaction_id": "t0", "account_id": acc, "device_id": "d1", "ts": t0, "amount": 10.0, "channel": "card"},
            {"transaction_id": "t1a", "account_id": acc, "device_id": "d1", "ts": t_tie, "amount": 20.0, "channel": "card"},
            {"transaction_id": "t1b", "account_id": acc, "device_id": "d1", "ts": t_tie, "amount": 40.0, "channel": "card"},
            {"transaction_id": "t2", "account_id": acc, "device_id": "d1", "ts": t_future, "amount": 80.0, "channel": "card"},
        ]
    )
    X, mapping = build_core_matrix(df)
    # Cold start at t0
    assert X.iloc[0]["prior_txn_count"] == 0.0
    assert math.isnan(X.iloc[0]["amount_to_prior_mean_ratio"])

    # Simultaneous t1a and t1b see identical strictly prior behavioral state (only t0)
    assert X.iloc[1]["prior_txn_count"] == 1.0
    assert X.iloc[2]["prior_txn_count"] == 1.0
    assert math.isclose(X.iloc[1]["amount_to_prior_mean_ratio"], 2.0)
    assert math.isclose(X.iloc[2]["amount_to_prior_mean_ratio"], 4.0)

    # Shuffled input produces identical aligned values (no future leakage)
    df_shuf = df.iloc[[3, 1, 0, 2]].copy()
    X_shuf, _ = build_core_matrix(df_shuf, mapping=mapping)
    X_realigned = X_shuf.loc[df.index]
    pd.testing.assert_frame_equal(X, X_realigned, check_exact=False, atol=1e-12)


def test_core_train_prepare_and_registry_metadata_no_leakage(tmp_path):
    # Deterministic synthetic dataset spanning train + test weeks with mature rows
    rng = np.random.default_rng(42)
    n = 400
    t_start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ts_list = [t_start + timedelta(hours=int(i * 6)) for i in range(n)]
    df = pd.DataFrame(
        {
            "transaction_id": [f"tx-{i}" for i in range(n)],
            "ts": ts_list,
            "amount": rng.uniform(5.0, 250.0, size=n).round(2),
            "channel": rng.choice(["card", "transfer", "wallet"], size=n, p=[0.6, 0.3, 0.1]),
            "account_id": [f"acct-{i % 25}" for i in range(n)],
            "device_id": [f"dev-{i % 30}" for i in range(n)],
            "is_fraud": rng.choice([0, 1], size=n, p=[0.85, 0.15]),
        }
    )
    params = {
        "train_weeks": 12,
        "test_weeks": 2,
        "embargo_hours": 24,
        "label_horizon_days": 30,
        "val_fraction": 0.15,
        "calibration_fraction": 0.15,
        "feature_manifest": FEATURE_SCHEMA_VERSION,
        "entity_column": "account_id",
    }
    prepared = train_fraud.prepare(params, df=df)
    assert list(prepared["X_fit"].columns) == list(MVP_PROD_V2_CORE_FEATURES)
    assert list(prepared["X_test"].columns) == list(MVP_PROD_V2_CORE_FEATURES)
    assert "is_fraud" not in prepared["X_fit"].columns
    assert list(prepared["mapping"].keys()) == ["channel"]

    # Registry metadata logs feature_schema_version, manifest_sha256, and training_manifest
    import mlflow

    mlflow.set_tracking_uri(f"file://{tmp_path / 'mlruns'}")
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = KeyError("missing")

    dummy_model = MagicMock()
    dummy_cal = MagicMock()
    dummy_cal.iso = MagicMock()
    manifest_meta = prod_feature_manifest()
    reg_meta = {
        "feature_schema_version": manifest_meta["feature_schema_version"],
        "training_manifest": TRAINING_MANIFEST,
        "manifest_sha256": manifest_meta["manifest_sha256"],
        "frequency_encoding_sha256": frequency_encoding_sha256(prepared["mapping"]),
    }

    with mlflow.start_run(run_name="test-core-reg") as run:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mlflow.sklearn, "log_model", lambda *a, **kw: None)
            reg_mv = MagicMock()
            reg_mv.version = "1"
            mp.setattr(mlflow, "register_model", lambda *a, **kw: reg_mv)
            dec = registry.register_candidate(
                run.info.run_id,
                dummy_model,
                dummy_cal,
                list(MVP_PROD_V2_CORE_FEATURES),
                {"pr_auc": 0.72, "recall_at_1pct_fpr": 0.65},
                client=client,
                frequency_encoding=prepared["mapping"],
                metadata=reg_meta,
            )
    assert dec.changed is True
    tag_calls = {c.args[2]: c.args[3] for c in client.set_model_version_tag.call_args_list}
    assert tag_calls["feature_schema_version"] == "mvp_prod_v2_core"
    assert tag_calls["training_manifest"] == "core_train"
    assert tag_calls["manifest_sha256"] == manifest_meta["manifest_sha256"]
