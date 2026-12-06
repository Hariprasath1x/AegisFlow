"""Unit tests for B2 (mvp_prod_v2_extended) ingestion and transaction_scorer contracts."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import fakeredis
import numpy as np
import pytest

from aegis_ml.features.prod_contract import (
    EXTENDED_FEATURE_SCHEMA_VERSION,
    FEATURE_SCHEMA_VERSION,
    MVP_PROD_V2_CORE_FEATURES,
    MVP_PROD_V2_EXTENDED_FEATURES,
    frequency_encoding_sha256,
    get_prod_manifest,
)
from ingestion.redis_fencing import account_ptr_key, gen_meta_key
from ingestion.redis_generations import gen_feat_key, gen_vel_key
from ingestion.redis_reader import ActiveGenerationError, assemble_online_core_vector
from ingestion.schemas import TransactionIn

_SCORER_SRC = str(Path(__file__).resolve().parents[3] / "services" / "transaction_scorer" / "src")
if _SCORER_SRC not in sys.path:
    sys.path.insert(0, _SCORER_SRC)

from registry_loader import RegistryLoadError, load_model_bundle  # noqa: E402
from schemas import ScoreRequest, validate_and_build_feature_df  # noqa: E402


class _FakeModel:
    def predict_proba(self, X):
        return np.tile([0.8, 0.2], (len(X), 1))


class _FakeCalibrator:
    def predict(self, scores):
        return np.asarray(scores, dtype=float)


def _seed_active_gen_with_vel_30d(
    r: fakeredis.FakeRedis,
    account_id,
    gen_id: str,
    *,
    vel_30d_members: dict[str, float] | None = None,
    w_count: int = 0,
    w_mean_minor: float = 0.0,
    w_m2_minor: float = 0.0,
    max_amt_minor: int = 0,
) -> None:
    r.hset(account_ptr_key(account_id), mapping={"active_gen": gen_id, "fencing_gen": "1"})
    r.hset(
        gen_meta_key(account_id, gen_id),
        mapping={"account_id": str(account_id).lower(), "generation_id": gen_id, "build_status": "ACTIVE"},
    )
    r.hset(
        gen_feat_key(account_id, gen_id),
        mapping={
            "checkpoint_seq": "1",
            "committed_ts_us": "100000000",
            "w_count": str(w_count),
            "w_mean_minor": str(w_mean_minor),
            "w_m2_minor": str(w_m2_minor),
            "max_amt_minor": str(max_amt_minor),
        },
    )
    if vel_30d_members:
        r.zadd(gen_vel_key(account_id, gen_id, "30d"), vel_30d_members)


# ============================================================================
# A. Extended Online Feature Assembly (FakeRedis + Lupa)
# ============================================================================


def test_b2_extended_online_assembly_vel_30d_and_nan_serialization():
    r = fakeredis.FakeRedis(decode_responses=True)
    acc_id = uuid4()
    now_ts = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    t_in_1 = int((now_ts - timedelta(days=5)).timestamp() * 1_000_000)
    t_in_2 = int((now_ts - timedelta(days=29, hours=23)).timestamp() * 1_000_000)
    t_expired = int((now_ts - timedelta(days=30, seconds=1)).timestamp() * 1_000_000)

    _seed_active_gen_with_vel_30d(
        r,
        acc_id,
        "gen-ext-1",
        vel_30d_members={
            f"{uuid4()}|{t_in_1}|1500": float(t_in_1),
            f"{uuid4()}|{t_in_2}|2500": float(t_in_2),
            f"{uuid4()}|{t_expired}|9999": float(t_expired),  # excluded by (t-30d, t)
        },
        w_count=2,
        w_mean_minor=2000.0,
        w_m2_minor=500000.0,
        max_amt_minor=2500,
    )
    txn = TransactionIn(
        id=uuid4(),
        ts=now_ts,
        account_id=acc_id,
        amount=Decimal("30.00"),
        currency="INR",
        channel="card",
    )

    wire_feats, snap = assemble_online_core_vector(
        r,
        txn,
        channel_mapping={"card": 0.75},
        feature_schema_version=EXTENDED_FEATURE_SCHEMA_VERSION,
    )

    assert tuple(wire_feats.keys()) == MVP_PROD_V2_EXTENDED_FEATURES
    assert len(wire_feats) == 26
    assert snap.prior_txn_count_30d == 2
    assert snap.prior_amount_sum_minor_30d == 4000
    assert wire_feats["prior_txn_count_30d"] == 2
    assert wire_feats["prior_amount_sum_minor_30d"] == 4000
    assert wire_feats["prior_amount_mean_30d"] == pytest.approx(20.0)


def test_b2_extended_online_assembly_empty_history_serializes_nulls():
    r = fakeredis.FakeRedis(decode_responses=True)
    acc_id = uuid4()
    now_ts = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    _seed_active_gen_with_vel_30d(r, acc_id, "gen-empty-1", w_count=0)

    txn = TransactionIn(
        id=uuid4(),
        ts=now_ts,
        account_id=acc_id,
        amount=Decimal("10.00"),
        currency="INR",
        channel="card",
    )
    wire_feats, _snap = assemble_online_core_vector(
        r,
        txn,
        channel_mapping={"card": 0.5},
        feature_schema_version=EXTENDED_FEATURE_SCHEMA_VERSION,
    )

    assert wire_feats["prior_txn_count_30d"] == 0
    assert wire_feats["prior_amount_sum_minor_30d"] == 0
    assert wire_feats["prior_amount_mean_30d"] is None
    assert wire_feats["amount_to_prior_mean_ratio"] is None
    assert wire_feats["prior_amount_std"] is None
    assert wire_feats["amount_to_prior_max_ratio"] is None


@pytest.mark.parametrize(
    "bad_member",
    [
        "missing_delimiters",
        "tid|not_an_int|100",
        "tid|1000000|0",
        "tid|1000000|-500",
    ],
)
def test_b2_malformed_or_non_positive_vel_30d_fails_closed(bad_member: str):
    r = fakeredis.FakeRedis(decode_responses=True)
    acc_id = uuid4()
    now_ts = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    score_us = float(int((now_ts - timedelta(hours=1)).timestamp() * 1_000_000))
    _seed_active_gen_with_vel_30d(r, acc_id, "gen-bad-vel", vel_30d_members={bad_member: score_us})

    txn = TransactionIn(
        id=uuid4(),
        ts=now_ts,
        account_id=acc_id,
        amount=Decimal("10.00"),
        currency="INR",
        channel="card",
    )
    with pytest.raises(ActiveGenerationError) as exc_info:
        assemble_online_core_vector(
            r,
            txn,
            channel_mapping={"card": 0.5},
            feature_schema_version=EXTENDED_FEATURE_SCHEMA_VERSION,
        )
    assert exc_info.value.code == "MALFORMED_VEL_MEMBER"


# ============================================================================
# B. Scorer Manifest Selection (load_model_bundle + SERVING_FEATURE_SCHEMA_VERSION)
# ============================================================================


def test_b2_scorer_registry_loader_selects_extended_and_rejects_mismatch(tmp_path: Path, monkeypatch):
    ext_manifest = get_prod_manifest(EXTENDED_FEATURE_SCHEMA_VERSION)
    core_manifest = get_prod_manifest(FEATURE_SCHEMA_VERSION)
    freq = {"channel": {"card": 0.6, "transfer": 0.4}}
    freq_sha = frequency_encoding_sha256(freq)

    def _mock_client(cols_payload: dict):
        run_dir = tmp_path / uuid4().hex
        (run_dir / "model").mkdir(parents=True)
        (run_dir / "model" / "columns.json").write_text(json.dumps(cols_payload))
        (run_dir / "model" / "frequency_encoding.json").write_text(json.dumps(freq))
        client = MagicMock()
        client.get_model_version_by_alias.return_value = SimpleNamespace(
            version="7", run_id="run-ext-7", tags={"threshold_at_1pct_fpr": "0.30"}
        )
        client.download_artifacts.side_effect = lambda _rid, path: str(run_dir / path)
        mlf = MagicMock()
        mlf.sklearn.load_model.side_effect = lambda uri: _FakeCalibrator() if "calibrator" in uri else _FakeModel()
        return client, mlf

    monkeypatch.setenv("SERVING_FEATURE_SCHEMA_VERSION", EXTENDED_FEATURE_SCHEMA_VERSION)

    c_ok, mlf_ok = _mock_client(
        {
            "feature_schema_version": ext_manifest["feature_schema_version"],
            "manifest_sha256": ext_manifest["manifest_sha256"],
            "feature_names": list(MVP_PROD_V2_EXTENDED_FEATURES),
            "frequency_encoding_sha256": freq_sha,
        }
    )
    bundle = load_model_bundle(c_ok, "champion", mlflow_module=mlf_ok)
    assert bundle.feature_schema_version == EXTENDED_FEATURE_SCHEMA_VERSION
    assert bundle.manifest_sha256 == ext_manifest["manifest_sha256"]
    assert bundle.feature_names == MVP_PROD_V2_EXTENDED_FEATURES

    # Serving extended must reject core artifact manifest fail-closed
    c_bad, mlf_bad = _mock_client(
        {
            "feature_schema_version": core_manifest["feature_schema_version"],
            "manifest_sha256": core_manifest["manifest_sha256"],
            "feature_names": list(MVP_PROD_V2_CORE_FEATURES),
            "frequency_encoding_sha256": freq_sha,
        }
    )
    with pytest.raises(RegistryLoadError, match="Compatibility gate failed"):
        load_model_bundle(c_bad, "champion", mlflow_module=mlf_bad)


# ============================================================================
# C. Scorer Schema Validation (ScoreRequest + validate_and_build_feature_df)
# ============================================================================


def test_b2_scorer_schema_and_feature_df_extended_contract():
    base_feats: dict[str, int | float | None] = {k: 1.0 for k in MVP_PROD_V2_CORE_FEATURES}
    base_feats["prior_txn_count_30d"] = 4
    base_feats["prior_amount_sum_minor_30d"] = 25000
    base_feats["prior_amount_mean_30d"] = None  # nullable on empty/cold-start

    req = ScoreRequest(
        transaction_id=uuid4(),
        account_id=uuid4(),
        ts=datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc),
        amount=Decimal("25.00"),
        currency="INR",
        channel="card",
        features=base_feats,
    )
    df = validate_and_build_feature_df(req.features, MVP_PROD_V2_EXTENDED_FEATURES)
    assert list(df.columns) == list(MVP_PROD_V2_EXTENDED_FEATURES)
    assert int(df.loc[0, "prior_txn_count_30d"]) == 4
    assert int(df.loc[0, "prior_amount_sum_minor_30d"]) == 25000
    assert np.isnan(df.loc[0, "prior_amount_mean_30d"])

    # Missing required extended feature -> fail closed
    missing_feats = dict(base_feats)
    del missing_feats["prior_amount_mean_30d"]
    with pytest.raises(ValueError, match="Missing required feature"):
        validate_and_build_feature_df(missing_feats, MVP_PROD_V2_EXTENDED_FEATURES)

    # Extra unknown / core-vs-extended mismatch -> fail closed
    with pytest.raises(ValueError, match="Unexpected extra feature"):
        validate_and_build_feature_df(base_feats, MVP_PROD_V2_CORE_FEATURES)

    # Invalid boolean / non-numeric feature value -> fail closed
    bad_type_feats = dict(base_feats)
    bad_type_feats["prior_txn_count_30d"] = True  # type: ignore[assignment]
    with pytest.raises(ValueError, match="finite number or null"):
        ScoreRequest(
            transaction_id=uuid4(),
            account_id=uuid4(),
            ts=datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc),
            amount=Decimal("25.00"),
            currency="INR",
            channel="card",
            features=bad_type_feats,
        )
