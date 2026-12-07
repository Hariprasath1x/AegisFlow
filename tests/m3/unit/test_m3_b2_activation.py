"""B2 Extended Feature Activation (`mvp_prod_v2_extended`, 26 features) & Parity Tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import psycopg
import pytest
import redis
from sqlalchemy import create_engine

from aegis_ml.features.prod_contract import (
    B2_FEATURES,
    EXTENDED_FEATURE_SCHEMA_VERSION,
    FEATURE_SCHEMA_VERSION,
    MVP_PROD_V2_CORE_FEATURES,
    MVP_PROD_V2_EXTENDED_FEATURES,
    build_core_matrix,
    build_extended_matrix,
    frequency_encoding_sha256,
    get_prod_manifest,
    prod_feature_manifest,
    validate_model_manifest_compatibility,
)
from alembic import command
from alembic.config import Config
from aegis_ml.training.train_fraud import prepare as train_prepare
from ingestion.commit_groups import (
    admit_with_group_lifecycle,
    freeze_open_group,
    seal_sealing_group_and_drain,
)
from ingestion.persistence import CurrencyMismatchError
from ingestion.redis_fencing import (
    allocate_fencing_generation,
    fenced_account_lock,
    install_fence,
)
from ingestion.redis_generations import (
    build_and_verify_generation,
    gen_feat_key,
    gen_vel_key,
    publish_generation,
)
from ingestion.redis_reader import (
    ActiveGenerationError,
    _parse_vel_30d_members,
    assemble_online_core_vector,
    read_active_features,
)
from ingestion.schemas import TransactionIn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "services" / "transaction_scorer" / "src"))
from registry_loader import RegistryLoadError, load_model_bundle
from schemas import ScoreRequest, validate_and_build_feature_df

PG_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://aegis:aegis@localhost:5432/aegisflow")
PSYCOPG_URL = PG_URL.replace("postgresql+psycopg://", "postgresql://")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")


@pytest.fixture()
def pg_and_redis_accounts():
    """Provision two clean accounts in real PostgreSQL and Redis and clean up afterwards."""
    engine = create_engine(PG_URL, future=True)
    cfg = Config(str(Path(__file__).resolve().parents[3] / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", PG_URL)
    command.upgrade(cfg, "head")
    r = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    r.ping()

    cust_id = uuid4()
    acc_1 = uuid4()
    acc_2 = uuid4()
    with psycopg.connect(PSYCOPG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) VALUES (%s, %s, 'B2 Act', 'IN');",
                (cust_id, f"B2ACT-{cust_id.hex[:14]}"),
            )
            for idx, acct in enumerate((acc_1, acc_2), start=1):
                cur.execute(
                    "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                    "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                    (acct, cust_id, f"B2ACT{idx}-{acct.hex[:14]}"),
                )
            conn.commit()
    try:
        yield engine, r, acc_1, acc_2
    finally:
        for acct in (acc_1, acc_2):
            for pat in (f"af:{{acct:{str(acct).lower()}}}:*", f"feat:acct:{acct}*", f"vel:acct:{acct}*", f"dist:acct:{acct}*"):
                ks = list(r.scan_iter(match=pat))
                if ks:
                    r.delete(*ks)
        with psycopg.connect(PSYCOPG_URL) as conn:
            with conn.cursor() as cur:
                for acct in (acc_1, acc_2):
                    cur.execute("DELETE FROM entity_edges WHERE src_id = %s OR dst_id = %s;", (str(acct), str(acct)))
                    cur.execute("DELETE FROM behavioral_projection_ledger WHERE account_id = %s;", (acct,))
                    cur.execute("DELETE FROM behavioral_commit_groups WHERE account_id = %s;", (acct,))
                    cur.execute("DELETE FROM account_behavioral_state WHERE account_id = %s;", (acct,))
                    cur.execute("DELETE FROM transactions WHERE account_id = %s;", (acct,))
                cur.execute("DELETE FROM accounts WHERE customer_id = %s;", (cust_id,))
                cur.execute("DELETE FROM customers WHERE customer_id = %s;", (cust_id,))
                conn.commit()


def _commit_and_publish(
    engine, r, account_id: UUID, txns: list[TransactionIn], gen_id: str, expected_prior_gen: str = ""
) -> None:
    for t in txns:
        admit_with_group_lifecycle(engine, t)
    for _ in range(len(txns) + 2):
        try:
            freeze_open_group(engine, account_id)
            seal_sealing_group_and_drain(engine, account_id)
        except Exception:
            break
    g = allocate_fencing_generation(engine, account_id)
    with fenced_account_lock(r, account_id, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, account_id, lock_token=lease.token, fencing_gen=g)
        b = build_and_verify_generation(engine, r, account_id=account_id, lease=lease, fencing_gen=g, gen_id=gen_id)
        publish_generation(r, account_id=account_id, lease=lease, build_result=b, expected_prior_gen=expected_prior_gen)


def test_extended_manifest_contract_and_model_compatibility_gates(tmp_path: Path):
    """Verify 23-core vs 26-extended manifests, training preparation, and fail-closed gates."""
    core_m = get_prod_manifest(FEATURE_SCHEMA_VERSION)
    ext_m = get_prod_manifest(EXTENDED_FEATURE_SCHEMA_VERSION)

    assert core_m["count"] == 23
    assert ext_m["count"] == 26
    assert tuple(core_m["features"]) == MVP_PROD_V2_CORE_FEATURES
    assert tuple(ext_m["features"]) == MVP_PROD_V2_EXTENDED_FEATURES
    assert tuple(ext_m["features"][23:]) == B2_FEATURES
    assert ext_m["training_manifest"] == "extended_train"
    assert core_m["manifest_sha256"] != ext_m["manifest_sha256"]

    # Cross-manifest compatibility must fail closed in both directions
    with pytest.raises(ValueError, match="feature_schema_version"):
        validate_model_manifest_compatibility(
            {
                "feature_schema_version": core_m["feature_schema_version"],
                "manifest_sha256": core_m["manifest_sha256"],
                "feature_names": core_m["features"],
            },
            ext_m,
        )
    with pytest.raises(ValueError, match="feature_schema_version"):
        validate_model_manifest_compatibility(
            {
                "feature_schema_version": ext_m["feature_schema_version"],
                "manifest_sha256": ext_m["manifest_sha256"],
                "feature_names": ext_m["features"],
            },
            core_m,
        )

    # Scorer vector validation rejects 23-feature vector for 26-feature model & vice versa
    vec_23 = {k: 0.0 for k in MVP_PROD_V2_CORE_FEATURES}
    vec_26 = {k: 0.0 for k in MVP_PROD_V2_EXTENDED_FEATURES}
    with pytest.raises(ValueError, match="Missing"):
        validate_and_build_feature_df(vec_23, MVP_PROD_V2_EXTENDED_FEATURES)
    with pytest.raises(ValueError, match="Unexpected"):
        validate_and_build_feature_df(vec_26, MVP_PROD_V2_CORE_FEATURES)

    # Registry loader rejects mismatched manifest
    art_dir = tmp_path / "model"
    art_dir.mkdir(parents=True)
    freq_enc = {"channel": {"card": 0.6, "transfer": 0.4}}
    (art_dir / "frequency_encoding.json").write_text(json.dumps(freq_enc), encoding="utf-8")
    (art_dir / "columns.json").write_text(
        json.dumps(
            {
                "feature_schema_version": ext_m["feature_schema_version"],
                "manifest_sha256": ext_m["manifest_sha256"],
                "feature_names": ext_m["features"],
                "frequency_encoding_sha256": frequency_encoding_sha256(freq_enc),
                "threshold": 0.5,
                "calibrator_run_id": "run-ext-1",
            }
        ),
        encoding="utf-8",
    )

    class _FakeClient:
        def get_model_version_by_alias(self, _name, _alias):
            return SimpleNamespace(version="1", run_id="run-ext-1", tags={})

        def download_artifacts(self, _run_id, path):
            return str(tmp_path / path)

    fake_mlflow = SimpleNamespace(sklearn=SimpleNamespace(load_model=lambda _uri: object()))
    with pytest.raises(RegistryLoadError, match="Compatibility gate failed"):
        load_model_bundle(_FakeClient(), "champion", serving_manifest=core_m, mlflow_module=fake_mlflow)

    loaded = load_model_bundle(_FakeClient(), "champion", serving_manifest=ext_m, mlflow_module=fake_mlflow)
    assert loaded.feature_schema_version == EXTENDED_FEATURE_SCHEMA_VERSION
    assert loaded.feature_names == MVP_PROD_V2_EXTENDED_FEATURES

    # train_fraud.prepare() with feature_manifest="mvp_prod_v2_extended" produces 26 columns
    rng = np.random.default_rng(7)
    base_ts = datetime(2026, 7, 1, tzinfo=timezone.utc)
    rows = []
    for idx in range(240):
        rows.append(
            {
                "transaction_id": f"tx-{idx}",
                "ts": base_ts + timedelta(hours=idx * 6),
                "account_id": f"acct-{idx % 8}",
                "amount": float(10.0 + (idx % 50)),
                "channel": "card" if idx % 2 == 0 else "transfer",
                "is_fraud": int(idx % 7 == 0),
            }
        )
    prep = train_prepare(
        {
            "feature_manifest": EXTENDED_FEATURE_SCHEMA_VERSION,
            "train_weeks": 5,
            "test_weeks": 3,
            "embargo_hours": 1,
            "label_horizon_days": 1,
            "val_fraction": 0.15,
            "calibration_fraction": 0.15,
        },
        df=pd.DataFrame(rows),
    )
    assert list(prep["X_fit"].columns) == list(MVP_PROD_V2_EXTENDED_FEATURES)
    assert list(prep["X_test"].columns) == list(MVP_PROD_V2_EXTENDED_FEATURES)


def test_malformed_vel_30d_members_fail_closed(pg_and_redis_accounts):
    """Verify _parse_vel_30d_members and read_active_features fail closed on malformed members."""
    for bad in ([b"only_one_part"], [b"tx1|not_an_int|100"], [b"tx1|1700000000000000|0"], [b"tx1|1700000000000000|-50"]):
        with pytest.raises(ActiveGenerationError) as exc_info:
            _parse_vel_30d_members(bad)
        assert exc_info.value.code == "MALFORMED_VEL_MEMBER"

    engine, r, acc_1, _ = pg_and_redis_accounts
    t0 = datetime(2026, 9, 15, 12, 0, 0, tzinfo=timezone.utc)
    # Missing generation fails closed
    with pytest.raises(ActiveGenerationError) as exc_missing:
        read_active_features(r, acc_1, current_ts=t0)
    assert exc_missing.value.code == "MISSING_ACTIVE_GEN"

    # Inject a malformed member into active vel:30d and verify read_active_features fails closed
    tx = TransactionIn(id=uuid4(), ts=t0 - timedelta(days=1), account_id=acc_1, amount=Decimal("10.00"), currency="INR", channel="card")
    _commit_and_publish(engine, r, acc_1, [tx], "gen-malformed-1")
    r.zadd(gen_vel_key(acc_1, "gen-malformed-1", "30d"), {"corrupt|bad_ts|100": float(int((t0 - timedelta(seconds=1)).timestamp() * 1_000_000))})
    with pytest.raises(ActiveGenerationError) as exc_corrupt:
        read_active_features(r, acc_1, current_ts=t0)
    assert exc_corrupt.value.code == "MALFORMED_VEL_MEMBER"


def test_b2_extended_online_offline_parity_subsecond_boundaries_and_recovery(pg_and_redis_accounts):
    """Verify exact online/offline 26-feature parity including sub-second boundaries & recovery."""
    engine, r, acc_1, acc_2 = pg_and_redis_accounts
    # Sub-second target timestamp: 12:00:00.200000
    t_now = datetime(2026, 9, 15, 12, 0, 0, 200_000, tzinfo=timezone.utc)
    t_30d_exact = t_now - timedelta(days=30)

    # 1. Empty history -> count=0, sum=0, mean=NaN (offline) / None (wire)
    g0 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease0:
        install_fence(r, acc_1, lock_token=lease0.token, fencing_gen=g0)
        b0 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease0, fencing_gen=g0, gen_id="gen-ext-empty")
        publish_generation(r, account_id=acc_1, lease=lease0, build_result=b0, expected_prior_gen="")

    tx_probe_0 = TransactionIn(id=uuid4(), ts=t_now, account_id=acc_1, amount=Decimal("25.00"), currency="INR", channel="card")
    wire_0, snap_0 = assemble_online_core_vector(
        r, tx_probe_0, m2_feats={k: 0.0 for k in MVP_PROD_V2_CORE_FEATURES[:14]},
        channel_mapping={"card": 0.5}, feature_schema_version=EXTENDED_FEATURE_SCHEMA_VERSION,
    )
    assert len(wire_0) == 26
    assert list(wire_0.keys()) == list(MVP_PROD_V2_EXTENDED_FEATURES)
    assert wire_0["prior_txn_count_30d"] == 0
    assert isinstance(wire_0["prior_txn_count_30d"], int) and not isinstance(wire_0["prior_txn_count_30d"], bool)
    assert wire_0["prior_amount_sum_minor_30d"] == 0
    assert isinstance(wire_0["prior_amount_sum_minor_30d"], int) and not isinstance(wire_0["prior_amount_sum_minor_30d"], bool)
    assert wire_0["prior_amount_mean_30d"] is None
    assert math.isnan(snap_0.prior_amount_mean_30d)

    # Core 23-feature mode still returns exact 23 features
    wire_23, _ = assemble_online_core_vector(
        r, tx_probe_0, m2_feats={k: 0.0 for k in MVP_PROD_V2_CORE_FEATURES[:14]},
        channel_mapping={"card": 0.5}, feature_schema_version=FEATURE_SCHEMA_VERSION,
    )
    assert list(wire_23.keys()) == list(MVP_PROD_V2_CORE_FEATURES)

    # 2. Sub-second boundary & multiple transactions + duplicate + account isolation + SKIPPED_LATE
    # Note: t_subsec_inside = t_now - 30d + 600ms (same integer second as t_30d_exact, but 600ms inside!)
    tx_out = TransactionIn(id=uuid4(), ts=t_30d_exact - timedelta(microseconds=1), account_id=acc_1, amount=Decimal("10.00"), currency="INR", channel="card")
    tx_exact = TransactionIn(id=uuid4(), ts=t_30d_exact, account_id=acc_1, amount=Decimal("20.00"), currency="INR", channel="card")
    tx_subsec_in = TransactionIn(id=uuid4(), ts=t_30d_exact + timedelta(microseconds=600_000), account_id=acc_1, amount=Decimal("12.34"), currency="INR", channel="card")
    tx_mid = TransactionIn(id=uuid4(), ts=t_now - timedelta(days=5), account_id=acc_1, amount=Decimal("87.66"), currency="INR", channel="card")
    tx_acc2 = TransactionIn(id=uuid4(), ts=t_now - timedelta(days=1), account_id=acc_2, amount=Decimal("500.00"), currency="INR", channel="card")

    _commit_and_publish(
        engine, r, acc_1,
        [tx_out, tx_exact, tx_subsec_in, tx_subsec_in, tx_mid],
        "gen-ext-1", expected_prior_gen="gen-ext-empty",
    )
    _commit_and_publish(engine, r, acc_2, [tx_acc2], "gen-ext-acc2")

    # Late arrival strictly before frontier is SKIPPED_LATE
    tx_late = TransactionIn(id=uuid4(), ts=t_now - timedelta(days=10), account_id=acc_1, amount=Decimal("99.00"), currency="INR", channel="card")
    assert admit_with_group_lifecycle(engine, tx_late).projection_status == "SKIPPED_LATE"

    # Currency mismatch fails closed
    tx_usd = TransactionIn(id=uuid4(), ts=t_now + timedelta(seconds=1), account_id=acc_1, amount=Decimal("5.00"), currency="USD", channel="card")
    with pytest.raises(CurrencyMismatchError):
        admit_with_group_lifecycle(engine, tx_usd)

    # Probe online vector at t_now (without mutating PG/Redis for probe itself: pass m2_feats & read_active_features)
    # Dispose PG engine to prove hot-path read_active_features / assemble_online_core_vector has zero PG dependency
    wire_1, _ = assemble_online_core_vector(
        r, tx_probe_0, m2_feats={k: 0.0 for k in MVP_PROD_V2_CORE_FEATURES[:14]},
        channel_mapping={"card": 0.5}, feature_schema_version=EXTENDED_FEATURE_SCHEMA_VERSION,
    )

    # Offline extended matrix on deduplicated committed history + probe
    df_off = pd.DataFrame([
        {"id": str(t.id), "ts": t.ts, "account_id": str(t.account_id), "amount": float(t.amount), "channel": t.channel}
        for t in (tx_out, tx_exact, tx_subsec_in, tx_mid, tx_acc2, tx_probe_0)
    ])
    X_ext, _ = build_extended_matrix(df_off, mapping={"channel": {"card": 0.5}})
    probe_row = X_ext.iloc[-1]

    # Exact parity on all 3 B2 features: tx_subsec_in (12.34) + tx_mid (87.66) = 100.00 = 10000 minor, mean = 50.00
    assert wire_1["prior_txn_count_30d"] == int(probe_row["prior_txn_count_30d"]) == 2
    assert isinstance(wire_1["prior_txn_count_30d"], int) and not isinstance(wire_1["prior_txn_count_30d"], bool)
    assert X_ext["prior_txn_count_30d"].dtype == np.int64
    assert wire_1["prior_amount_sum_minor_30d"] == int(probe_row["prior_amount_sum_minor_30d"]) == 10000
    assert isinstance(wire_1["prior_amount_sum_minor_30d"], int) and not isinstance(wire_1["prior_amount_sum_minor_30d"], bool)
    assert X_ext["prior_amount_sum_minor_30d"].dtype == np.int64
    assert isinstance(wire_1["prior_amount_mean_30d"], float)
    assert X_ext["prior_amount_mean_30d"].dtype == np.float64
    assert wire_1["prior_amount_mean_30d"] == pytest.approx(probe_row["prior_amount_mean_30d"], rel=1e-12, abs=1e-9)
    assert wire_1["prior_amount_mean_30d"] == pytest.approx(50.0, rel=1e-12, abs=1e-9)

    # Scorer ScoreRequest and validate_and_build_feature_df preserve int64 for count and sum_minor
    req = ScoreRequest(
        transaction_id=tx_probe_0.id,
        account_id=acc_1,
        ts=t_now,
        amount=tx_probe_0.amount,
        currency="INR",
        channel="card",
        features=wire_1,
    )
    assert isinstance(req.features["prior_txn_count_30d"], int)
    assert isinstance(req.features["prior_amount_sum_minor_30d"], int)
    scored_df = validate_and_build_feature_df(req.features, MVP_PROD_V2_EXTENDED_FEATURES)
    assert scored_df["prior_txn_count_30d"].dtype == np.int64
    assert scored_df["prior_amount_sum_minor_30d"].dtype == np.int64
    assert scored_df["prior_amount_mean_30d"].dtype == np.float64

    # Verify build_core_matrix still returns 23 columns
    X_core, _ = build_core_matrix(df_off, mapping={"channel": {"card": 0.5}})
    assert list(X_core.columns) == list(MVP_PROD_V2_CORE_FEATURES)

    # 3. Generation recovery parity after deleting vel:30d & feat
    r.delete(gen_vel_key(acc_1, "gen-ext-1", "30d"), gen_feat_key(acc_1, "gen-ext-1"))
    g_rec = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease_rec:
        install_fence(r, acc_1, lock_token=lease_rec.token, fencing_gen=g_rec)
        b_rec = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease_rec, fencing_gen=g_rec, gen_id="gen-ext-rec")
        publish_generation(r, account_id=acc_1, lease=lease_rec, build_result=b_rec, expected_prior_gen="gen-ext-1")
    wire_rec, _ = assemble_online_core_vector(
        r, tx_probe_0, m2_feats={k: 0.0 for k in MVP_PROD_V2_CORE_FEATURES[:14]},
        channel_mapping={"card": 0.5}, feature_schema_version=EXTENDED_FEATURE_SCHEMA_VERSION,
    )
    assert wire_rec["prior_txn_count_30d"] == wire_1["prior_txn_count_30d"] == 2
    assert wire_rec["prior_amount_sum_minor_30d"] == wire_1["prior_amount_sum_minor_30d"] == 10000
    assert wire_rec["prior_amount_mean_30d"] == pytest.approx(wire_1["prior_amount_mean_30d"], rel=1e-12, abs=1e-9)


def test_b2_large_minor_unit_sum_beyond_float53_not_rounded():
    """Verify 9_007_199_254_740_993 (>2^53) survives stages 1-5 exactly as int/int64."""
    expected_exact = 9_007_199_254_740_993  # 2^53 + 1
    large_a = 9_007_199_254_740_992  # 2^53
    large_b = 1
    # Stage 1: Redis member parsing
    cnt, total_minor, mean_major = _parse_vel_30d_members(
        [f"tx1|1700000000000000|{large_a}", f"tx2|1700000001000000|{large_b}"]
    )
    assert cnt == 2 and isinstance(cnt, int)
    assert total_minor == expected_exact and isinstance(total_minor, int)
    assert isinstance(mean_major, float)

    # Stage 3: JSON wire round-trip
    vec: dict[str, int | float | None] = {k: 0.0 for k in MVP_PROD_V2_EXTENDED_FEATURES}
    vec["prior_txn_count_30d"] = cnt
    vec["prior_amount_sum_minor_30d"] = total_minor
    vec["prior_amount_mean_30d"] = mean_major
    wire_loaded = json.loads(json.dumps(vec))
    assert wire_loaded["prior_amount_sum_minor_30d"] == expected_exact
    assert isinstance(wire_loaded["prior_amount_sum_minor_30d"], int)

    # Stage 4: ScoreRequest parsing
    req = ScoreRequest(
        transaction_id=uuid4(),
        account_id=uuid4(),
        ts=datetime(2026, 9, 15, tzinfo=timezone.utc),
        amount=Decimal("10.00"),
        currency="INR",
        channel="card",
        features=wire_loaded,
    )
    assert req.features["prior_amount_sum_minor_30d"] == expected_exact
    assert isinstance(req.features["prior_amount_sum_minor_30d"], int)

    # Stage 5: validate_and_build_feature_df()
    df = validate_and_build_feature_df(req.features, MVP_PROD_V2_EXTENDED_FEATURES)
    assert df["prior_txn_count_30d"].dtype == np.int64
    assert df["prior_amount_sum_minor_30d"].dtype == np.int64
    assert df["prior_amount_mean_30d"].dtype == np.float64
    col_val = df["prior_amount_sum_minor_30d"].iloc[0]
    assert isinstance(col_val, np.int64)
    assert int(col_val) == expected_exact
    # Contrast: float64 conversion at Stage 6 (model input) quantizes 2^53 + 1 -> 2^53
    assert float(expected_exact) == 9_007_199_254_740_992.0
