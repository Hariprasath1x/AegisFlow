"""Phase 8 tests: M4 transaction_scorer, MLflow compatibility gates, READ_ACTIVE_FEATURES
active-generation reader (real Redis/PG), and synchronous ingestion REST integration.
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import httpx
import numpy as np
import pandas as pd
import psycopg
import pytest
import redis
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

REPO_ROOT = Path(__file__).resolve().parents[3]
SCORER_ROOT = REPO_ROOT / "services" / "transaction_scorer"
if str(SCORER_ROOT) not in sys.path:
    sys.path.insert(0, str(SCORER_ROOT))

from aegis_ml.features.prod_contract import (  # noqa: E402
    FEATURE_SCHEMA_VERSION,
    MVP_PROD_V2_CORE_FEATURES,
    frequency_encoding_sha256,
    prod_feature_manifest,
)
from ingestion import config, deps  # noqa: E402
from ingestion.commit_groups import (  # noqa: E402
    admit_with_group_lifecycle,
    freeze_open_group,
    seal_sealing_group_and_drain,
)
from ingestion.main import app as ingestion_app  # noqa: E402
from ingestion.persistence import MemoryStore  # noqa: E402
from ingestion.redis_fencing import (  # noqa: E402
    account_ptr_key,
    allocate_fencing_generation,
    fenced_account_lock,
    gen_meta_key,
    install_fence,
)
from ingestion.redis_generations import (  # noqa: E402
    build_and_verify_generation,
    gen_feat_key,
    publish_generation,
)
from ingestion.redis_reader import (  # noqa: E402
    READ_ACTIVE_FEATURES_LUA,
    ActiveGenerationError,
    assemble_online_core_vector,
    read_active_features,
)
from ingestion.schemas import TransactionIn  # noqa: E402
from src.app import create_app  # noqa: E402
from src.registry_loader import LoadedModelBundle, RegistryLoadError, load_model_bundle  # noqa: E402
from src.schemas import ScoreRequest, validate_and_build_feature_df  # noqa: E402


DATABASE_URL = os.getenv("DATABASE_URL", config.DATABASE_URL)
if ":5433/" in DATABASE_URL:
    try:
        with psycopg.connect(DATABASE_URL.replace("postgresql+psycopg://", "postgresql://"), connect_timeout=1):
            pass
    except Exception:
        DATABASE_URL = DATABASE_URL.replace(":5433/", ":5432/")

PG_URL = DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
REDIS_URL = os.getenv("REDIS_URL", config.REDIS_URL)


def _alembic_cfg() -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", DATABASE_URL)
    return cfg


class _FakeModel:
    def __init__(self, prob: float = 0.10) -> None:
        self.prob = prob
        self.last_df: pd.DataFrame | None = None

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.last_df = X.copy()
        return np.array([[1.0 - self.prob, self.prob]], dtype=np.float64)


class _FakeCalibrator:
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(scores, dtype=np.float64) * self.scale, 0.0, 1.0)


def _make_bundle(
    *,
    alias: str = "champion",
    version: str = "1",
    prob: float = 0.10,
    threshold: float = 0.50,
) -> LoadedModelBundle:
    manifest = prod_feature_manifest()
    freq = {"channel": {"card": 0.6, "transfer": 0.2, "wallet": 0.2}}
    return LoadedModelBundle(
        alias=alias,
        version=version,
        run_id=f"run-{alias}-{version}",
        model=_FakeModel(prob=prob),
        calibrator=_FakeCalibrator(),
        feature_names=MVP_PROD_V2_CORE_FEATURES,
        feature_schema_version=manifest["feature_schema_version"],
        manifest_sha256=manifest["manifest_sha256"],
        frequency_encoding=freq,
        frequency_encoding_sha256=frequency_encoding_sha256(freq),
        threshold=threshold,
    )


def _sample_features_dict(*, with_nulls: bool = True) -> dict[str, float | None]:
    vals: dict[str, float | None] = {name: 0.0 for name in MVP_PROD_V2_CORE_FEATURES}
    vals["amount"] = 100.0
    vals["log_amount"] = math.log1p(100.0)
    vals["amount_cents"] = 0.0
    vals["cat__channel"] = 0.6
    if with_nulls:
        vals["amount_to_prior_mean_ratio"] = None
        vals["prior_amount_std"] = None
        vals["amount_to_prior_max_ratio"] = None
    return vals


@pytest.fixture(scope="module")
def real_redis():
    client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    try:
        client.ping()
    except Exception as exc:
        pytest.skip(f"Redis unavailable ({exc}); skipping Phase 8 Redis tests.")
    return client


@pytest.fixture(scope="module")
def pg_phase8_engine():
    try:
        with psycopg.connect(PG_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable ({exc}); skipping Phase 8 PG tests.")
    command.upgrade(_alembic_cfg(), "m2_0004")
    return create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=4, max_overflow=2)


@pytest.fixture(scope="function")
def seeded_phase8(pg_phase8_engine, real_redis):
    cust_id = uuid4()
    acc_1 = uuid4()
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) "
                "VALUES (%s, %s, 'Phase8 Cust', 'IN');",
                (cust_id, f"CUST-{cust_id.hex[:20]}"),
            )
            cur.execute(
                "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                (acc_1, cust_id, f"P8A1-{acc_1.hex[:20]}"),
            )
            conn.commit()

    yield pg_phase8_engine, real_redis, acc_1

    pattern = f"af:{{acct:{str(acc_1).lower()}}}:*"
    keys = list(real_redis.scan_iter(match=pattern))
    if keys:
        real_redis.delete(*keys)
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM entity_edges WHERE src_id = %s OR dst_id = %s;", (str(acc_1), str(acc_1)))
            cur.execute("DELETE FROM behavioral_projection_ledger WHERE account_id = %s;", (acc_1,))
            cur.execute("DELETE FROM behavioral_commit_groups WHERE account_id = %s;", (acc_1,))
            cur.execute("DELETE FROM account_behavioral_state WHERE account_id = %s;", (acc_1,))
            cur.execute("DELETE FROM transactions WHERE account_id = %s;", (acc_1,))
            cur.execute("DELETE FROM accounts WHERE customer_id = %s;", (cust_id,))
            cur.execute("DELETE FROM customers WHERE customer_id = %s;", (cust_id,))
            conn.commit()


# ============================================================================
# 1. Scorer Startup, Registry Loading & Manifest Compatibility Gates
# ============================================================================


def test_registry_loader_enforces_manifest_and_artifacts(tmp_path):
    manifest = prod_feature_manifest()
    freq = {"channel": {"card": 0.6, "transfer": 0.4}}
    freq_sha = frequency_encoding_sha256(freq)

    def _setup_mock_client(
        *,
        columns_override: dict | None = None,
        missing_columns: bool = False,
        missing_calibrator: bool = False,
        missing_alias: bool = False,
        freq_override: dict | None = None,
    ):
        run_dir = tmp_path / uuid4().hex
        (run_dir / "model").mkdir(parents=True)
        cols = {
            "feature_schema_version": manifest["feature_schema_version"],
            "manifest_sha256": manifest["manifest_sha256"],
            "feature_names": list(MVP_PROD_V2_CORE_FEATURES),
            "frequency_encoding_sha256": freq_sha,
            "threshold": 0.25,
        }
        if columns_override:
            cols.update(columns_override)
        if not missing_columns:
            (run_dir / "model" / "columns.json").write_text(json.dumps(cols))
        (run_dir / "model" / "frequency_encoding.json").write_text(json.dumps(freq_override or freq))

        client = MagicMock()
        if missing_alias:
            client.get_model_version_by_alias.side_effect = KeyError("missing")
        else:
            client.get_model_version_by_alias.return_value = SimpleNamespace(
                version="3", run_id="run-123", tags={"threshold_at_1pct_fpr": "0.25"}
            )
        client.download_artifacts.side_effect = lambda _rid, path: str(run_dir / path)

        fake_mlflow = MagicMock()
        fake_mlflow.sklearn.load_model.side_effect = lambda uri: (
            (_ for _ in ()).throw(RuntimeError("missing calibrator"))
            if (missing_calibrator and "calibrator" in uri)
            else (_FakeCalibrator() if "calibrator" in uri else _FakeModel())
        )
        return client, fake_mlflow

    # Valid bundle loads cleanly
    c_ok, m_ok = _setup_mock_client()
    bundle = load_model_bundle(c_ok, "champion", mlflow_module=m_ok)
    assert bundle.version == "3"
    assert bundle.manifest_sha256 == manifest["manifest_sha256"]

    # Missing alias, calibrator, columns.json, schema, digest, order, freq, run mismatch
    for kw, err_pat in [
        ({"missing_alias": True}, "unavailable"),
        ({"missing_columns": True}, "columns.json"),
        ({"missing_calibrator": True}, "calibrator"),
        ({"columns_override": {"feature_schema_version": "wrong"}}, "feature_schema_version"),
        ({"columns_override": {"manifest_sha256": "bad"}}, "manifest_sha256"),
        ({"columns_override": {"feature_names": list(reversed(MVP_PROD_V2_CORE_FEATURES))}}, "feature_names"),
        ({"columns_override": {"frequency_encoding_sha256": None}}, "Missing or malformed frequency_encoding_sha256"),
        ({"columns_override": {"frequency_encoding_sha256": "not-a-valid-sha"}}, "Missing or malformed frequency_encoding_sha256"),
        ({"freq_override": {"channel": {"card": 0.9}}}, "frequency_encoding_sha256"),
        ({"freq_override": {"other": {"card": 0.6}}}, "channel"),
        ({"freq_override": {"channel": {"card": 1.5}}}, "Invalid frequency encoding"),
        ({"columns_override": {"calibrator_run_id": "other-run"}}, "run_id mismatch"),
    ]:
        c_bad, m_bad = _setup_mock_client(**kw)
        with pytest.raises(RegistryLoadError, match=err_pat):
            load_model_bundle(c_bad, "champion", mlflow_module=m_bad)

    # Challenger absent (ALIAS_NOT_FOUND) -> champion-only ready 200;
    # Challenger present but incompatible -> fail closed 503
    c_absent, m_absent = _setup_mock_client()
    c_absent.get_model_version_by_alias.side_effect = (
        lambda _name, alias: SimpleNamespace(version="3", run_id="run-123", tags={"threshold_at_1pct_fpr": "0.25"})
        if alias == "champion"
        else (_ for _ in ()).throw(KeyError("challenger missing"))
    )

    def _absent_chal_loader():
        from src.app import create_app as _ca  # noqa: F401
        ch = load_model_bundle(c_absent, "champion", mlflow_module=m_absent)
        try:
            load_model_bundle(c_absent, "challenger", mlflow_module=m_absent)
        except RegistryLoadError as exc:
            if exc.code == "ALIAS_NOT_FOUND":
                return ch, None
            raise
        return ch, None

    with TestClient(create_app(loader_fn=_absent_chal_loader)) as tc_absent:
        r_abs = tc_absent.get("/ready")
        assert r_abs.status_code == 200
        assert r_abs.json()["challenger_version"] is None

    c_corrupt, m_corrupt = _setup_mock_client()
    c_corrupt.get_model_version_by_alias.side_effect = (
        lambda _name, alias: SimpleNamespace(version="3", run_id="run-123", tags={"threshold_at_1pct_fpr": "0.25"})
        if alias == "champion"
        else SimpleNamespace(version="4", run_id="run-bad-chal", tags={"threshold_at_1pct_fpr": "0.25"})
    )

    def _corrupt_chal_loader():
        ch = load_model_bundle(c_corrupt, "champion", mlflow_module=m_corrupt)
        try:
            load_model_bundle(c_corrupt, "challenger", mlflow_module=m_corrupt)
        except RegistryLoadError as exc:
            if exc.code == "ALIAS_NOT_FOUND":
                return ch, None
            raise
        return ch, None

    # Simulate missing columns.json on challenger run_id="run-bad-chal"
    c_corrupt.download_artifacts.side_effect = (
        lambda rid, path: str(tmp_path / "missing") if rid == "run-bad-chal" else c_ok.download_artifacts(rid, path)
    )
    with TestClient(create_app(loader_fn=_corrupt_chal_loader)) as tc_corrupt:
        assert tc_corrupt.get("/ready").status_code == 503
        assert tc_corrupt.post(
            "/api/v1/score",
            json={
                "transaction_id": str(uuid4()),
                "account_id": str(uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "amount": "10.00",
                "currency": "INR",
                "channel": "card",
                "features": _sample_features_dict(),
            },
        ).status_code == 503


def test_scorer_startup_readiness_and_feature_vector_validation():
    # Failing startup leaves /ready 503 and /api/v1/score 503
    def _fail_loader():
        raise RegistryLoadError("no champion promoted")

    app_bad = create_app(loader_fn=_fail_loader)
    with TestClient(app_bad) as client_bad:
        assert client_bad.get("/health").status_code == 200
        assert client_bad.get("/ready").status_code == 503
        r_score = client_bad.post(
            "/api/v1/score",
            json={
                "transaction_id": str(uuid4()),
                "account_id": str(uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "amount": "10.00",
                "currency": "INR",
                "channel": "card",
                "features": _sample_features_dict(),
            },
        )
        assert r_score.status_code == 503

    # Compatible champion + challenger startup -> ready 200 and NaN preserved through inference
    champ = _make_bundle(alias="champion", version="1", prob=0.12, threshold=0.50)
    chal = _make_bundle(alias="challenger", version="2", prob=0.88, threshold=0.50)
    app_ok = create_app(loader_fn=lambda: (champ, chal))
    with TestClient(app_ok) as client_ok:
        r_ready = client_ok.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["champion_version"] == "1"
        assert r_ready.json()["challenger_version"] == "2"

        # Null maps to np.nan and is preserved in model.last_df
        feats = _sample_features_dict(with_nulls=True)
        resp = client_ok.post(
            "/api/v1/score",
            json={
                "transaction_id": str(uuid4()),
                "account_id": str(uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "amount": "25.00",
                "currency": "INR",
                "channel": "card",
                "features": feats,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "APPROVE"  # challenger 0.88 shadow-scored, does not affect decision
        assert body["challenger_score"] == pytest.approx(0.88)
        assert math.isnan(float(champ.model.last_df["prior_amount_std"].iloc[0]))

        # Deterministic rule R001 (amount > 50000) forces DECLINE despite low ML score
        r_rule = client_ok.post(
            "/api/v1/score",
            json={
                "transaction_id": str(uuid4()),
                "account_id": str(uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "amount": "75000.00",
                "currency": "INR",
                "channel": "card",
                "features": {**feats, "amount": 75000.0},
            },
        )
        assert r_rule.status_code == 200
        assert r_rule.json()["decision"] == "DECLINE"
        assert r_rule.json()["rule_forced_decline"] is True
        assert "R001" in r_rule.json()["rule_hits"]

        # Feature vector rejections: missing, extra, reordered, inf, non-numeric
        missing_f = dict(feats)
        missing_f.pop("amount_cents")
        assert client_ok.post(
            "/api/v1/score",
            json={
                "transaction_id": str(uuid4()),
                "account_id": str(uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "amount": "10.00",
                "currency": "INR",
                "channel": "card",
                "features": missing_f,
            },
        ).status_code == 422

        extra_f = {**feats, "unexpected": 1.0}
        assert client_ok.post(
            "/api/v1/score",
            json={
                "transaction_id": str(uuid4()),
                "account_id": str(uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "amount": "10.00",
                "currency": "INR",
                "channel": "card",
                "features": extra_f,
            },
        ).status_code == 422

        reordered_keys = list(reversed(list(feats.keys())))
        with pytest.raises(ValueError, match="ordering"):
            validate_and_build_feature_df({k: feats[k] for k in reordered_keys}, MVP_PROD_V2_CORE_FEATURES)
        with pytest.raises(ValueError, match="infinite"):
            validate_and_build_feature_df({**feats, "amount": float("inf")}, MVP_PROD_V2_CORE_FEATURES)
        with pytest.raises(ValueError, match="numeric"):
            validate_and_build_feature_df({**feats, "amount": "bad"}, MVP_PROD_V2_CORE_FEATURES)


# ============================================================================
# 2. Active-Generation Reader (READ_ACTIVE_FEATURES, Real Redis + PG)
# ============================================================================


def test_read_active_features_real_redis_and_swap_retry(seeded_phase8, monkeypatch):
    engine, r, acc_1 = seeded_phase8
    t0 = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Missing active pointer fails closed (no stale-key fallback)
    with pytest.raises(ActiveGenerationError) as exc_missing:
        read_active_features(r, acc_1, current_ts=t0)
    assert exc_missing.value.code == "MISSING_ACTIVE_GEN"

    txn1 = TransactionIn(id=uuid4(), ts=t0, account_id=acc_1, amount=Decimal("20.00"), currency="INR", channel="card")
    admit_with_group_lifecycle(engine, txn1)
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)

    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-r1")
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")

        snap1 = read_active_features(r, acc_1, current_ts=t0 + timedelta(seconds=30))
        assert snap1.generation_id == "gen-r1"
        assert snap1.w_count == 1
        assert snap1.vel_counts["1m"] == 1
        assert snap1.vel_counts["1h"] == 1

        # Assemble 23-feature vector from active generation + online_features
        txn2 = TransactionIn(
            id=uuid4(), ts=t0 + timedelta(seconds=30), account_id=acc_1, amount=Decimal("40.00"), currency="INR", channel="card"
        )
        wire_vec, snap_vec = assemble_online_core_vector(r, txn2, channel_mapping={"card": 0.6})
        assert snap_vec.generation_id == "gen-r1"
        assert list(wire_vec.keys()) == list(MVP_PROD_V2_CORE_FEATURES)
        assert wire_vec["prior_txn_count"] == 1.0
        assert wire_vec["amount_to_prior_mean_ratio"] == pytest.approx(2.0)
        assert wire_vec["prior_amount_std"] is None  # < 2 prior txns -> JSON null

        # Concurrent swap gen-r1 -> gen-r2 during READ_ACTIVE_FEATURES triggers RETRY_PTR_CHANGED and reads gen-r2
        b2 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-r2")
        orig_eval = r.eval
        swapped = False

        def _swap_mid_read(script, numkeys, *args):
            nonlocal swapped
            if script == READ_ACTIVE_FEATURES_LUA and not swapped:
                swapped = True
                publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-r1")
            return orig_eval(script, numkeys, *args)

        monkeypatch.setattr(r, "eval", _swap_mid_read)
        snap2 = read_active_features(r, acc_1, current_ts=t0 + timedelta(seconds=45))
        assert swapped is True
        assert snap2.generation_id == "gen-r2"

        # Missing feat key fails closed
        r.delete(gen_feat_key(acc_1, "gen-r2"))
        with pytest.raises(ActiveGenerationError) as exc_feat:
            read_active_features(r, acc_1, current_ts=t0 + timedelta(seconds=45))
        assert exc_feat.value.code == "MISSING_FEAT_KEY"


# ============================================================================
# 3. Ingestion -> Scorer Synchronous REST Integration
# ============================================================================


def test_ingestion_to_scorer_rest_integration_and_failure_modes(seeded_phase8, monkeypatch):
    engine, r, acc_1 = seeded_phase8
    t0 = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
    txn1 = TransactionIn(id=uuid4(), ts=t0, account_id=acc_1, amount=Decimal("10.00"), currency="INR", channel="card")
    admit_with_group_lifecycle(engine, txn1)
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)
    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-rest")
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")

    champ = _make_bundle(alias="champion", version="1", prob=0.10, threshold=0.50)
    chal = _make_bundle(alias="challenger", version="2", prob=0.90, threshold=0.50)
    scorer_app = create_app(loader_fn=lambda: (champ, chal))

    deps.reset_deps()
    mem_store = MemoryStore(known_accounts={acc_1})
    monkeypatch.setattr(deps, "store", lambda: mem_store)
    monkeypatch.setattr(deps, "redis_client", lambda: r)
    monkeypatch.setattr(config, "ENABLE_M4_SCORING", True)
    monkeypatch.setattr(config, "SCORER_URL", "http://scorer.local")

    with TestClient(scorer_app) as scorer_client_tc, TestClient(ingestion_app) as ing_client:
        # Bridge ingestion httpx client directly to in-process scorer ASGI app
        def _post_to_scorer(url, json=None):
            path = "/" + url.split("://", 1)[1].split("/", 1)[1]
            return scorer_client_tc.post(path, json=json)

        monkeypatch.setattr(deps, "scorer_client", lambda: SimpleNamespace(post=_post_to_scorer))

        tx_id = str(uuid4())
        payload = {
            "id": tx_id,
            "ts": (t0 + timedelta(seconds=30)).isoformat(),
            "account_id": str(acc_1),
            "amount": "25.00",
            "currency": "INR",
            "channel": "card",
        }
        headers = {"X-Service-Key": config.SERVICE_KEY}

        # 1. Successful creation + scoring (201, decision=APPROVE), and cat__channel comes from champion's frequency_encoding
        res1 = ing_client.post("/api/v1/transactions", json=payload, headers=headers)
        assert res1.status_code == 201
        assert res1.json() == {"id": tx_id, "decision": "APPROVE", "duplicate": False}
        assert champ.model.last_df is not None
        assert float(champ.model.last_df["cat__channel"].iloc[0]) == pytest.approx(0.6)

        # 1b. Unknown channel in champion's frequency_encoding ("wallet" not in {"card","transfer","wallet"}? test unmapped)
        # Send "wallet" with a champion whose mapping only has {"card": 0.6, "transfer": 0.2} -> 0.0 fallback
        champ.frequency_encoding["channel"].pop("wallet", None)
        res_unk = ing_client.post(
            "/api/v1/transactions",
            json={
                "id": str(uuid4()),
                "ts": (t0 + timedelta(seconds=32)).isoformat(),
                "account_id": str(acc_1),
                "amount": "25.00",
                "currency": "INR",
                "channel": "wallet",
            },
            headers=headers,
        )
        assert res_unk.status_code == 201
        assert float(champ.model.last_df["cat__channel"].iloc[0]) == pytest.approx(0.0)
        champ.frequency_encoding["channel"]["wallet"] = 0.2

        # 2. Duplicate retry (200, duplicate=True, returns persisted decision without re-invoking scorer)
        tx3_id = str(uuid4())
        tx3_payload = {
            "id": tx3_id,
            "ts": (t0 + timedelta(seconds=35)).isoformat(),
            "account_id": str(acc_1),
            "amount": "100.00",
            "currency": "INR",
            "channel": "card",
        }
        assert ing_client.post("/api/v1/transactions", json=tx3_payload, headers=headers).status_code == 201
        champ.model.last_df = None
        res_dup = ing_client.post("/api/v1/transactions", json=tx3_payload, headers=headers)
        assert res_dup.status_code == 200
        assert res_dup.json() == {"id": tx3_id, "decision": "APPROVE", "duplicate": True}
        assert champ.model.last_df is None  # scorer was NOT called on already-scored duplicate

        # 2b. Already-scored duplicate still succeeds (200) from durable store even if Redis feat:acct is evicted
        r.delete(f"feat:acct:{acc_1}")
        res_dup_evicted = ing_client.post("/api/v1/transactions", json=tx3_payload, headers=headers)
        assert res_dup_evicted.status_code == 200
        assert res_dup_evicted.json() == {"id": tx3_id, "decision": "APPROVE", "duplicate": True}

        # 2c. Pending-scoring duplicate (prior scorer timeout) fails closed (503) when feat:acct is missing
        tx_pend_payload = {
            "id": str(uuid4()),
            "ts": (t0 + timedelta(seconds=38)).isoformat(),
            "account_id": str(acc_1),
            "amount": "15.00",
            "currency": "INR",
            "channel": "card",
        }
        monkeypatch.setattr(
            deps,
            "scorer_client",
            lambda: SimpleNamespace(post=MagicMock(side_effect=httpx.ReadTimeout("timeout"))),
        )
        assert ing_client.post("/api/v1/transactions", json=tx_pend_payload, headers=headers).status_code == 503
        r.delete(f"feat:acct:{acc_1}")
        monkeypatch.setattr(deps, "scorer_client", lambda: SimpleNamespace(post=_post_to_scorer))
        assert ing_client.post("/api/v1/transactions", json=tx_pend_payload, headers=headers).status_code == 503

        # 3. Rule-forced decline (amount > 50000)
        tx_big = str(uuid4())
        res_big = ing_client.post(
            "/api/v1/transactions",
            json={
                "id": tx_big,
                "ts": (t0 + timedelta(seconds=45)).isoformat(),
                "account_id": str(acc_1),
                "amount": "60000.00",
                "currency": "INR",
                "channel": "card",
            },
            headers=headers,
        )
        assert res_big.status_code == 201
        assert res_big.json()["decision"] == "DECLINE"

        # 4. Scorer timeout -> 503 (never returns fake decision)
        monkeypatch.setattr(
            deps,
            "scorer_client",
            lambda: SimpleNamespace(post=MagicMock(side_effect=httpx.ReadTimeout("timeout"))),
        )
        res_to = ing_client.post(
            "/api/v1/transactions",
            json={
                "id": str(uuid4()),
                "ts": (t0 + timedelta(seconds=50)).isoformat(),
                "account_id": str(acc_1),
                "amount": "12.00",
                "currency": "INR",
                "channel": "card",
            },
            headers=headers,
        )
        assert res_to.status_code == 503

        # 5. Scorer unavailable -> 503
        monkeypatch.setattr(
            deps,
            "scorer_client",
            lambda: SimpleNamespace(post=MagicMock(side_effect=httpx.ConnectError("down"))),
        )
        res_down = ing_client.post(
            "/api/v1/transactions",
            json={
                "id": str(uuid4()),
                "ts": (t0 + timedelta(seconds=55)).isoformat(),
                "account_id": str(acc_1),
                "amount": "12.00",
                "currency": "INR",
                "channel": "card",
            },
            headers=headers,
        )
        assert res_down.status_code == 503

        # 6. Invalid scorer payload -> 503
        bad_resp = SimpleNamespace(status_code=200, json=lambda: {"transaction_id": "wrong", "decision": "BOGUS"})
        monkeypatch.setattr(deps, "scorer_client", lambda: SimpleNamespace(post=MagicMock(return_value=bad_resp)))
        res_bad = ing_client.post(
            "/api/v1/transactions",
            json={
                "id": str(uuid4()),
                "ts": (t0 + timedelta(seconds=58)).isoformat(),
                "account_id": str(acc_1),
                "amount": "12.00",
                "currency": "INR",
                "channel": "card",
            },
            headers=headers,
        )
        assert res_bad.status_code == 503
    deps.reset_deps()


def test_scorer_standalone_requirements_and_isolated_imports():
    req_txt = (SCORER_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for pkg in ("fastapi", "uvicorn", "pydantic", "mlflow", "numpy", "pandas", "scikit-learn", "shap", "xgboost", "lightgbm"):
        assert pkg in req_txt, f"Missing {pkg} in services/transaction_scorer/requirements.txt"
    dockerfile = (SCORER_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "ml/src/" in dockerfile
    assert "PYTHONPATH=/app/ml/src" in dockerfile


def test_durable_idempotent_scoring_pg_a_b_retry_a_and_recovery(seeded_phase8, monkeypatch):
    """Real PostgreSQL + Real Redis:
    1. A -> B -> retry A returns A's exact persisted decision without calling scorer or mutating Redis.
    2. Scorer timeout leaves recoverable pending state; retry scores & persists; simulated restart keeps outcome.
    3. Concurrent save_risk_assessment resolves to single winner; account ownership conflict raises 409/error.
    4. Persistence failure returns 503 and does not falsely acknowledge scoring.
    """
    import threading
    from ingestion.persistence import DuplicateTransactionConflictError, PgStore

    engine, r, acc_1 = seeded_phase8
    t0 = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
    txn_seed = TransactionIn(id=uuid4(), ts=t0, account_id=acc_1, amount=Decimal("10.00"), currency="INR", channel="card")
    admit_with_group_lifecycle(engine, txn_seed)
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)
    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-dur")
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")

    champ = _make_bundle(alias="champion", version="1", prob=0.10, threshold=0.50)
    scorer_app = create_app(loader_fn=lambda: (champ, None))

    pg_store = PgStore(engine)
    deps.reset_deps()
    monkeypatch.setattr(deps, "store", lambda: pg_store)
    monkeypatch.setattr(deps, "redis_client", lambda: r)
    monkeypatch.setattr(config, "ENABLE_M4_SCORING", True)
    monkeypatch.setattr(config, "SCORER_URL", "http://scorer.local")

    scorer_calls = 0
    headers = {"X-Service-Key": config.SERVICE_KEY}

    try:
        with TestClient(scorer_app) as scorer_tc, TestClient(ingestion_app) as ing_tc:
            def _post_to_scorer(url, json=None):
                nonlocal scorer_calls
                scorer_calls += 1
                path = "/" + url.split("://", 1)[1].split("/", 1)[1]
                return scorer_tc.post(path, json=json)

            monkeypatch.setattr(deps, "scorer_client", lambda: SimpleNamespace(post=_post_to_scorer))

            # 1. Admit & score A (amount=25.00 -> APPROVE)
            tx_a = {
                "id": str(uuid4()),
                "ts": (t0 + timedelta(seconds=10)).isoformat(),
                "account_id": str(acc_1),
                "amount": "25.00",
                "currency": "INR",
                "channel": "card",
            }
            res_a = ing_tc.post("/api/v1/transactions", json=tx_a, headers=headers)
            assert res_a.status_code == 201
            assert res_a.json() == {"id": tx_a["id"], "decision": "APPROVE", "duplicate": False}
            assert scorer_calls == 1

            # 2. Admit & score B (amount=100.00 -> advances feat:acct:{acc_1} Welford state)
            tx_b = {
                "id": str(uuid4()),
                "ts": (t0 + timedelta(seconds=20)).isoformat(),
                "account_id": str(acc_1),
                "amount": "100.00",
                "currency": "INR",
                "channel": "card",
            }
            res_b = ing_tc.post("/api/v1/transactions", json=tx_b, headers=headers)
            assert res_b.status_code == 201
            assert scorer_calls == 2
            feat_before_retry = r.hgetall(f"feat:acct:{acc_1}")

            # 3. Retry A -> returns persisted APPROVE without calling scorer or mutating Redis
            res_a_retry = ing_tc.post("/api/v1/transactions", json=tx_a, headers=headers)
            assert res_a_retry.status_code == 200
            assert res_a_retry.json() == {"id": tx_a["id"], "decision": "APPROVE", "duplicate": True}
            assert scorer_calls == 2  # scorer NOT called again
            assert r.hgetall(f"feat:acct:{acc_1}") == feat_before_retry  # Redis NOT mutated

            # 4. Simulated process restart (new PgStore instance): persisted decision survives
            fresh_pg_store = PgStore(engine)
            assert fresh_pg_store.get_risk_decision(UUID(tx_a["id"]), account_id=acc_1) == "APPROVE"
            with pytest.raises(DuplicateTransactionConflictError):
                fresh_pg_store.get_risk_decision(UUID(tx_a["id"]), account_id=uuid4())

            # 5. Scorer timeout leaves recoverable pending state -> retry succeeds
            tx_p = {
                "id": str(uuid4()),
                "ts": (t0 + timedelta(seconds=30)).isoformat(),
                "account_id": str(acc_1),
                "amount": "30.00",
                "currency": "INR",
                "channel": "card",
            }
            monkeypatch.setattr(
                deps,
                "scorer_client",
                lambda: SimpleNamespace(post=MagicMock(side_effect=httpx.ReadTimeout("timeout"))),
            )
            assert ing_tc.post("/api/v1/transactions", json=tx_p, headers=headers).status_code == 503
            assert fresh_pg_store.get_risk_decision(UUID(tx_p["id"]), account_id=acc_1) is None

            monkeypatch.setattr(deps, "scorer_client", lambda: SimpleNamespace(post=_post_to_scorer))
            res_p_ok = ing_tc.post("/api/v1/transactions", json=tx_p, headers=headers)
            assert res_p_ok.status_code == 200
            assert res_p_ok.json() == {"id": tx_p["id"], "decision": "APPROVE", "duplicate": True}
            assert fresh_pg_store.get_risk_decision(UUID(tx_p["id"]), account_id=acc_1) == "APPROVE"

            # 6. Concurrent save_risk_assessment resolves to single persisted decision
            tx_c_id = uuid4()
            pg_store.store(
                TransactionIn(
                    id=tx_c_id,
                    ts=t0 + timedelta(seconds=40),
                    account_id=acc_1,
                    amount=Decimal("15.00"),
                    currency="INR",
                    channel="card",
                )
            )
            barrier = threading.Barrier(2)
            conc_out: list[str] = []
            lock_c = threading.Lock()

            def _save_worker(dec: str):
                barrier.wait(timeout=5.0)
                w_dec = PgStore(engine).save_risk_assessment(
                    txn_id=tx_c_id,
                    account_id=acc_1,
                    decision=dec,
                    champion_score=0.10,
                    rule_hits_count=0,
                    rule_forced_decline=False,
                    scorer_version="1",
                )
                with lock_c:
                    conc_out.append(w_dec)

            t1 = threading.Thread(target=_save_worker, args=("APPROVE",))
            t2 = threading.Thread(target=_save_worker, args=("DECLINE",))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            assert len(conc_out) == 2 and len(set(conc_out)) == 1

            # 7. Persistence failure does not falsely acknowledge scoring (returns 503)
            monkeypatch.setattr(
                pg_store,
                "save_risk_assessment",
                MagicMock(side_effect=RuntimeError("pg write failed")),
            )
            res_pf = ing_tc.post(
                "/api/v1/transactions",
                json={
                    "id": str(uuid4()),
                    "ts": (t0 + timedelta(seconds=50)).isoformat(),
                    "account_id": str(acc_1),
                    "amount": "12.00",
                    "currency": "INR",
                    "channel": "card",
                },
                headers=headers,
            )
            assert res_pf.status_code == 503
    finally:
        deps.reset_deps()
        ks = list(r.scan_iter(match=f"feat:acct:{acc_1}*")) + list(r.scan_iter(match=f"vel:acct:{acc_1}*")) + list(r.scan_iter(match=f"dist:acct:{acc_1}*"))
        if ks:
            r.delete(*ks)
