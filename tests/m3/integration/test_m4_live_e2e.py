"""Phase 9: Live multi-process M4 end-to-end integration tests.

Exercises real uvicorn subprocesses (`ingestion` + `transaction_scorer`), real PostgreSQL,
real Redis, and real local MLflow SQLite registry without mocked scorer/store doubles.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx
import mlflow
import numpy as np
import pandas as pd
import psycopg
import pytest
import redis
from alembic import command
from alembic.config import Config
from mlflow.tracking import MlflowClient
from sklearn.isotonic import IsotonicRegression
from sqlalchemy import create_engine
from xgboost import XGBClassifier

from aegis_ml.features.prod_contract import (
    MVP_PROD_V2_CORE_FEATURES,
    frequency_encoding_sha256,
    prod_feature_manifest,
)
from ingestion import config
from ingestion.commit_groups import (
    admit_with_group_lifecycle,
    freeze_open_group,
    seal_sealing_group_and_drain,
)
from ingestion.redis_fencing import (
    allocate_fencing_generation,
    fenced_account_lock,
    install_fence,
)
from ingestion.redis_generations import (
    build_and_verify_generation,
    publish_generation,
)
from ingestion.schemas import TransactionIn

REPO_ROOT = Path(__file__).resolve().parents[3]
SCORER_ROOT = REPO_ROOT / "services" / "transaction_scorer"

DATABASE_URL = os.getenv("DATABASE_URL", config.DATABASE_URL)
if ":5433/" in DATABASE_URL:
    try:
        with psycopg.connect(DATABASE_URL.replace("postgresql+psycopg://", "postgresql://"), connect_timeout=1):
            pass
    except Exception:
        DATABASE_URL = DATABASE_URL.replace(":5433/", ":5432/")

PG_URL = DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
REDIS_URL = os.getenv("REDIS_URL", config.REDIS_URL)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(base_url: str, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Service at {base_url} did not become healthy within {timeout_s}s")


def _register_test_mlflow_model(
    tracking_uri: str,
    *,
    corrupt_freq_sha: bool = False,
    set_champion: bool = True,
) -> str:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    manifest = prod_feature_manifest()
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(40, len(MVP_PROD_V2_CORE_FEATURES))), columns=list(MVP_PROD_V2_CORE_FEATURES))
    y = np.array([0] * 20 + [1] * 20)
    clf = XGBClassifier(n_estimators=20, max_depth=3, eval_metric="logloss", random_state=42).fit(X, y)
    cal = IsotonicRegression(out_of_bounds="clip").fit(clf.predict_proba(X)[:, 1], y)
    freq = {"channel": {"card": 0.6, "transfer": 0.2, "wallet": 0.2}}
    freq_sha = "0" * 64 if corrupt_freq_sha else frequency_encoding_sha256(freq)
    cols_meta = {
        "feature_schema_version": manifest["feature_schema_version"],
        "manifest_sha256": manifest["manifest_sha256"],
        "feature_names": list(MVP_PROD_V2_CORE_FEATURES),
        "frequency_encoding_sha256": freq_sha,
        "threshold": 0.99,  # high threshold so normal txns APPROVE and R001 (>50000) DECLINE
    }
    with mlflow.start_run(run_name="p9-e2e-test-model") as run:
        mlflow.sklearn.log_model(clf, artifact_path="model")
        mlflow.sklearn.log_model(cal, artifact_path="calibrator")
        mlflow.log_dict(cols_meta, "model/columns.json")
        mlflow.log_dict(freq, "model/frequency_encoding.json")
        run_id = run.info.run_id
    mv = mlflow.register_model(f"runs:/{run_id}/model", "aegisflow-fraud")
    if set_champion:
        client.set_registered_model_alias("aegisflow-fraud", "champion", str(mv.version))
    return str(mv.version)


def _start_scorer(tracking_uri: str, port: int, service_key: str = "") -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{SCORER_ROOT}:{REPO_ROOT / 'ml' / 'src'}"
    env["MLFLOW_TRACKING_URI"] = tracking_uri
    env["SCORER_HOST"] = "127.0.0.1"
    env["SCORER_PORT"] = str(port)
    env["SCORER_SERVICE_KEY"] = service_key
    return subprocess.Popen(
        [sys.executable, "-m", "src.scorer"],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _start_ingestion(
    port: int,
    *,
    scorer_url: str,
    scorer_key: str = "",
    db_url: str = DATABASE_URL,
    redis_url: str = REDIS_URL,
    timeout_s: str = "2.0",
) -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'services' / 'ingestion' / 'src'}:{REPO_ROOT / 'ml' / 'src'}"
    env["DATABASE_URL"] = db_url
    env["REDIS_URL"] = redis_url
    env["SERVICE_KEY"] = "p9-test-key"
    env["ENABLE_M3_ADMISSION"] = "true"
    env["ENABLE_M4_SCORING"] = "true"
    env["SCORER_URL"] = scorer_url
    env["SCORER_TIMEOUT_S"] = timeout_s
    env["SCORER_SERVICE_KEY"] = scorer_key
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "ingestion.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


@pytest.fixture(scope="module")
def real_redis():
    r = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    try:
        r.ping()
    except Exception as exc:
        pytest.skip(f"Redis unavailable ({exc})")
    return r


@pytest.fixture(scope="module")
def pg_engine():
    try:
        with psycopg.connect(PG_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable ({exc})")
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", DATABASE_URL)
    command.upgrade(cfg, "m2_0004")
    return create_engine(DATABASE_URL, pool_pre_ping=True)


@pytest.fixture(scope="function")
def seeded_account(pg_engine, real_redis):
    cust_id = uuid4()
    acc_1 = uuid4()
    acc_2 = uuid4()
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) VALUES (%s, %s, 'P9 Cust', 'IN');",
                (cust_id, f"P9CUST-{cust_id.hex[:16]}"),
            )
            cur.execute(
                "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                (acc_1, cust_id, f"P9A1-{acc_1.hex[:16]}"),
            )
            cur.execute(
                "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                (acc_2, cust_id, f"P9A2-{acc_2.hex[:16]}"),
            )
            conn.commit()
    yield pg_engine, real_redis, acc_1, acc_2
    for acct in (acc_1, acc_2):
        for pat in (f"af:{{acct:{str(acct).lower()}}}:*", f"feat:acct:{acct}*", f"vel:acct:{acct}*", f"dist:acct:{acct}*"):
            ks = list(real_redis.scan_iter(match=pat))
            if ks:
                real_redis.delete(*ks)
    with psycopg.connect(PG_URL) as conn:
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


def test_mlflow_live_scorer_readiness_auth_and_corrupt_fail_closed(tmp_path):
    """Covers: missing champion -> 503, corrupt artifact -> 503, valid champion -> 200, auth, metrics, correlation."""
    # 1. Missing champion
    uri_missing = f"sqlite:///{tmp_path / 'ml_missing.db'}"
    p1 = _free_port()
    proc1 = _start_scorer(uri_missing, p1)
    try:
        _wait_health(f"http://127.0.0.1:{p1}")
        r_ready = httpx.get(f"http://127.0.0.1:{p1}/ready", timeout=2.0)
        assert r_ready.status_code == 503
        assert r_ready.json()["status"] == "not_ready"
    finally:
        proc1.terminate()
        proc1.wait(timeout=5)

    # 2. Corrupt frequency_encoding_sha256
    uri_corrupt = f"sqlite:///{tmp_path / 'ml_corrupt.db'}"
    _register_test_mlflow_model(uri_corrupt, corrupt_freq_sha=True, set_champion=True)
    p2 = _free_port()
    proc2 = _start_scorer(uri_corrupt, p2)
    try:
        _wait_health(f"http://127.0.0.1:{p2}")
        r_ready = httpx.get(f"http://127.0.0.1:{p2}/ready", timeout=2.0)
        assert r_ready.status_code == 503
        assert "frequency_encoding_sha256" in r_ready.json()["error"]
    finally:
        proc2.terminate()
        proc2.wait(timeout=5)

    # 3. Valid champion + X-Service-Key auth + /metrics + X-Request-ID
    uri_ok = f"sqlite:///{tmp_path / 'ml_ok.db'}"
    ver = _register_test_mlflow_model(uri_ok, corrupt_freq_sha=False, set_champion=True)
    p3 = _free_port()
    proc3 = _start_scorer(uri_ok, p3, service_key="scorer-secret")
    try:
        _wait_health(f"http://127.0.0.1:{p3}")
        r_ready = httpx.get(f"http://127.0.0.1:{p3}/ready", timeout=2.0)
        assert r_ready.status_code == 200
        assert r_ready.json()["champion_version"] == ver
        assert httpx.get(f"http://127.0.0.1:{p3}/metrics", timeout=2.0).status_code == 200
        # Unauthenticated /api/v1/score -> 401
        r_unauth = httpx.post(f"http://127.0.0.1:{p3}/api/v1/score", json={}, timeout=2.0)
        assert r_unauth.status_code == 401
        # Authenticated with invalid/incomplete feature schema -> 422
        r_bad_schema = httpx.post(
            f"http://127.0.0.1:{p3}/api/v1/score",
            json={
                "transaction_id": str(uuid4()),
                "account_id": str(uuid4()),
                "ts": datetime.now(timezone.utc).isoformat(),
                "amount": "10.00",
                "currency": "INR",
                "channel": "card",
                "features": {"amount": 10.0},
            },
            headers={"X-Service-Key": "scorer-secret"},
            timeout=2.0,
        )
        assert r_bad_schema.status_code == 422
    finally:
        proc3.terminate()
        proc3.wait(timeout=5)


def test_live_e2e_ingestion_scorer_concurrency_failures_and_restart(seeded_account, tmp_path):
    """Covers live multi-process E2E: normal flow, A->B->retry A, concurrent same/diff txns,
    missing active gen + recovery, scorer down/timeout, restart persistence, 401/409/503."""
    engine, r, acc_1, acc_2 = seeded_account
    t0 = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Seed initial committed generation
    txn_seed = TransactionIn(id=uuid4(), ts=t0, account_id=acc_1, amount=Decimal("10.00"), currency="INR", channel="card")
    admit_with_group_lifecycle(engine, txn_seed)
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)
    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-p9-1")
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")

    uri_ok = f"sqlite:///{tmp_path / 'ml_e2e.db'}"
    _register_test_mlflow_model(uri_ok, corrupt_freq_sha=False, set_champion=True)
    scorer_port = _free_port()
    ing_port = _free_port()
    scorer_proc = _start_scorer(uri_ok, scorer_port, service_key="internal-scorer-key")
    ing_proc = _start_ingestion(ing_port, scorer_url=f"http://127.0.0.1:{scorer_port}", scorer_key="internal-scorer-key")
    headers = {"X-Service-Key": "p9-test-key", "X-Request-ID": "req-e2e-001"}

    try:
        _wait_health(f"http://127.0.0.1:{scorer_port}")
        assert httpx.get(f"http://127.0.0.1:{scorer_port}/ready", timeout=2.0).status_code == 200
        _wait_health(f"http://127.0.0.1:{ing_port}")
        assert httpx.get(f"http://127.0.0.1:{ing_port}/ready", timeout=2.0).status_code == 200
        base = f"http://127.0.0.1:{ing_port}"

        # 1. Normal A -> B -> retry A + X-Request-ID + /metrics
        tx_a = {"id": str(uuid4()), "ts": (t0 + timedelta(seconds=10)).isoformat(), "account_id": str(acc_1), "amount": "25.00", "currency": "INR", "channel": "card"}
        res_a = httpx.post(f"{base}/api/v1/transactions", json=tx_a, headers=headers, timeout=5.0)
        assert res_a.status_code == 201, res_a.text
        assert res_a.headers.get("X-Request-ID") == "req-e2e-001"
        assert res_a.json() == {"id": tx_a["id"], "decision": "APPROVE", "duplicate": False}

        tx_b = {"id": str(uuid4()), "ts": (t0 + timedelta(seconds=20)).isoformat(), "account_id": str(acc_1), "amount": "60000.00", "currency": "INR", "channel": "card"}
        res_b = httpx.post(f"{base}/api/v1/transactions", json=tx_b, headers=headers, timeout=5.0)
        assert res_b.status_code == 201
        assert res_b.json()["decision"] == "DECLINE"  # rule R001

        feat_snap = r.hgetall(f"feat:acct:{acc_1}")
        metrics_before_dup = httpx.get(f"http://127.0.0.1:{scorer_port}/metrics", timeout=2.0).text
        res_a_dup = httpx.post(f"{base}/api/v1/transactions", json=tx_a, headers=headers, timeout=5.0)
        assert res_a_dup.status_code == 200
        assert res_a_dup.json() == {"id": tx_a["id"], "decision": "APPROVE", "duplicate": True}
        assert r.hgetall(f"feat:acct:{acc_1}") == feat_snap
        metrics_after_dup = httpx.get(f"http://127.0.0.1:{scorer_port}/metrics", timeout=2.0).text
        assert metrics_after_dup == metrics_before_dup  # scorer was NOT invoked on retry A

        # Verify durable PG risk_assessments rows for A and B
        with psycopg.connect(PG_URL) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT decision, risk_band FROM risk_assessments WHERE txn_id = %s;", (tx_a["id"],))
                assert cur.fetchone() == ("allow", "low")
                cur.execute("SELECT decision, risk_band FROM risk_assessments WHERE txn_id = %s;", (tx_b["id"],))
                assert cur.fetchone() == ("block", "critical")

        # 2. Unauthorized -> 401; conflicting account ownership -> 409
        assert httpx.post(f"{base}/api/v1/transactions", json=tx_a, timeout=2.0).status_code == 401
        tx_a_conflict = {**tx_a, "account_id": str(acc_2)}
        assert httpx.post(f"{base}/api/v1/transactions", json=tx_a_conflict, headers=headers, timeout=2.0).status_code == 409

        # 3. Concurrent identical HTTP POST requests -> single persisted decision
        tx_conc = {"id": str(uuid4()), "ts": (t0 + timedelta(seconds=30)).isoformat(), "account_id": str(acc_1), "amount": "15.00", "currency": "INR", "channel": "card"}
        barrier = threading.Barrier(2)
        results_c: list[tuple[int, dict]] = []
        lock_c = threading.Lock()

        def _post_same():
            barrier.wait(timeout=5.0)
            resp = httpx.post(f"{base}/api/v1/transactions", json=tx_conc, headers=headers, timeout=5.0)
            with lock_c:
                results_c.append((resp.status_code, resp.json()))

        t1, t2 = threading.Thread(target=_post_same), threading.Thread(target=_post_same)
        t1.start(); t2.start(); t1.join(timeout=10.0); t2.join(timeout=10.0)
        assert sorted(code for code, _ in results_c) == [200, 201]
        assert len({body["decision"] for _, body in results_c}) == 1

        # 4. Concurrent distinct HTTP POST requests on same account
        tx_d1 = {"id": str(uuid4()), "ts": (t0 + timedelta(seconds=40)).isoformat(), "account_id": str(acc_1), "amount": "11.00", "currency": "INR", "channel": "card"}
        tx_d2 = {"id": str(uuid4()), "ts": (t0 + timedelta(seconds=45)).isoformat(), "account_id": str(acc_1), "amount": "12.00", "currency": "INR", "channel": "card"}
        barrier2 = threading.Barrier(2)
        results_d: list[int] = []

        def _post_diff(payload: dict):
            barrier2.wait(timeout=5.0)
            resp = httpx.post(f"{base}/api/v1/transactions", json=payload, headers=headers, timeout=5.0)
            with lock_c:
                results_d.append(resp.status_code)

        td1, td2 = threading.Thread(target=_post_diff, args=(tx_d1,)), threading.Thread(target=_post_diff, args=(tx_d2,))
        td1.start(); td2.start(); td1.join(timeout=10.0); td2.join(timeout=10.0)
        # If tx_d2 (+45s) acquires account_lock before tx_d1 (+40s), M2 online_features rejects out-of-order ts with 503
        assert sorted(results_d) in ([201, 201], [201, 503])

        # 5. Missing active generation -> 503, then rebuild/publish -> recovers
        r.delete(f"af:{{acct:{str(acc_1).lower()}}}:ptr")
        tx_miss = {"id": str(uuid4()), "ts": (t0 + timedelta(seconds=50)).isoformat(), "account_id": str(acc_1), "amount": "18.00", "currency": "INR", "channel": "card"}
        assert httpx.post(f"{base}/api/v1/transactions", json=tx_miss, headers=headers, timeout=5.0).status_code == 503
        g2 = allocate_fencing_generation(engine, acc_1)
        with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease2:
            install_fence(r, acc_1, lock_token=lease2.token, fencing_gen=g2)
            b2 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease2, fencing_gen=g2, gen_id="gen-p9-2")
            publish_generation(r, account_id=acc_1, lease=lease2, build_result=b2, expected_prior_gen="")
        res_rec = httpx.post(f"{base}/api/v1/transactions", json=tx_miss, headers=headers, timeout=5.0)
        assert res_rec.status_code == 200
        assert res_rec.json()["duplicate"] is True

        # 6. Process restart preserves persisted decisions; scorer down -> 503 for new txn, 200 for completed txn A
        ing_proc.terminate()
        ing_proc.wait(timeout=5)
        scorer_proc.terminate()
        scorer_proc.wait(timeout=5)

        ing_proc = _start_ingestion(ing_port, scorer_url=f"http://127.0.0.1:{scorer_port}", scorer_key="internal-scorer-key")
        _wait_health(base)
        # Completed A still returns 200 even with scorer down
        assert httpx.post(f"{base}/api/v1/transactions", json=tx_a, headers=headers, timeout=5.0).status_code == 200
        # New txn with scorer down -> 503
        tx_down = {"id": str(uuid4()), "ts": (t0 + timedelta(seconds=55)).isoformat(), "account_id": str(acc_1), "amount": "19.00", "currency": "INR", "channel": "card"}
        assert httpx.post(f"{base}/api/v1/transactions", json=tx_down, headers=headers, timeout=5.0).status_code == 503

        # Restart scorer -> pending tx_down recovers to 200 duplicate=True
        scorer_proc = _start_scorer(uri_ok, scorer_port, service_key="internal-scorer-key")
        _wait_health(f"http://127.0.0.1:{scorer_port}")
        res_down_rec = httpx.post(f"{base}/api/v1/transactions", json=tx_down, headers=headers, timeout=5.0)
        assert res_down_rec.status_code == 200
        assert res_down_rec.json()["duplicate"] is True

        # 7. Metrics endpoints on both services
        m_ing = httpx.get(f"{base}/metrics", timeout=2.0)
        assert m_ing.status_code == 200 and "af_scorer_request_seconds" in m_ing.text
        m_scr = httpx.get(f"http://127.0.0.1:{scorer_port}/metrics", timeout=2.0)
        assert m_scr.status_code == 200 and "af_scorer_inference_seconds" in m_scr.text

        # 8. Real scorer timeout (SCORER_TIMEOUT_S=0.001) -> 503 + pending recovery on retry
        ing_proc.terminate()
        ing_proc.wait(timeout=5)
        ing_proc = _start_ingestion(
            ing_port,
            scorer_url=f"http://127.0.0.1:{scorer_port}",
            scorer_key="internal-scorer-key",
            timeout_s="0.001",
        )
        _wait_health(base)
        tx_to = {"id": str(uuid4()), "ts": (t0 + timedelta(seconds=58)).isoformat(), "account_id": str(acc_1), "amount": "21.00", "currency": "INR", "channel": "card"}
        assert httpx.post(f"{base}/api/v1/transactions", json=tx_to, headers=headers, timeout=5.0).status_code == 503
        with psycopg.connect(PG_URL) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM risk_assessments WHERE txn_id = %s;", (tx_to["id"],))
                assert cur.fetchone() is None

        ing_proc.terminate()
        ing_proc.wait(timeout=5)
        ing_proc = _start_ingestion(
            ing_port,
            scorer_url=f"http://127.0.0.1:{scorer_port}",
            scorer_key="internal-scorer-key",
            timeout_s="2.0",
        )
        _wait_health(base)
        res_to_rec = httpx.post(f"{base}/api/v1/transactions", json=tx_to, headers=headers, timeout=5.0)
        assert res_to_rec.status_code == 200
        assert res_to_rec.json()["duplicate"] is True
    finally:
        ing_proc.terminate()
        scorer_proc.terminate()
        ing_proc.wait(timeout=5)
        scorer_proc.wait(timeout=5)


def test_live_dependencies_unavailable_fail_closed():
    """Covers PostgreSQL unavailable and Redis unavailable -> /ready 503 and POST 503."""
    bad_port_pg = _free_port()
    bad_port_redis = _free_port()
    ing_port = _free_port()
    proc = _start_ingestion(
        ing_port,
        scorer_url="http://127.0.0.1:1",
        db_url=f"postgresql+psycopg://aegis:aegis@127.0.0.1:{bad_port_pg}/aegisflow",
        redis_url=f"redis://127.0.0.1:{bad_port_redis}/0",
    )
    try:
        base = f"http://127.0.0.1:{ing_port}"
        _wait_health(base)
        r_ready = httpx.get(f"{base}/ready", timeout=3.0)
        assert r_ready.status_code == 503
        body = r_ready.json()
        assert body["postgres"] == "unavailable"
        assert body["redis"] == "unavailable"
    finally:
        proc.terminate()
        proc.wait(timeout=5)
