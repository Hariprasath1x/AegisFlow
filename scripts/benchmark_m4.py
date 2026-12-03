"""Phase 9 reproducible benchmarks:
1. Scorer standalone `/api/v1/score` & end-to-end `/api/v1/transactions` latency.
2. Redis 31-day logical memory & eviction-delta benchmark using actual M4 key patterns/TTLs.

Usage:
  PYTHONPATH=ml/src:services/ingestion/src .venv-m2/bin/python scripts/benchmark_m4.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx
import mlflow
import numpy as np
import pandas as pd
import psycopg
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
from ingestion.commit_groups import (
    admit_with_group_lifecycle,
    freeze_open_group,
    seal_sealing_group_and_drain,
)
from ingestion.redis_fencing import (
    SEEN_TXN_TTL_S,
    account_ptr_key,
    allocate_fencing_generation,
    fenced_account_lock,
    gen_meta_key,
    install_fence,
)
from ingestion.redis_generations import (
    FEAT_TTL_S,
    VEL_WINDOWS_S,
    build_and_verify_generation,
    gen_feat_key,
    gen_readers_key,
    gen_vel_key,
    publish_generation,
)
from ingestion.redis_lifecycle import cleanup_generation
from ingestion.schemas import TransactionIn

REPO_ROOT = Path(__file__).resolve().parents[1]
SCORER_ROOT = REPO_ROOT / "services" / "transaction_scorer"
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://aegis:aegis@localhost:5432/aegisflow")
PG_URL = DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=1.0).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for {url}/health")


def _percentiles(lat_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(lat_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def run_latency_benchmark(*, warmup: int = 20, samples: int = 100) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tracking_uri = f"sqlite:///{tmp_path / 'bench_mlflow.db'}"
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        manifest = prod_feature_manifest()

        rng = np.random.default_rng(7)
        X = pd.DataFrame(rng.normal(size=(200, len(MVP_PROD_V2_CORE_FEATURES))), columns=list(MVP_PROD_V2_CORE_FEATURES))
        y = (rng.random(200) > 0.9).astype(int)
        clf = XGBClassifier(n_estimators=100, max_depth=4, eval_metric="logloss", random_state=7).fit(X, y)
        cal = IsotonicRegression(out_of_bounds="clip").fit(clf.predict_proba(X)[:, 1], y)
        freq = {"channel": {"card": 0.6, "transfer": 0.2, "wallet": 0.2}}
        cols_meta = {
            "feature_schema_version": manifest["feature_schema_version"],
            "manifest_sha256": manifest["manifest_sha256"],
            "feature_names": list(MVP_PROD_V2_CORE_FEATURES),
            "frequency_encoding_sha256": frequency_encoding_sha256(freq),
            "threshold": 0.5,
        }
        with mlflow.start_run(run_name="p9-bench-xgb") as run:
            mlflow.sklearn.log_model(clf, artifact_path="model")
            mlflow.sklearn.log_model(cal, artifact_path="calibrator")
            mlflow.log_dict(cols_meta, "model/columns.json")
            mlflow.log_dict(freq, "model/frequency_encoding.json")
            run_id = run.info.run_id
        mv = mlflow.register_model(f"runs:/{run_id}/model", "aegisflow-fraud")
        client.set_registered_model_alias("aegisflow-fraud", "champion", str(mv.version))

        scorer_port = _free_port()
        ing_port = _free_port()
        env_s = {**os.environ, "PYTHONPATH": f"{SCORER_ROOT}:{REPO_ROOT / 'ml' / 'src'}", "MLFLOW_TRACKING_URI": tracking_uri, "SCORER_HOST": "127.0.0.1", "SCORER_PORT": str(scorer_port)}
        env_i = {**os.environ, "PYTHONPATH": f"{REPO_ROOT / 'services' / 'ingestion' / 'src'}:{REPO_ROOT / 'ml' / 'src'}", "DATABASE_URL": DATABASE_URL, "REDIS_URL": REDIS_URL, "SERVICE_KEY": "bench-key", "ENABLE_M3_ADMISSION": "true", "ENABLE_M4_SCORING": "true", "SCORER_URL": f"http://127.0.0.1:{scorer_port}", "SCORER_TIMEOUT_S": "2.0"}

        s_proc = subprocess.Popen([sys.executable, "-m", "src.scorer"], cwd=str(REPO_ROOT), env=env_s, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        i_proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "ingestion.main:app", "--host", "127.0.0.1", "--port", str(ing_port)], cwd=str(REPO_ROOT), env=env_i, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        cust_id, acc_1 = uuid4(), uuid4()
        r = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        try:
            _wait_health(f"http://127.0.0.1:{scorer_port}")
            _wait_health(f"http://127.0.0.1:{ing_port}")
            assert httpx.get(f"http://127.0.0.1:{scorer_port}/ready", timeout=2.0).status_code == 200

            cfg = Config(str(REPO_ROOT / "alembic.ini"))
            cfg.set_main_option("sqlalchemy.url", DATABASE_URL)
            command.upgrade(cfg, "m2_0004")
            engine = create_engine(DATABASE_URL)

            with psycopg.connect(PG_URL) as conn:
                with conn.cursor() as cur:
                    cur.execute("INSERT INTO customers (customer_id, external_ref, full_name, country_code) VALUES (%s, %s, 'Bench', 'IN');", (cust_id, f"BENCH-{cust_id.hex[:16]}"))
                    cur.execute("INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);", (acc_1, cust_id, f"BA-{acc_1.hex[:16]}"))
                    conn.commit()

            t0 = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
            admit_with_group_lifecycle(engine, TransactionIn(id=uuid4(), ts=t0, account_id=acc_1, amount=Decimal("10.00"), currency="INR", channel="card"))
            freeze_open_group(engine, acc_1)
            seal_sealing_group_and_drain(engine, acc_1)
            g1 = allocate_fencing_generation(engine, acc_1)
            with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
                install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
                b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-bench")
                publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")

            feats = {name: 0.0 for name in MVP_PROD_V2_CORE_FEATURES}
            feats["amount"] = 25.0
            feats["log_amount"] = float(np.log1p(25.0))
            feats["cat__channel"] = 0.6
            score_payload = {"transaction_id": str(uuid4()), "account_id": str(acc_1), "ts": t0.isoformat(), "amount": "25.00", "currency": "INR", "channel": "card", "features": feats}

            def _bench_scorer(conc: int, n: int) -> dict:
                import threading
                lat: list[float] = []
                errs = 0
                timeouts = 0
                tls = threading.local()

                def _get_hc() -> httpx.Client:
                    if not hasattr(tls, "hc"):
                        tls.hc = httpx.Client(timeout=5.0)
                    return tls.hc

                with httpx.Client(timeout=5.0) as warm_hc:
                    for _ in range(warmup):
                        warm_hc.post(f"http://127.0.0.1:{scorer_port}/api/v1/score", json=score_payload)
                t_start = time.perf_counter()

                def _one():
                    s0 = time.perf_counter()
                    try:
                        resp = _get_hc().post(f"http://127.0.0.1:{scorer_port}/api/v1/score", json=score_payload)
                        return resp.status_code, (time.perf_counter() - s0) * 1000.0, False
                    except httpx.TimeoutException:
                        return 0, (time.perf_counter() - s0) * 1000.0, True

                with ThreadPoolExecutor(max_workers=conc) as pool:
                    futs = [pool.submit(_one) for _ in range(n)]
                    for f in as_completed(futs):
                        code, ms, is_to = f.result()
                        if is_to:
                            timeouts += 1
                        elif code != 200:
                            errs += 1
                        lat.append(ms)
                elapsed = time.perf_counter() - t_start
                return {"concurrency": conc, "samples": n, "errors": errs, "timeouts": timeouts, "rps": round(n / elapsed, 2), **_percentiles(lat)}

            def _bench_e2e(n: int) -> dict:
                lat: list[float] = []
                errs = 0
                timeouts = 0
                hdrs = {"X-Service-Key": "bench-key"}
                with httpx.Client(timeout=5.0) as hc:
                    t_start = time.perf_counter()
                    for idx in range(n):
                        payload = {"id": str(uuid4()), "ts": (t0 + timedelta(seconds=10 + idx)).isoformat(), "account_id": str(acc_1), "amount": "25.00", "currency": "INR", "channel": "card"}
                        s0 = time.perf_counter()
                        try:
                            resp = hc.post(f"http://127.0.0.1:{ing_port}/api/v1/transactions", json=payload, headers=hdrs)
                            lat.append((time.perf_counter() - s0) * 1000.0)
                            if resp.status_code != 201:
                                errs += 1
                        except httpx.TimeoutException:
                            timeouts += 1
                            lat.append((time.perf_counter() - s0) * 1000.0)
                    elapsed = time.perf_counter() - t_start
                return {"concurrency": 1, "samples": n, "errors": errs, "timeouts": timeouts, "rps": round(n / elapsed, 2), **_percentiles(lat)}

            return {
                "environment": {"python": platform.python_version(), "machine": platform.machine(), "cpu_count": os.cpu_count()},
                "scorer_c1_run1": _bench_scorer(1, samples),
                "scorer_c8_run2": _bench_scorer(8, samples),
                "e2e_ingestion_c1": _bench_e2e(100),
            }
        finally:
            s_proc.terminate(); i_proc.terminate()
            for p in (s_proc, i_proc):
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=2)
            for pat in (f"af:{{acct:{str(acc_1).lower()}}}:*", f"feat:acct:{acc_1}*", f"vel:acct:{acc_1}*", f"dist:acct:{acc_1}*"):
                ks = list(r.scan_iter(match=pat))
                if ks:
                    r.delete(*ks)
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


def run_redis_31d_memory_benchmark(*, accounts: int = 100, txns_per_acct_per_day: int = 5) -> dict:
    bench_url = REDIS_URL.rsplit("/", 1)[0] + "/14"
    r = redis.Redis.from_url(bench_url, decode_responses=True)
    r.flushdb()
    evicted_before = int(r.info("stats").get("evicted_keys", 0))
    mem_before = int(r.info("memory")["used_memory"])

    base_ts_us = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp() * 1_000_000)
    pipe = r.pipeline(transaction=False)
    sample_retired_acc = None
    for a_idx in range(accounts):
        acc_id = uuid4()
        if sample_retired_acc is None:
            sample_retired_acc = acc_id
        gen_id = "gen-0001"
        pipe.hset(account_ptr_key(acc_id), mapping={"active_gen": gen_id, "fencing_gen": "1"})
        pipe.hset(gen_meta_key(acc_id, gen_id), mapping={"status": "ACTIVE", "checkpoint_seq": "31"})
        pipe.expire(gen_meta_key(acc_id, gen_id), FEAT_TTL_S)
        pipe.hset(
            gen_feat_key(acc_id, gen_id),
            mapping={
                "w_count": str(31 * txns_per_acct_per_day),
                "w_mean_minor": "2500",
                "w_m2_minor": "100000",
                "max_amt_minor": "50000",
            },
        )
        pipe.expire(gen_feat_key(acc_id, gen_id), FEAT_TTL_S)
        pipe.zadd(gen_readers_key(acc_id, gen_id), {"reader-1": float(base_ts_us + 60_000_000)})
        pipe.expire(gen_readers_key(acc_id, gen_id), 60)

        # Populate all 5 rolling velocity ZSETs (1m, 1h, 24h, 7d with 8d TTL; 30d with 31d TTL)
        for win_name, win_s in VEL_WINDOWS_S.items():
            z_key = gen_vel_key(acc_id, gen_id, win_name)
            if win_name == "30d":
                members = {
                    f"txn-{a_idx}-{d}-{k}:2500": base_ts_us + (d * 86400 + k) * 1_000_000
                    for d in range(31)
                    for k in range(txns_per_acct_per_day)
                }
                ttl_s = FEAT_TTL_S
            elif win_name == "7d":
                members = {
                    f"txn-{a_idx}-{d}-{k}:2500": base_ts_us + (d * 86400 + k) * 1_000_000
                    for d in range(24, 31)
                    for k in range(txns_per_acct_per_day)
                }
                ttl_s = SEEN_TXN_TTL_S
            else:
                members = {
                    f"txn-{a_idx}-30-{k}:2500": base_ts_us + (30 * 86400 + k) * 1_000_000
                    for k in range(txns_per_acct_per_day)
                }
                ttl_s = SEEN_TXN_TTL_S
            pipe.zadd(z_key, members)
            pipe.expire(z_key, ttl_s)

        # seen:txn:* dedup keys for the 8d retention window
        for d in range(23, 31):
            for k in range(txns_per_acct_per_day):
                pipe.set(f"seen:txn:acct-{a_idx}-{d}-{k}", "1", ex=SEEN_TXN_TTL_S)

        if (a_idx + 1) % 20 == 0:
            pipe.execute()
            pipe = r.pipeline(transaction=False)
    pipe.execute()

    # Exercise retired generation cleanup on sample_retired_acc
    retired_deleted = 0
    if sample_retired_acc is not None:
        r.hset(
            gen_meta_key(sample_retired_acc, "gen-0000"),
            mapping={"generation_id": "gen-0000", "build_status": "RETIRED", "retired_at": "1"},
        )
        r.hset(gen_feat_key(sample_retired_acc, "gen-0000"), mapping={"w_count": "1"})
        res_clean = cleanup_generation(r, sample_retired_acc, "gen-0000", grace_ms=0)
        retired_deleted = int(res_clean.deleted_keys_count)

    mem_info = r.info("memory")
    evicted_after = int(r.info("stats").get("evicted_keys", 0))
    dbsize = int(r.dbsize())
    delta_bytes = int(mem_info["used_memory"]) - mem_before
    r.flushdb()
    return {
        "accounts": accounts,
        "txns_per_acct_per_day": txns_per_acct_per_day,
        "logical_days": 31,
        "total_logical_txns": accounts * 31 * txns_per_acct_per_day,
        "dbsize_keys": dbsize,
        "used_memory_delta_bytes": delta_bytes,
        "bytes_per_account": round(delta_bytes / max(accounts, 1), 2),
        "used_memory_peak_human": mem_info.get("used_memory_peak_human"),
        "retired_gen_cleanup_deleted_keys": retired_deleted,
        "evicted_keys_delta": evicted_after - evicted_before,
        "note": (
            "Measures all 5 rolling ZSETs (1m/1h/24h/7d/30d), feat, meta, ptr, readers, and 8d seen:txn:* keys "
            "at 100 accounts. No owner-approved Redis memory ceiling is defined in ADR-0006; production sizing "
            "must account for Redis allocator fragmentation, replication/AOF buffers, and peak retired-gen overlap."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "latency", "redis-memory"], default="all")
    args = ap.parse_args()
    out: dict = {}
    if args.mode in ("all", "latency"):
        out["latency"] = run_latency_benchmark()
    if args.mode in ("all", "redis-memory"):
        out["redis_31d_memory"] = run_redis_31d_memory_benchmark()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
