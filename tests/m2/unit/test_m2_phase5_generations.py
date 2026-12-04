"""Phase 5 tests: Generation materialization, 9-key canonical digest, verification,
and atomic PUBLISH_GENERATION publication against real Redis and PostgreSQL (ADR-0006).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest
import redis
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine

from ingestion import config
from ingestion.commit_groups import (
    admit_with_group_lifecycle,
    freeze_open_group,
    seal_sealing_group_and_drain,
)
from ingestion.redis_fencing import (
    AccountLockLostError,
    RedisFenceError,
    account_lock_key,
    account_ptr_key,
    allocate_fencing_generation,
    fenced_account_lock,
    gen_meta_key,
    gen_pending_key,
    gen_pending_txns_key,
    install_fence,
    redis_hash_slot,
    seen_txn_key,
)
from ingestion.redis_generations import (
    GenerationVerificationError,
    PUBLISH_GENERATION_LUA,
    RESERVE_GENERATION_LUA,
    _fetch_pg_generation_snapshot,
    build_and_verify_generation,
    compute_canonical_digest,
    datetime_to_epoch_us,
    gen_feat_key,
    gen_key_family,
    gen_readers_key,
    gen_vel_key,
    publish_generation,
)
from ingestion.schemas import TransactionIn


DATABASE_URL = os.getenv("DATABASE_URL", config.DATABASE_URL)
if ":5433/" in DATABASE_URL:
    try:
        with psycopg.connect(DATABASE_URL.replace("postgresql+psycopg://", "postgresql://"), connect_timeout=1):
            pass
    except Exception:
        DATABASE_URL = DATABASE_URL.replace(":5433/", ":5432/")

PG_URL = DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
REDIS_URL = os.getenv("REDIS_URL", config.REDIS_URL)
REPO_ROOT = Path(__file__).resolve().parents[3]


def _alembic_cfg() -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", DATABASE_URL)
    return cfg


@pytest.fixture(scope="module")
def real_redis():
    client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    try:
        client.ping()
    except Exception as exc:
        pytest.skip(f"Redis unavailable ({exc}); skipping Phase 5 tests.")
    return client


@pytest.fixture(scope="module")
def pg_phase5_engine():
    try:
        with psycopg.connect(PG_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable ({exc}); skipping Phase 5 tests.")
    command.upgrade(_alembic_cfg(), "m2_0004")
    return create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=8, max_overflow=4)


@pytest.fixture(scope="function")
def seeded_phase5(pg_phase5_engine, real_redis):
    cust_id = uuid4()
    acc_1 = uuid4()

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) "
                "VALUES (%s, %s, 'Phase5 Cust', 'IN');",
                (cust_id, f"CUST-{cust_id.hex[:20]}"),
            )
            cur.execute(
                "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                (acc_1, cust_id, f"P5A1-{acc_1.hex[:20]}"),
            )
            conn.commit()

    yield pg_phase5_engine, real_redis, acc_1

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


def _ts(sec: int) -> datetime:
    return datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=sec)


def _txn(acc_1: UUID, sec: int, amount: str = "100.00") -> TransactionIn:
    return TransactionIn(
        id=uuid4(),
        ts=_ts(sec),
        account_id=acc_1,
        amount=Decimal(amount),
        currency="INR",
        channel="card",
    )


# ============================================================================
# 1. Canonical Digest Golden Vector, Precision, -0.0, NaN/Inf, Hash Slots
# ============================================================================


def test_canonical_digest_golden_vector_and_edge_cases():
    acc_1 = UUID("11111111-1111-1111-1111-111111111111")
    gen_id = "g-golden"

    # Cold start golden vector (9 length-prefixed components)
    expected_components = [
        {
            "account_id": str(acc_1),
            "expected_key_family": gen_key_family(acc_1, gen_id),
            "generation_id": gen_id,
            "source_checkpoint_seq": 0,
            "source_fencing_gen": 1,
        },
        {
            "checkpoint_seq": 0,
            "committed_ts_us": None,
            "max_amt_minor": 0,
            "w_count": 0,
            "w_m2_minor": "0",
            "w_mean_minor": "0",
        },
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    ]
    h = hashlib.sha256()
    for comp in expected_components:
        b = json.dumps(comp, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        h.update(struct.pack(">I", len(b)))
        h.update(b)
    golden = h.hexdigest()

    d1 = compute_canonical_digest(
        account_id=acc_1,
        generation_id=gen_id,
        source_checkpoint_seq=0,
        source_fencing_gen=1,
        committed_ts_us=None,
        w_count=0,
        w_mean_minor=0.0,
        w_m2_minor=-0.0,  # negative zero normalized to 0.0
        max_amt_minor=0,
        pending_items=[],
        pending_txns=[],
        vel_items={},
    )
    assert d1 == golden

    # Non-finite floats rejected
    with pytest.raises(ValueError):
        compute_canonical_digest(
            account_id=acc_1,
            generation_id=gen_id,
            source_checkpoint_seq=0,
            source_fencing_gen=1,
            committed_ts_us=None,
            w_count=0,
            w_mean_minor=float("nan"),
            w_m2_minor=0.0,
            max_amt_minor=0,
            pending_items=[],
            pending_txns=[],
            vel_items={},
        )
    with pytest.raises(ValueError):
        compute_canonical_digest(
            account_id=acc_1,
            generation_id=gen_id,
            source_checkpoint_seq=0,
            source_fencing_gen=1,
            committed_ts_us=None,
            w_count=0,
            w_mean_minor=float("inf"),
            w_m2_minor=0.0,
            max_amt_minor=0,
            pending_items=[],
            pending_txns=[],
            vel_items={},
        )

    # Exact integer microsecond conversion
    ts_us = datetime_to_epoch_us(datetime(2026, 5, 1, 0, 0, 0, 123456, tzinfo=timezone.utc))
    assert ts_us % 1_000_000 == 123456

    # All 10 generation keys + lock + ptr share exact Cluster hash slot
    all_keys = [
        account_lock_key(acc_1),
        account_ptr_key(acc_1),
        gen_meta_key(acc_1, gen_id),
        gen_feat_key(acc_1, gen_id),
        gen_pending_key(acc_1, gen_id),
        gen_pending_txns_key(acc_1, gen_id),
        gen_readers_key(acc_1, gen_id),
        *(gen_vel_key(acc_1, gen_id, w) for w in ("1m", "1h", "24h", "7d", "30d")),
    ]
    assert len({redis_hash_slot(k) for k in all_keys}) == 1


# ============================================================================
# 2. Materialization, Exclusion of Deferred/Late, Rebuild & Publication
# ============================================================================


def test_materialize_verify_publish_replace_and_rebuild(seeded_phase5):
    engine, r, acc_1 = seeded_phase5

    # Commit group 1 (t=100, two txns), defer t=200, and admit late t=50 (SKIPPED_LATE)
    t1 = _txn(acc_1, 100, "10.00")
    t2 = _txn(acc_1, 100, "20.00")
    t_def = _txn(acc_1, 200, "30.00")
    t_late = _txn(acc_1, 50, "99.00")
    admit_with_group_lifecycle(engine, t1)
    admit_with_group_lifecycle(engine, t2)
    admit_with_group_lifecycle(engine, t_def)  # freezes t=100 -> SEALING, defers t=200
    admit_with_group_lifecycle(engine, t_late)  # SKIPPED_LATE
    seal = seal_sealing_group_and_drain(engine, acc_1)  # commits 100, drains 200 -> OPEN
    assert seal is not None and seal.checkpoint_seq == 1

    g_num = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g_num)

        # Build & verify gen_1
        b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g_num, gen_id="gen-1")
        assert b1.build_status == "READY"
        assert b1.source_checkpoint_seq == 1
        assert b1.expected_pending_count == 1  # only t_def (OPEN), not t_late or committed
        assert b1.expected_zset_counts["1m"] == 2
        assert b1.expected_zset_counts["30d"] == 2

        # First publication
        p1 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")
        assert p1.generation_id == "gen-1"
        assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-1"
        assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "ACTIVE"

        # Simulate partial Redis data loss with surviving seen:<txn_id> (Phase 4 Observation #1)
        r.set(seen_txn_key(acc_1, t_def.id), "1", ex=3600)
        r.delete(gen_feat_key(acc_1, "gen-1"), gen_pending_key(acc_1, "gen-1"), gen_pending_txns_key(acc_1, "gen-1"))

        # Rebuild gen-2 from PG authoritative truth and replace gen-1
        b2 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g_num, gen_id="gen-2")
        p2 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
        assert p2.retired_generation_id == "gen-1"
        assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-2"
        assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "ACTIVE"
        assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "RETIRED"
        assert r.hget(gen_meta_key(acc_1, "gen-1"), "retired_at") is not None


# ============================================================================
# 3. Verification Failures & Stale Publisher Rejection
# ============================================================================


def test_verification_failures_mark_retired_and_preserve_active_ptr(seeded_phase5, monkeypatch):
    engine, r, acc_1 = seeded_phase5
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)

    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-ok")
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")

        # Non-empty readers:<g> during VERIFYING fails verification & marks gen-bad RETIRED; active_gen stays gen-ok
        orig_verify = __import__("ingestion.redis_generations", fromlist=["_verify_materialized_generation_in_redis"])._verify_materialized_generation_in_redis

        def _inject_reader_then_verify(*args, **kwargs):
            r.zadd(gen_readers_key(acc_1, "gen-bad"), {"reader-1": 9_999_999_999_000})
            return orig_verify(*args, **kwargs)

        monkeypatch.setattr("ingestion.redis_generations._verify_materialized_generation_in_redis", _inject_reader_then_verify)
        with pytest.raises(GenerationVerificationError, match="readers"):
            build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-bad")
        assert r.hget(gen_meta_key(acc_1, "gen-bad"), "build_status") == "RETIRED"
        assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-ok"

        # Tamper feat before READY -> fails digest, marks gen-tamper RETIRED
        def _tamper_then_verify(*args, **kwargs):
            r.hset(gen_feat_key(acc_1, "gen-tamper"), "max_amt_minor", "9999999")
            return orig_verify(*args, **kwargs)

        monkeypatch.setattr("ingestion.redis_generations._verify_materialized_generation_in_redis", _tamper_then_verify)
        with pytest.raises(GenerationVerificationError, match="Digest mismatch"):
            build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-tamper")
        assert r.hget(gen_meta_key(acc_1, "gen-tamper"), "build_status") == "RETIRED"
        assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-ok"


def test_stale_publisher_and_non_ready_generation_rejected(seeded_phase5):
    engine, r, acc_1 = seeded_phase5
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)

    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease1:
        install_fence(r, acc_1, lock_token=lease1.token, fencing_gen=g1)
        b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease1, fencing_gen=g1, gen_id="gen-w1")

        # Cannot publish if build_status is not READY
        r.hset(gen_meta_key(acc_1, "gen-w1"), "build_status", "BUILDING")
        with pytest.raises(RedisFenceError) as exc_nr:
            publish_generation(r, account_id=acc_1, lease=lease1, build_result=b1, expected_prior_gen="")
        assert exc_nr.value.code == "GENERATION_NOT_READY"
        r.hset(gen_meta_key(acc_1, "gen-w1"), "build_status", "READY")

    # W2 takes over lock + G2
    g2 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease2:
        install_fence(r, acc_1, lock_token=lease2.token, fencing_gen=g2)
        # W1 resumes with stale lease1 -> rejected client-side by lease.assert_held()
        with pytest.raises(AccountLockLostError):
            publish_generation(r, account_id=acc_1, lease=lease1, build_result=b1, expected_prior_gen="")
        # Even bypassing client check, PUBLISH_GENERATION_LUA rejects stale lock_token with LOCK_LOST
        raw_lock_err = r.eval(
            PUBLISH_GENERATION_LUA,
            4,
            account_lock_key(acc_1),
            account_ptr_key(acc_1),
            gen_meta_key(acc_1, b1.generation_id),
            gen_meta_key(acc_1, "__none__"),
            lease1.token,
            str(b1.source_fencing_gen),
            b1.generation_id,
            "",
            str(b1.source_checkpoint_seq),
            b1.canonical_digest,
        )
        assert raw_lock_err == ["err", "LOCK_LOST"]
        # Valid lease2 publishing stale G1 build_result is rejected server-side with STALE_FENCING_GEN
        with pytest.raises(RedisFenceError) as exc_stale:
            publish_generation(r, account_id=acc_1, lease=lease2, build_result=b1, expected_prior_gen="")
        assert exc_stale.value.code == "STALE_FENCING_GEN"


# ============================================================================
# 4. Targeted Hardening Corrections A, B, C (Real PG + Real Redis)
# ============================================================================


def test_pg_snapshot_isolation_repeatable_read_blocks_mid_snapshot_mutation(seeded_phase5, monkeypatch):
    """Correction A: _fetch_pg_generation_snapshot runs under REPEATABLE READ so concurrent
    admit_with_group_lifecycle commits between SELECTs cannot produce a mixed snapshot.
    """
    engine, _r, acc_1 = seeded_phase5
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)
    g1 = allocate_fencing_generation(engine, acc_1)

    after_first_select = threading.Event()
    concurrent_committed = threading.Event()
    observed_isolation: list[str] = []

    orig_connect = engine.connect

    class _SyncConnProxy:
        def __init__(self, inner):
            self._inner = inner
            self._select_count = 0

        def execution_options(self, **kw):
            return _SyncConnProxy(self._inner.execution_options(**kw))

        def begin(self):
            return self._inner.begin()

        def execute(self, stmt, *args, **kwargs):
            res = self._inner.execute(stmt, *args, **kwargs)
            self._select_count += 1
            if self._select_count == 1:
                iso = self._inner.exec_driver_sql("SHOW transaction_isolation").scalar_one()
                observed_isolation.append(str(iso))
                after_first_select.set()
                assert concurrent_committed.wait(timeout=5.0), "Timed out waiting for concurrent PG commit"
            return res

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    monkeypatch.setattr(engine, "connect", lambda: _SyncConnProxy(orig_connect()))

    snap_holder: list[dict] = []
    err_holder: list[BaseException] = []

    def _run_snapshot():
        try:
            snap_holder.append(_fetch_pg_generation_snapshot(engine, acc_1, g1))
        except BaseException as exc:
            err_holder.append(exc)

    admit_engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    try:
        t_snap = threading.Thread(target=_run_snapshot)
        t_snap.start()
        assert after_first_select.wait(timeout=5.0), "Snapshot did not reach first SELECT"

        # Concurrent independent PG connection admits a new OPEN row (does not change checkpoint_seq)
        admit_with_group_lifecycle(admit_engine, _txn(acc_1, 200, "55.00"))
        concurrent_committed.set()
        t_snap.join(timeout=5.0)
    finally:
        admit_engine.dispose()

    assert not err_holder
    assert observed_isolation == ["repeatable read"]
    assert len(snap_holder) == 1
    # Snapshot must NOT see the t=200 row committed after the REPEATABLE READ snapshot began
    assert snap_holder[0]["pending_items"] == []
    assert snap_holder[0]["checkpoint_seq"] == 1


def test_generation_id_collision_protection_and_concurrent_reservation(seeded_phase5):
    """Correction B: atomic RESERVE_GENERATION_LUA rejects active, READY, incomplete,
    and concurrent generation_id collisions without mutating existing data or ptr.
    """
    engine, r, acc_1 = seeded_phase5
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)

    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)

        # 1. Active generation collision
        b_act = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-act")
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b_act, expected_prior_gen="")
        meta_before = r.hgetall(gen_meta_key(acc_1, "gen-act"))
        with pytest.raises(GenerationVerificationError, match="collision"):
            build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-act")
        assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-act"
        assert r.hgetall(gen_meta_key(acc_1, "gen-act")) == meta_before

        # 2. READY generation collision
        b_rdy = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-rdy")
        with pytest.raises(GenerationVerificationError, match="collision"):
            build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-rdy")
        assert r.hget(gen_meta_key(acc_1, "gen-rdy"), "build_status") == "READY"
        assert r.hget(gen_meta_key(acc_1, "gen-rdy"), "canonical_digest") == b_rdy.canonical_digest

        # 3. Incomplete generation collision (BUILDING metadata already present)
        r.hset(gen_meta_key(acc_1, "gen-inc"), mapping={"account_id": str(acc_1), "build_status": "BUILDING"})
        with pytest.raises(GenerationVerificationError, match="collision"):
            build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-inc")
        assert r.hget(gen_meta_key(acc_1, "gen-inc"), "build_status") == "BUILDING"
        assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-act"

        # 4. Foreign-account metadata collision on acc_1's keyspace rejected fail-closed
        other_acc = uuid4()
        r.hset(gen_meta_key(acc_1, "gen-foreign"), mapping={"account_id": str(other_acc), "build_status": "READY"})
        with pytest.raises(GenerationVerificationError, match="collision"):
            build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-foreign")
        assert r.hget(gen_meta_key(acc_1, "gen-foreign"), "account_id") == str(other_acc)

        # 5. Concurrent attempts to reserve the exact same gen_id via independent Redis clients
        barrier = threading.Barrier(2)
        results: list[list[str]] = []
        lock_res = threading.Lock()

        def _reserve_worker():
            cli = redis.Redis.from_url(REDIS_URL, decode_responses=True)
            barrier.wait(timeout=5.0)
            res = cli.eval(
                RESERVE_GENERATION_LUA,
                12,
                account_lock_key(acc_1),
                account_ptr_key(acc_1),
                gen_meta_key(acc_1, "gen-race"),
                gen_feat_key(acc_1, "gen-race"),
                gen_pending_key(acc_1, "gen-race"),
                gen_pending_txns_key(acc_1, "gen-race"),
                gen_readers_key(acc_1, "gen-race"),
                *(gen_vel_key(acc_1, "gen-race", w) for w in ("1m", "1h", "24h", "7d", "30d")),
                lease.token,
                str(g1),
                str(acc_1),
                "gen-race",
                "1",
                gen_key_family(acc_1, "gen-race"),
                "0",
                "1", "1", "1", "1", "1",
                b_act.canonical_digest,
            )
            with lock_res:
                results.append(res)

        t1 = threading.Thread(target=_reserve_worker)
        t2 = threading.Thread(target=_reserve_worker)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert sorted(results) == [["err", "GENERATION_ID_COLLISION"], ["ok", "gen-race"]]


def test_publish_self_replacement_rejected_without_partial_mutation(seeded_phase5):
    """Correction C: PUBLISH_GENERATION_LUA rejects expected_prior_gen == new_gen_id
    with INVALID_PRIOR_GEN before any mutation, preserving ptr and metadata.
    """
    engine, r, acc_1 = seeded_phase5
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)

    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-1")
        p1 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")
        assert p1.generation_id == "gen-1"

        b2 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-2")

        # Self-replacement on gen-2 (expected_prior_gen == new_gen_id == "gen-2") rejected before mutation
        with pytest.raises(RedisFenceError) as exc_self:
            publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-2")
        assert exc_self.value.code == "INVALID_PRIOR_GEN"
        assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-1"
        assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "ACTIVE"
        assert r.hget(gen_meta_key(acc_1, "gen-1"), "retired_at") is None
        assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "READY"

        # Normal replacement still succeeds
        p2 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
        assert p2.generation_id == "gen-2"
        assert p2.retired_generation_id == "gen-1"
        assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-2"
        assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "ACTIVE"
        assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "RETIRED"


# ============================================================================
# 5. IMPL-01: Safe Ordering, Lost-Response Idempotency & Reconciliation (FakeRedis + Lua)
# ============================================================================


def _fake_redis_and_lease(acc_id, fencing_gen=1, lock_token="tok-1"):
    import fakeredis
    from types import SimpleNamespace
    from ingestion.redis_generations import gen_feat_key, gen_key_family

    r = fakeredis.FakeRedis(decode_responses=True)
    r.set(account_lock_key(acc_id), lock_token, px=30_000)
    r.hset(account_ptr_key(acc_id), mapping={"fencing_gen": str(fencing_gen), "owner_token": lock_token})
    lease = SimpleNamespace(token=lock_token, assert_held=lambda: None)
    return r, lease


def _seed_ready_gen(r, acc_id, gen_id, *, fencing_gen=1, lock_token="tok-1", ckpt=1, digest=None):
    from ingestion.redis_generations import GenerationBuildResult, gen_feat_key, gen_key_family

    dig = digest or ("a" * 64)
    r.hset(
        gen_meta_key(acc_id, gen_id),
        mapping={
            "account_id": str(acc_id).lower(),
            "generation_id": gen_id,
            "build_status": "READY",
            "source_checkpoint_seq": str(ckpt),
            "source_fencing_gen": str(fencing_gen),
            "owner_token": lock_token,
            "expected_key_family": gen_key_family(acc_id, gen_id),
            "canonical_digest": dig,
        },
    )
    r.hset(
        gen_feat_key(acc_id, gen_id),
        mapping={
            "checkpoint_seq": str(ckpt),
            "committed_ts_us": "100000000",
            "w_count": "1",
            "w_mean_minor": "1000",
            "w_m2_minor": "0",
            "max_amt_minor": "1000",
        },
    )
    return GenerationBuildResult(
        account_id=acc_id,
        generation_id=gen_id,
        source_checkpoint_seq=ckpt,
        source_fencing_gen=fencing_gen,
        canonical_digest=dig,
        expected_pending_count=0,
        expected_zset_counts={"1m": 0, "1h": 0, "24h": 0, "7d": 0, "30d": 0},
        build_status="READY",
    )


def test_impl01_lost_response_idempotency_and_duplicate_retries():
    """IMPL-01: Cold-start, replacement, lost-response retry, and duplicate retries."""
    acc_1 = uuid4()
    r, lease = _fake_redis_and_lease(acc_1, fencing_gen=1, lock_token="tok-1")

    b1 = _seed_ready_gen(r, acc_1, "gen-cs", fencing_gen=1, lock_token="tok-1", ckpt=1)
    p1 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")
    act_ts_1 = r.hget(gen_meta_key(acc_1, "gen-cs"), "activated_at")
    assert p1.generation_id == "gen-cs"

    # Simulated lost response + duplicate retry on cold-start
    p1_retry = publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")
    p1_dup = publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")
    assert p1_retry.generation_id == "gen-cs"
    assert p1_dup.generation_id == "gen-cs"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-cs"
    assert r.hget(gen_meta_key(acc_1, "gen-cs"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-cs"), "activated_at") == act_ts_1

    # Replacement + lost-response retry
    b2 = _seed_ready_gen(r, acc_1, "gen-2", fencing_gen=1, lock_token="tok-1", ckpt=2, digest="b" * 64)
    p2 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-cs")
    ret_ts_1 = r.hget(gen_meta_key(acc_1, "gen-cs"), "retired_at")
    act_ts_2 = r.hget(gen_meta_key(acc_1, "gen-2"), "activated_at")
    assert p2.generation_id == "gen-2"

    p2_retry = publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-cs")
    assert p2_retry.generation_id == "gen-2"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-2"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-cs"), "build_status") == "RETIRED"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "activated_at") == act_ts_2
    assert r.hget(gen_meta_key(acc_1, "gen-cs"), "retired_at") == ret_ts_1


def test_impl01_intermediate_state_reconciliation_and_safe_ordering():
    """IMPL-01: Reconciles new=ACTIVE+ptr='', new=ACTIVE+ptr=old+old=ACTIVE, new=ACTIVE+ptr=new+old=ACTIVE,
    and retry when initial publish did not execute; verifies READ_ACTIVE_FEATURES never sees RETIRED.
    """
    from datetime import datetime, timezone
    from ingestion.redis_reader import read_active_features

    now_utc = datetime(2026, 1, 1, tzinfo=timezone.utc)
    acc_1 = uuid4()
    r, lease = _fake_redis_and_lease(acc_1, fencing_gen=1, lock_token="tok-1")

    # Case A: Cold-start interrupted after new_meta=ACTIVE before ptr swap
    b1 = _seed_ready_gen(r, acc_1, "gen-1", fencing_gen=1, lock_token="tok-1", ckpt=1)
    r.hset(gen_meta_key(acc_1, "gen-1"), "build_status", "ACTIVE")
    p1 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")
    assert p1.generation_id == "gen-1"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-1"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "activated_at") is not None

    # Case B: Replacement interrupted after new_meta=ACTIVE, ptr still gen-1 (gen-1 remains ACTIVE for readers!)
    b2 = _seed_ready_gen(r, acc_1, "gen-2", fencing_gen=1, lock_token="tok-1", ckpt=2, digest="b" * 64)
    r.hset(gen_meta_key(acc_1, "gen-2"), "build_status", "ACTIVE")
    snap_mid = read_active_features(r, acc_1, current_ts=now_utc)
    assert snap_mid.generation_id == "gen-1"
    p2 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert p2.generation_id == "gen-2"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-2"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "RETIRED"

    # Case C: Replacement interrupted after ptr swap to gen-3 while gen-2 remains ACTIVE
    b3 = _seed_ready_gen(r, acc_1, "gen-3", fencing_gen=1, lock_token="tok-1", ckpt=3, digest="c" * 64)
    r.hset(gen_meta_key(acc_1, "gen-3"), "build_status", "ACTIVE")
    r.hset(account_ptr_key(acc_1), "active_gen", "gen-3")
    snap_new = read_active_features(r, acc_1, current_ts=now_utc)
    assert snap_new.generation_id == "gen-3"
    p3 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b3, expected_prior_gen="gen-2")
    assert p3.generation_id == "gen-3"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-3"
    assert r.hget(gen_meta_key(acc_1, "gen-3"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "RETIRED"

    # Case D: Retry after initial attempt did not execute (bad expected_prior_gen)
    b4 = _seed_ready_gen(r, acc_1, "gen-4", fencing_gen=1, lock_token="tok-1", ckpt=4, digest="d" * 64)
    with pytest.raises(RedisFenceError) as exc_bad_prior:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b4, expected_prior_gen="gen-2")
    assert exc_bad_prior.value.code == "PTR_ACTIVE_GEN_MISMATCH"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-3"
    assert r.hget(gen_meta_key(acc_1, "gen-4"), "build_status") == "READY"
    p4 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b4, expected_prior_gen="gen-3")
    assert p4.generation_id == "gen-4"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-4"
    assert r.hget(gen_meta_key(acc_1, "gen-3"), "build_status") == "RETIRED"


def test_impl01_rejects_inconsistent_missing_stale_and_mismatched_states():
    """IMPL-01: Fail closed on READY+ptr==new, missing new_meta, wrong gen_id, stale fence,
    wrong owner_token, and wrong expected_prior_gen without mutating Redis state.
    """
    acc_1 = uuid4()
    r, lease = _fake_redis_and_lease(acc_1, fencing_gen=2, lock_token="tok-2")

    b1 = _seed_ready_gen(r, acc_1, "gen-1", fencing_gen=2, lock_token="tok-2", ckpt=1)
    publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")

    b2 = _seed_ready_gen(r, acc_1, "gen-2", fencing_gen=2, lock_token="tok-2", ckpt=2, digest="b" * 64)

    # 1. READY while ptr already references gen-2 -> INCONSISTENT_PTR_STATE
    r.hset(account_ptr_key(acc_1), "active_gen", "gen-2")
    with pytest.raises(RedisFenceError) as exc_inc:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert exc_inc.value.code == "INCONSISTENT_PTR_STATE"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "READY"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "ACTIVE"
    r.hset(account_ptr_key(acc_1), "active_gen", "gen-1")

    # 2. Wrong generation_id in meta -> GEN_ID_MISMATCH
    r.hset(gen_meta_key(acc_1, "gen-2"), "generation_id", "gen-other")
    with pytest.raises(RedisFenceError) as exc_gid:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert exc_gid.value.code == "GEN_ID_MISMATCH"
    r.hset(gen_meta_key(acc_1, "gen-2"), "generation_id", "gen-2")

    # 3. Stale fencing generation -> STALE_FENCING_GEN
    b_stale = _seed_ready_gen(r, acc_1, "gen-stale", fencing_gen=1, lock_token="tok-2", ckpt=2, digest="e" * 64)
    with pytest.raises(RedisFenceError) as exc_stale:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b_stale, expected_prior_gen="gen-1")
    assert exc_stale.value.code == "STALE_FENCING_GEN"

    # 4. Wrong owner_token in meta -> OWNER_TOKEN_MISMATCH
    r.hset(gen_meta_key(acc_1, "gen-2"), "owner_token", "other-owner")
    with pytest.raises(RedisFenceError) as exc_own:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert exc_own.value.code == "OWNER_TOKEN_MISMATCH"
    r.hset(gen_meta_key(acc_1, "gen-2"), "owner_token", "tok-2")

    # 5. Missing new_meta -> MISSING_NEW_META
    r.delete(gen_meta_key(acc_1, "gen-2"))
    with pytest.raises(RedisFenceError) as exc_miss:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert exc_miss.value.code == "MISSING_NEW_META"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-1"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "ACTIVE"


def test_impl01_old_generation_metadata_identity_and_status_validation():
    """IMPL-01 Part C: Validate old_meta.generation_id == expected_prior_gen and old_meta.build_status == 'ACTIVE'
    in normal replacement, and old_meta identity in pointer-switched reconciliation / lost-response retry.
    """
    acc_1 = uuid4()
    r, lease = _fake_redis_and_lease(acc_1, fencing_gen=1, lock_token="tok-1")

    # Cold-start publish + cold-start retry
    b1 = _seed_ready_gen(r, acc_1, "gen-1", fencing_gen=1, lock_token="tok-1", ckpt=1)
    publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")
    p1_retry = publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")
    assert p1_retry.generation_id == "gen-1"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-1"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "ACTIVE"

    b2 = _seed_ready_gen(r, acc_1, "gen-2", fencing_gen=1, lock_token="tok-1", ckpt=2, digest="b" * 64)

    # 1. Old metadata generation_id mismatch -> OLD_GEN_ID_MISMATCH
    r.hset(gen_meta_key(acc_1, "gen-1"), "generation_id", "wrong-old-gen")
    with pytest.raises(RedisFenceError) as exc_old_gid:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert exc_old_gid.value.code == "OLD_GEN_ID_MISMATCH"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-1"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "READY"

    # 2. Old metadata missing generation_id -> OLD_GEN_ID_MISMATCH
    r.hdel(gen_meta_key(acc_1, "gen-1"), "generation_id")
    with pytest.raises(RedisFenceError) as exc_old_miss_gid:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert exc_old_miss_gid.value.code == "OLD_GEN_ID_MISMATCH"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-1"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "READY"
    r.hset(gen_meta_key(acc_1, "gen-1"), "generation_id", "gen-1")

    # 3. Old metadata READY while ptr references it -> INVALID_OLD_META_STATUS
    r.hset(gen_meta_key(acc_1, "gen-1"), "build_status", "READY")
    with pytest.raises(RedisFenceError) as exc_old_ready:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert exc_old_ready.value.code == "INVALID_OLD_META_STATUS"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-1"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "READY"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "READY"

    # 4. Old metadata BUILDING while ptr references it -> INVALID_OLD_META_STATUS
    r.hset(gen_meta_key(acc_1, "gen-1"), "build_status", "BUILDING")
    with pytest.raises(RedisFenceError) as exc_old_bld:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert exc_old_bld.value.code == "INVALID_OLD_META_STATUS"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-1"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "BUILDING"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "READY"

    # 5. Valid ACTIVE old generation replacement succeeds
    r.hset(gen_meta_key(acc_1, "gen-1"), "build_status", "ACTIVE")
    p2 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert p2.generation_id == "gen-2"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-2"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "RETIRED"

    # 6. Valid RETIRED old generation lost-response retry succeeds
    p2_retry = publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
    assert p2_retry.generation_id == "gen-2"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-2"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "RETIRED"

    # 7. Reconciliation path also rejects old_meta generation_id mismatch, then succeeds when valid
    b3 = _seed_ready_gen(r, acc_1, "gen-3", fencing_gen=1, lock_token="tok-1", ckpt=3, digest="c" * 64)
    r.hset(gen_meta_key(acc_1, "gen-3"), "build_status", "ACTIVE")
    r.hset(account_ptr_key(acc_1), "active_gen", "gen-3")
    r.hset(gen_meta_key(acc_1, "gen-2"), "generation_id", "wrong-gen-2")
    with pytest.raises(RedisFenceError) as exc_rec_gid:
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b3, expected_prior_gen="gen-2")
    assert exc_rec_gid.value.code == "OLD_GEN_ID_MISMATCH"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "ACTIVE"

    r.hset(gen_meta_key(acc_1, "gen-2"), "generation_id", "gen-2")
    p3 = publish_generation(r, account_id=acc_1, lease=lease, build_result=b3, expected_prior_gen="gen-2")
    assert p3.generation_id == "gen-3"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-3"
    assert r.hget(gen_meta_key(acc_1, "gen-3"), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-2"), "build_status") == "RETIRED"
