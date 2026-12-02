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

        # Non-empty readers:<g> fails verification & marks gen-bad RETIRED; active_gen stays gen-ok
        r.zadd(gen_readers_key(acc_1, "gen-bad"), {"reader-1": 9_999_999_999_000})
        with pytest.raises(GenerationVerificationError, match="readers"):
            build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-bad")
        assert r.hget(gen_meta_key(acc_1, "gen-bad"), "build_status") == "RETIRED"
        assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-ok"

        # Tamper feat before READY -> fails digest, marks gen-tamper RETIRED
        orig_verify = __import__("ingestion.redis_generations", fromlist=["_verify_materialized_generation_in_redis"])._verify_materialized_generation_in_redis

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
