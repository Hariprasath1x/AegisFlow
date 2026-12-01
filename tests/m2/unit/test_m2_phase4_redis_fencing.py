"""Phase 4 tests: Real-Redis fencing, Cluster hash-slot placement, validate-before-mutate Lua,
STAGE_PENDING projection, PG/Redis failure boundaries, and reconciliation (ADR-0006).
"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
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
from ingestion.commit_groups import admit_with_group_lifecycle
from ingestion.locks import AccountLockLostError, AccountLockTimeout
from ingestion.redis_fencing import (
    RedisFenceError,
    SEEN_TXN_TTL_S,
    account_lock_key,
    account_ptr_key,
    allocate_fencing_generation,
    fenced_account_lock,
    gen_meta_key,
    gen_pending_key,
    gen_pending_txns_key,
    install_fence,
    reconcile_pending_projections,
    redis_hash_slot,
    seen_txn_key,
    stage_pending_to_redis,
    stage_pending_with_advisory_ack,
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
        pytest.skip(f"Redis unavailable ({exc}); skipping Phase 4 tests.")
    return client


@pytest.fixture(scope="module")
def pg_phase4_engine():
    try:
        with psycopg.connect(PG_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable ({exc}); skipping Phase 4 tests.")
    command.upgrade(_alembic_cfg(), "m2_0004")
    return create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=8, max_overflow=4)


@pytest.fixture(scope="function")
def seeded_phase4(pg_phase4_engine, real_redis):
    cust_id = uuid4()
    acc_1 = uuid4()
    gen_id = f"gen-{uuid4().hex[:8]}"
    created_redis_keys: list[str] = []

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) "
                "VALUES (%s, %s, 'Phase4 Cust', 'IN');",
                (cust_id, f"CUST-{cust_id.hex[:20]}"),
            )
            cur.execute(
                "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                (acc_1, cust_id, f"P4A1-{acc_1.hex[:20]}"),
            )
            conn.commit()

    yield pg_phase4_engine, real_redis, acc_1, gen_id, created_redis_keys

    # Cleanup Redis keys for this account
    pattern = f"af:{{acct:{str(acc_1).lower()}}}:*"
    keys = list(real_redis.scan_iter(match=pattern)) + created_redis_keys
    if keys:
        real_redis.delete(*set(keys))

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


def _activate_gen(r: redis.Redis, account_id: UUID, gen_id: str) -> None:
    r.hset(account_ptr_key(account_id), mapping={"active_gen": gen_id})
    r.hset(gen_meta_key(account_id, gen_id), mapping={"build_status": "ACTIVE", "generation_id": gen_id})


# ============================================================================
# 1. Hash-Slot Compatibility & Lock Lifecycle
# ============================================================================


def test_cluster_hash_slot_uniformity_for_account_keys():
    acc_1 = uuid4()
    txn_1 = uuid4()
    gen_id = "g1"
    keys = [
        account_lock_key(acc_1),
        account_ptr_key(acc_1),
        seen_txn_key(acc_1, txn_1),
        gen_meta_key(acc_1, gen_id),
        gen_pending_key(acc_1, gen_id),
        gen_pending_txns_key(acc_1, gen_id),
    ]
    slots = {redis_hash_slot(k) for k in keys}
    assert len(slots) == 1


def test_concurrent_lock_acquisition_and_timeout(real_redis):
    acc_1 = uuid4()
    entered = threading.Event()
    release = threading.Event()
    outcomes: list[str] = []

    def holder():
        with fenced_account_lock(real_redis, acc_1, ttl_ms=2_000, auto_renew=False):
            entered.set()
            release.wait(timeout=2.0)
            outcomes.append("holder_done")

    t = threading.Thread(target=holder)
    t.start()
    assert entered.wait(timeout=2.0)

    with pytest.raises(AccountLockTimeout):
        with fenced_account_lock(real_redis, acc_1, ttl_ms=1_000, wait_timeout_s=0.1, auto_renew=False):
            pass

    release.set()
    t.join(timeout=2.0)
    assert outcomes == ["holder_done"]
    assert real_redis.get(account_lock_key(acc_1)) is None


def test_lease_renewal_loss_abort_and_compare_and_delete(real_redis):
    acc_1 = uuid4()
    lost_event = threading.Event()

    with fenced_account_lock(
        real_redis,
        acc_1,
        ttl_ms=300,
        auto_renew=True,
        renew_interval_s=0.08,
        on_lease_lost=lost_event.set,
    ) as lease:
        # Let renewal keep lease alive past initial 300ms TTL
        time.sleep(0.45)
        lease.assert_held()

        # Simulate another worker stealing/replacing the lock after expiry/eviction
        real_redis.set(account_lock_key(acc_1), "other-owner-token", px=5_000)
        assert lost_event.wait(timeout=1.0)
        with pytest.raises(AccountLockLostError):
            lease.assert_held()

    # Exiting context must NOT delete the other owner's lock
    assert real_redis.get(account_lock_key(acc_1)) == "other-owner-token"
    real_redis.delete(account_lock_key(acc_1))


# ============================================================================
# 2. Fencing Generation, Lua Validation-Before-Mutation & STAGE_PENDING
# ============================================================================


def test_fencing_generation_and_stale_worker_rejection(seeded_phase4):
    engine, r, acc_1, gen_id, _ = seeded_phase4

    g1 = allocate_fencing_generation(engine, acc_1)
    g2 = allocate_fencing_generation(engine, acc_1)
    assert g2 == g1 + 1

    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        assert install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g2) == g2
        # Stale fencing_gen <= g2 rejected
        with pytest.raises(RedisFenceError) as exc_info:
            install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        assert exc_info.value.code == "STALE_FENCING_GEN"

        # Stale lock token rejected
        with pytest.raises(RedisFenceError) as exc_lock:
            install_fence(r, acc_1, lock_token="wrong-token", fencing_gen=g2 + 1)
        assert exc_lock.value.code == "LOCK_LOST"


def test_stage_pending_lua_validates_before_mutation_and_deduplicates(seeded_phase4):
    engine, r, acc_1, gen_id, _ = seeded_phase4
    g1 = allocate_fencing_generation(engine, acc_1)
    txn_1 = uuid4()

    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        _activate_gen(r, acc_1, gen_id)

        # Wrong key type on pending_key -> rejected before any mutation to pending_txns or seen
        r.rpush(gen_pending_key(acc_1, gen_id), "corrupt")
        with pytest.raises(RedisFenceError) as exc_type:
            stage_pending_to_redis(
                r,
                account_id=acc_1,
                lock_token=lease.token,
                fencing_gen=g1,
                gen_id=gen_id,
                txn_id=txn_1,
                occurred_at_us=1_700_000_000_000_000,
                admission_seq=1,
                amount_minor=10000,
            )
        assert exc_type.value.code == "INVALID_PENDING_TYPE"
        assert r.exists(gen_pending_txns_key(acc_1, gen_id)) == 0
        assert r.exists(seen_txn_key(acc_1, txn_1)) == 0
        r.delete(gen_pending_key(acc_1, gen_id))

        # Valid stage -> 'ok', 8d TTL on seen key
        st1 = stage_pending_to_redis(
            r,
            account_id=acc_1,
            lock_token=lease.token,
            fencing_gen=g1,
            gen_id=gen_id,
            txn_id=txn_1,
            occurred_at_us=1_700_000_000_000_000,
            admission_seq=1,
            amount_minor=10000,
        )
        assert st1 == "ok"
        assert r.sismember(gen_pending_txns_key(acc_1, gen_id), str(txn_1).lower()) == 1
        ttl = r.ttl(seen_txn_key(acc_1, txn_1))
        assert SEEN_TXN_TTL_S - 60 <= ttl <= SEEN_TXN_TTL_S

        # Repeated stage -> 'dup'
        st2 = stage_pending_to_redis(
            r,
            account_id=acc_1,
            lock_token=lease.token,
            fencing_gen=g1,
            gen_id=gen_id,
            txn_id=txn_1,
            occurred_at_us=1_700_000_000_000_000,
            admission_seq=1,
            amount_minor=10000,
        )
        assert st2 == "dup"
        assert r.scard(gen_pending_txns_key(acc_1, gen_id)) == 1


# ============================================================================
# 3. PG/Redis Failure Boundary & Reconciliation
# ============================================================================


def test_pg_redis_failure_boundary_and_reconciliation(seeded_phase4):
    engine, r, acc_1, gen_id, _ = seeded_phase4
    t1 = TransactionIn(
        id=uuid4(),
        ts=datetime(2026, 4, 1, 10, 0, tzinfo=timezone.utc),
        account_id=acc_1,
        amount=Decimal("88.50"),
        currency="INR",
        channel="card",
    )
    adm = admit_with_group_lifecycle(engine, t1)
    assert adm.projection_status == "PENDING_PROJECTION"

    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        _activate_gen(r, acc_1, gen_id)

        # Simulate advisory PG ack failure after Redis staging succeeded
        def _failing_ack(*args, **kwargs):
            raise RuntimeError("Simulated PG ack drop")

        with pytest.raises(RuntimeError, match="Simulated PG ack drop"):
            stage_pending_with_advisory_ack(
                engine,
                r,
                account_id=acc_1,
                lease=lease,
                fencing_gen=g1,
                gen_id=gen_id,
                txn_id=t1.id,
                occurred_at_us=int(t1.ts.timestamp() * 1_000_000),
                admission_seq=adm.admission_seq,
                amount_minor=adm.amount_minor,
                ack_fn=_failing_ack,
            )

        # Reconcile recovers PG PENDING_PROJECTION -> STAGED_PENDING cleanly
        rec1 = reconcile_pending_projections(
            engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id=gen_id
        )
        assert len(rec1) == 1
        assert rec1[0].status == "duplicate"
        assert rec1[0].advisory_ack_updated == 1

        # Simulate Redis eviction of pending structures after PG STAGED_PENDING
        r.delete(
            gen_pending_key(acc_1, gen_id),
            gen_pending_txns_key(acc_1, gen_id),
            seen_txn_key(acc_1, t1.id),
        )
        rec2 = reconcile_pending_projections(
            engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id=gen_id
        )
        assert len(rec2) == 1
        assert rec2[0].status == "staged"
        assert r.sismember(gen_pending_txns_key(acc_1, gen_id), str(t1.id).lower()) == 1
