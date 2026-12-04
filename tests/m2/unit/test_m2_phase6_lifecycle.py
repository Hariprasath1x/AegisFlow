"""Phase 6 tests: Reader leases, safe generation cleanup, abandoned generation retirement,
and PG-authoritative recovery against real PostgreSQL and Redis (ADR-0006 Sections 8.4–8.7).
"""

from __future__ import annotations

import os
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
from ingestion.locks import AccountLockLostError
from ingestion.redis_fencing import (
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
    build_and_verify_generation,
    gen_feat_key,
    gen_readers_key,
    gen_vel_key,
    publish_generation,
)
from ingestion.redis_lifecycle import (
    ACQUIRE_READ_GEN_LUA,
    CLEANUP_GRACE_MS,
    RENEW_READ_GEN_LUA,
    ReaderLeaseError,
    ReaderLeaseExpiredError,
    acquire_read_gen,
    cleanup_generation,
    cleanup_lock_key,
    recover_account_generation,
    retire_abandoned_generation,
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
        pytest.skip(f"Redis unavailable ({exc}); skipping Phase 6 tests.")
    return client


@pytest.fixture(scope="module")
def pg_phase6_engine():
    try:
        with psycopg.connect(PG_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable ({exc}); skipping Phase 6 tests.")
    command.upgrade(_alembic_cfg(), "m2_0004")
    return create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=8, max_overflow=4)


@pytest.fixture(scope="function")
def seeded_phase6(pg_phase6_engine, real_redis):
    cust_id = uuid4()
    acc_1 = uuid4()

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) "
                "VALUES (%s, %s, 'Phase6 Cust', 'IN');",
                (cust_id, f"CUST-{cust_id.hex[:20]}"),
            )
            cur.execute(
                "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                (acc_1, cust_id, f"P6A1-{acc_1.hex[:20]}"),
            )
            conn.commit()

    yield pg_phase6_engine, real_redis, acc_1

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
    return datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=sec)


def _txn(acc_1: UUID, sec: int, amount: str = "100.00") -> TransactionIn:
    return TransactionIn(
        id=uuid4(),
        ts=_ts(sec),
        account_id=acc_1,
        amount=Decimal(amount),
        currency="INR",
        channel="card",
    )


def _srv_now_ms(r: Any) -> int:
    sec, usec = r.time()
    return int(sec) * 1000 + int(usec) // 1000


def _publish_initial_gen(engine, r, acc_1: UUID, gen_id: str = "gen-1"):
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)
    g1 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, acc_1, lock_token=lease.token, fencing_gen=g1)
        b1 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id=gen_id)
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b1, expected_prior_gen="")
    return g1, b1


# ============================================================================
# 1. Reader Lease Lifecycle & Racing With Publication
# ============================================================================


def test_reader_lease_acquire_renew_release_and_isolation(seeded_phase6):
    engine, r, acc_1 = seeded_phase6

    # Cannot acquire when no active generation exists
    with pytest.raises(ReaderLeaseError) as exc_no_gen:
        acquire_read_gen(r, acc_1, reader_id="r-missing")
    assert exc_no_gen.value.code == "NO_ACTIVE_GENERATION"

    _publish_initial_gen(engine, r, acc_1, gen_id="gen-1")

    with pytest.raises(ValueError):
        acquire_read_gen(r, acc_1, reader_id="  ")
    with pytest.raises(ValueError):
        acquire_read_gen(r, acc_1, reader_id="r-bad", ttl_ms=0)

    r1 = acquire_read_gen(r, acc_1, reader_id="reader-1", ttl_ms=5_000)
    r2 = acquire_read_gen(r, acc_1, reader_id="reader-2", ttl_ms=5_000)
    assert r1.generation_id == "gen-1"
    assert r.zcard(gen_readers_key(acc_1, "gen-1")) == 2

    r1.assert_valid()
    old_exp = r1.server_expires_at_ms
    new_exp = r1.renew()
    assert new_exp >= old_exp

    # Releasing r1 does not remove r2; second release is idempotent
    assert r1.release() is True
    assert r1.release() is False
    assert r.zscore(gen_readers_key(acc_1, "gen-1"), "reader-1") is None
    assert r.zscore(gen_readers_key(acc_1, "gen-1"), "reader-2") is not None
    assert r2.release() is True


def test_reader_lease_expiration_and_retired_grace_rejection(seeded_phase6):
    engine, r, acc_1 = seeded_phase6
    g1, b1 = _publish_initial_gen(engine, r, acc_1, gen_id="gen-1")

    # 1. Local monotonic deadline expiry taints lease
    r1 = acquire_read_gen(r, acc_1, reader_id="reader-local", ttl_ms=5_000)
    r1.local_deadline_ms = 0
    with pytest.raises(ReaderLeaseExpiredError) as exc_loc:
        r1.assert_valid()
    assert exc_loc.value.code == "LOCAL_DEADLINE_EXPIRED"
    with pytest.raises(ReaderLeaseExpiredError) as exc_taint:
        r1.renew()
    assert exc_taint.value.code == "READER_TAINTED"
    r1.release()

    # 2. Server-side expired score cannot be resurrected by RENEW_READ_GEN_LUA
    r2 = acquire_read_gen(r, acc_1, reader_id="reader-srv-exp", ttl_ms=5_000)
    r.zadd(gen_readers_key(acc_1, "gen-1"), {"reader-srv-exp": _srv_now_ms(r) - 1_000})
    with pytest.raises(ReaderLeaseExpiredError) as exc_srv:
        r2.renew()
    assert exc_srv.value.code == "READER_LEASE_EXPIRED"

    # 3. Retired generation: renewal succeeds within grace, fails once grace expires
    r3 = acquire_read_gen(r, acc_1, reader_id="reader-grace", ttl_ms=5_000)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        b2 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-2")
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")

    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "RETIRED"
    r3.renew()  # within 10s grace

    # Simulate retired_at older than CLEANUP_GRACE_MS (10s)
    r.hset(gen_meta_key(acc_1, "gen-1"), "retired_at", str(_srv_now_ms(r) - CLEANUP_GRACE_MS - 1_000))
    with pytest.raises(ReaderLeaseExpiredError) as exc_grace:
        r3.renew()
    assert exc_grace.value.code == "GENERATION_RETIRED_GRACE_EXPIRED"


def test_reader_acquisition_racing_with_publication(seeded_phase6, monkeypatch):
    """ADR-0006 Scenario 25: ACQUIRE_READ_GEN sees RETRY_PTR_CHANGED if ptr swaps mid-acquire
    and retries to pin gen-2, never pinning RETIRED gen-1.
    """
    engine, r, acc_1 = seeded_phase6
    g1, _b1 = _publish_initial_gen(engine, r, acc_1, gen_id="gen-1")

    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        b2 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-2")

        orig_eval = r.eval
        swapped = False

        def _swap_before_first_acquire(script, numkeys, *keys_and_args):
            nonlocal swapped
            if script == ACQUIRE_READ_GEN_LUA and not swapped:
                swapped = True
                publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")
            return orig_eval(script, numkeys, *keys_and_args)

        monkeypatch.setattr(r, "eval", _swap_before_first_acquire)
        r_lease = acquire_read_gen(r, acc_1, reader_id="reader-race")

    assert swapped is True
    assert r_lease.generation_id == "gen-2"
    assert r.zcard(gen_readers_key(acc_1, "gen-1")) == 0
    assert r.zscore(gen_readers_key(acc_1, "gen-2"), "reader-race") is not None


# ============================================================================
# 2. Safe Generation Cleanup & Concurrency
# ============================================================================


def test_cleanup_generation_eligibility_and_protection(seeded_phase6):
    engine, r, acc_1 = seeded_phase6
    g1, _b1 = _publish_initial_gen(engine, r, acc_1, gen_id="gen-1")

    # Seed a seen:<txn_id> key to confirm cleanup never touches account-owned keys
    seen_k = seen_txn_key(acc_1, uuid4())
    r.set(seen_k, "1", ex=3600)

    # 1. Active generation cannot be cleaned up
    with pytest.raises(RedisFenceError) as exc_act:
        cleanup_generation(r, acc_1, "gen-1", grace_ms=0)
    assert exc_act.value.code == "CANNOT_CLEANUP_ACTIVE_GEN"

    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        b2 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-2")
        # 2. Non-retired READY generation cannot be cleaned up
        with pytest.raises(RedisFenceError) as exc_rdy:
            cleanup_generation(r, acc_1, "gen-2", grace_ms=0)
        assert exc_rdy.value.code == "GENERATION_NOT_RETIRED"

        # Pin reader on gen-1 before retiring it
        r_live = acquire_read_gen(r, acc_1, reader_id="r-live", ttl_ms=5_000)
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")

    # 3. Retired gen-1 cannot be cleaned up before 10s grace elapses
    with pytest.raises(RedisFenceError) as exc_grace:
        cleanup_generation(r, acc_1, "gen-1", grace_ms=CLEANUP_GRACE_MS)
    assert exc_grace.value.code == "GRACE_PERIOD_NOT_ELAPSED"

    # Advance retired_at past 10s grace
    r.hset(gen_meta_key(acc_1, "gen-1"), "retired_at", str(_srv_now_ms(r) - CLEANUP_GRACE_MS - 1_000))

    # 4. Retired gen-1 with valid live reader cannot be cleaned up
    with pytest.raises(RedisFenceError) as exc_readers:
        cleanup_generation(r, acc_1, "gen-1", grace_ms=CLEANUP_GRACE_MS)
    assert exc_readers.value.code == "READERS_STILL_ACTIVE"
    assert r.exists(gen_meta_key(acc_1, "gen-1")) == 1
    assert r.exists(gen_feat_key(acc_1, "gen-1")) == 1

    # 5. Malformed readers:<g> key type fails closed
    r.delete(gen_readers_key(acc_1, "gen-1"))
    r.sadd(gen_readers_key(acc_1, "gen-1"), "corrupt")
    with pytest.raises(RedisFenceError) as exc_type:
        cleanup_generation(r, acc_1, "gen-1", grace_ms=CLEANUP_GRACE_MS)
    assert exc_type.value.code == "INVALID_READERS_KEY"
    assert r.exists(gen_meta_key(acc_1, "gen-1")) == 1

    # 6. Expired reader is pruned and all gen-1 keys + cleanup_lock are deleted; ptr/seen untouched
    r.delete(gen_readers_key(acc_1, "gen-1"))
    r.zadd(gen_readers_key(acc_1, "gen-1"), {"r-expired": _srv_now_ms(r) - 1_000})
    cln_res = cleanup_generation(r, acc_1, "gen-1", grace_ms=CLEANUP_GRACE_MS)
    assert cln_res.deleted_keys_count >= 5  # cleanup_lock + meta + readers + feat + vel:*
    assert r.exists(gen_meta_key(acc_1, "gen-1")) == 0
    assert r.exists(gen_feat_key(acc_1, "gen-1")) == 0
    assert r.exists(gen_readers_key(acc_1, "gen-1")) == 0
    assert r.exists(cleanup_lock_key(acc_1, "gen-1")) == 0
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-2"
    assert r.exists(seen_k) == 1
    assert r_live._released is False


def test_cleanup_concurrency_and_serialization_with_reader_renewal(seeded_phase6):
    engine, r, acc_1 = seeded_phase6
    g1, _b1 = _publish_initial_gen(engine, r, acc_1, gen_id="gen-1")
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease:
        b2 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease, fencing_gen=g1, gen_id="gen-2")
        publish_generation(r, account_id=acc_1, lease=lease, build_result=b2, expected_prior_gen="gen-1")

    r.hset(gen_meta_key(acc_1, "gen-1"), "retired_at", str(_srv_now_ms(r) - CLEANUP_GRACE_MS - 1_000))

    barrier = threading.Barrier(2)
    outcomes: list[str] = []
    lock_out = threading.Lock()

    def _cleanup_worker():
        cli = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        barrier.wait(timeout=5.0)
        try:
            res = cleanup_generation(cli, acc_1, "gen-1", grace_ms=CLEANUP_GRACE_MS)
            msg = f"ok:{res.deleted_keys_count}"
        except RedisFenceError as exc:
            msg = f"err:{exc.code}"
        with lock_out:
            outcomes.append(msg)

    t1 = threading.Thread(target=_cleanup_worker)
    t2 = threading.Thread(target=_cleanup_worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    ok_outcomes = [o for o in outcomes if o.startswith("ok:")]
    err_outcomes = [o for o in outcomes if o.startswith("err:")]
    assert len(ok_outcomes) == 1
    assert len(err_outcomes) == 1
    assert err_outcomes[0] in {"err:CLEANUP_LOCK_CONTENDED", "err:MISSING_OR_INVALID_META"}
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-2"


# ============================================================================
# 3. Abandoned Generations & PG-Authoritative Recovery
# ============================================================================


def test_abandoned_generations_and_pg_authoritative_recovery(seeded_phase6):
    engine, r, acc_1 = seeded_phase6
    g1, _b1 = _publish_initial_gen(engine, r, acc_1, gen_id="gen-1")

    # Simulate abandoned ALLOCATED and BUILDING generations left by crashed W1 (G1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease1:
        r.hset(
            gen_meta_key(acc_1, "gen-ab-alloc"),
            mapping={
                "account_id": str(acc_1),
                "generation_id": "gen-ab-alloc",
                "build_status": "ALLOCATED",
                "source_fencing_gen": str(g1),
                "owner_token": lease1.token,
            },
        )
        r.hset(
            gen_meta_key(acc_1, "gen-ab-build"),
            mapping={
                "account_id": str(acc_1),
                "generation_id": "gen-ab-build",
                "build_status": "BUILDING",
                "source_fencing_gen": str(g1),
                "owner_token": lease1.token,
            },
        )
        # Current owner cannot falsely retire its own live build
        with pytest.raises(RedisFenceError) as exc_own:
            retire_abandoned_generation(
                r, account_id=acc_1, lease=lease1, fencing_gen=g1, gen_id="gen-ab-build"
            )
        assert exc_own.value.code == "GENERATION_OWNED_BY_CURRENT_WORKER"

        # Cleanup cannot delete non-retired BUILDING generation
        with pytest.raises(RedisFenceError) as exc_not_ret:
            cleanup_generation(r, acc_1, "gen-ab-build", grace_ms=0)
        assert exc_not_ret.value.code == "GENERATION_NOT_RETIRED"

    # Recovery worker allocates G2 > G1, retires abandoned gens, and rebuilds from PG
    rec1 = recover_account_generation(
        engine, r, acc_1, abandoned_gen_ids=("gen-ab-alloc", "gen-ab-build")
    )
    assert rec1.fencing_gen > g1
    assert rec1.retired_prior_gen == "gen-1"
    assert rec1.retired_abandoned_gens == ("gen-ab-alloc", "gen-ab-build")
    assert rec1.checkpoint_seq == 1
    assert r.hget(account_ptr_key(acc_1), "active_gen") == rec1.generation_id
    assert r.hget(gen_meta_key(acc_1, rec1.generation_id), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, "gen-ab-alloc"), "build_status") == "RETIRED"
    assert r.hget(gen_meta_key(acc_1, "gen-ab-build"), "build_status") == "RETIRED"
    assert r.hget(gen_meta_key(acc_1, "gen-1"), "build_status") == "RETIRED"

    # Stale W1 (lease1) cannot publish after recovery
    with pytest.raises(AccountLockLostError):
        publish_generation(r, account_id=acc_1, lease=lease1, build_result=_b1, expected_prior_gen="")

    # Dangling ptr.active_gen (evicted meta) is healed cleanly by recovery
    r.delete(gen_meta_key(acc_1, rec1.generation_id))
    rec2 = recover_account_generation(engine, r, acc_1)
    assert rec2.fencing_gen > rec1.fencing_gen
    assert rec2.retired_prior_gen is None
    assert rec2.checkpoint_seq == 1
    assert r.hget(account_ptr_key(acc_1), "active_gen") == rec2.generation_id
    assert r.hget(gen_meta_key(acc_1, rec2.generation_id), "build_status") == "ACTIVE"

    # Repeated recovery is idempotent (does not re-apply COMMITTED groups or regress checkpoint)
    rec3 = recover_account_generation(engine, r, acc_1)
    assert rec3.fencing_gen > rec2.fencing_gen
    assert rec3.retired_prior_gen == rec2.generation_id
    assert rec3.checkpoint_seq == 1
    assert r.hget(account_ptr_key(acc_1), "active_gen") == rec3.generation_id
    assert r.hget(gen_feat_key(acc_1, rec3.generation_id), "w_count") == "1"


def test_concurrent_recovery_workers_serialize_and_preserve_consistency(seeded_phase6):
    engine, r, acc_1 = seeded_phase6
    _publish_initial_gen(engine, r, acc_1, gen_id="gen-1")

    barrier = threading.Barrier(2)
    results: list[tuple[int, str]] = []
    errors: list[BaseException] = []
    lock_r = threading.Lock()

    def _rec_worker():
        cli = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        barrier.wait(timeout=5.0)
        try:
            res = recover_account_generation(engine, cli, acc_1)
            with lock_r:
                results.append((res.fencing_gen, res.generation_id))
        except BaseException as exc:
            with lock_r:
                errors.append(exc)

    t1 = threading.Thread(target=_rec_worker)
    t2 = threading.Thread(target=_rec_worker)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert not errors
    assert len(results) == 2
    results.sort(key=lambda x: x[0])
    assert results[0][0] < results[1][0]
    assert r.hget(account_ptr_key(acc_1), "active_gen") == results[1][1]
    assert r.hget(gen_meta_key(acc_1, results[1][1]), "build_status") == "ACTIVE"
    assert r.hget(gen_meta_key(acc_1, results[0][1]), "build_status") == "RETIRED"


def test_phase6_cluster_hash_slot_compatibility():
    acc_1 = UUID("22222222-2222-2222-2222-222222222222")
    gid = "g-slot"
    keys = [
        account_lock_key(acc_1),
        account_ptr_key(acc_1),
        cleanup_lock_key(acc_1, gid),
        gen_meta_key(acc_1, gid),
        gen_readers_key(acc_1, gid),
        gen_feat_key(acc_1, gid),
        gen_pending_key(acc_1, gid),
        gen_pending_txns_key(acc_1, gid),
        *(gen_vel_key(acc_1, gid, w) for w in ("1m", "1h", "24h", "7d", "30d")),
    ]
    assert len({redis_hash_slot(k) for k in keys}) == 1


def test_impl01_retire_abandoned_active_unreferenced_gen_and_cleanup_safety():
    """IMPL-01: A stale-fence unreferenced ACTIVE generation (from an interrupted publish
    before ptr swap) can be safely retired by a higher-fence worker when zero readers exist,
    while ptr.active_gen and active-reader generations remain protected.
    """
    import fakeredis
    from types import SimpleNamespace
    from ingestion.redis_generations import GenerationBuildResult, gen_key_family

    acc_1 = uuid4()
    r = fakeredis.FakeRedis(decode_responses=True)

    # Worker 1 (fencing_gen=1) publishes gen-live, then leaves gen-abandoned marked ACTIVE (pre-ptr-swap)
    r.set(account_lock_key(acc_1), "tok-1", px=30_000)
    r.hset(account_ptr_key(acc_1), mapping={"fencing_gen": "1", "owner_token": "tok-1"})
    lease1 = SimpleNamespace(token="tok-1", assert_held=lambda: None)

    for gid, ckpt in (("gen-live", 1), ("gen-abandoned", 2)):
        r.hset(
            gen_meta_key(acc_1, gid),
            mapping={
                "account_id": str(acc_1).lower(),
                "generation_id": gid,
                "build_status": "READY",
                "source_checkpoint_seq": str(ckpt),
                "source_fencing_gen": "1",
                "owner_token": "tok-1",
                "expected_key_family": gen_key_family(acc_1, gid),
                "canonical_digest": "a" * 64,
            },
        )
    b_live = GenerationBuildResult(
        account_id=acc_1,
        generation_id="gen-live",
        source_checkpoint_seq=1,
        source_fencing_gen=1,
        canonical_digest="a" * 64,
        expected_pending_count=0,
        expected_zset_counts={"1m": 0, "1h": 0, "24h": 0, "7d": 0, "30d": 0},
        build_status="READY",
    )
    publish_generation(r, account_id=acc_1, lease=lease1, build_result=b_live, expected_prior_gen="")
    r.hset(gen_meta_key(acc_1, "gen-abandoned"), "build_status", "ACTIVE")

    # Worker 2 takes over with higher fence g2=2 > g1=1
    r.set(account_lock_key(acc_1), "tok-2", px=30_000)
    r.hset(account_ptr_key(acc_1), mapping={"fencing_gen": "2", "owner_token": "tok-2", "active_gen": "gen-live"})
    lease2 = SimpleNamespace(token="tok-2", assert_held=lambda: None)

    # ptr.active_gen (gen-live) cannot be retired
    with pytest.raises(RedisFenceError) as exc_live:
        retire_abandoned_generation(r, account_id=acc_1, lease=lease2, fencing_gen=2, gen_id="gen-live")
    assert exc_live.value.code == "CANNOT_RETIRE_ACTIVE_GEN"

    # If a reader pin exists on gen-abandoned, retiring it is blocked
    r.zadd(gen_readers_key(acc_1, "gen-abandoned"), {"r-stale": 9_999_999_999_999})
    with pytest.raises(RedisFenceError) as exc_rdr:
        retire_abandoned_generation(r, account_id=acc_1, lease=lease2, fencing_gen=2, gen_id="gen-abandoned")
    assert exc_rdr.value.code == "READERS_STILL_ACTIVE"
    r.delete(gen_readers_key(acc_1, "gen-abandoned"))

    # With zero readers and stale fence 1 < 2, gen-abandoned is safely retired and cleaned up
    res = retire_abandoned_generation(r, account_id=acc_1, lease=lease2, fencing_gen=2, gen_id="gen-abandoned")
    assert res == "RETIRED"
    assert r.hget(gen_meta_key(acc_1, "gen-abandoned"), "build_status") == "RETIRED"
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-live"

    clean_res = cleanup_generation(r, account_id=acc_1, gen_id="gen-abandoned", grace_ms=0)
    assert clean_res.deleted_keys_count >= 2
    assert r.exists(gen_meta_key(acc_1, "gen-abandoned")) == 0
    assert r.hget(account_ptr_key(acc_1), "active_gen") == "gen-live"
