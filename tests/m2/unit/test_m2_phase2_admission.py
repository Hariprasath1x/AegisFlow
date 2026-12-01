"""Phase 2 tests: Event admission, durable deduplication, gap-free sequencing,
account-level serialization, and immutable single-currency validation (ADR-0006).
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
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from ingestion import config, deps
from ingestion.api import routes
from ingestion.main import app
from ingestion.persistence import (
    CurrencyMismatchError,
    DuplicateExternalRefError,
    DuplicateTransactionConflictError,
    MemoryStore,
    PgStore,
    UnknownEntity,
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
REPO_ROOT = Path(__file__).resolve().parents[3]


def _alembic_cfg() -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", DATABASE_URL)
    return cfg


@pytest.fixture(scope="module")
def pg_phase2_engine():
    try:
        with psycopg.connect(PG_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable ({exc}); skipping Phase 2 tests.")
    command.upgrade(_alembic_cfg(), "m2_0004")
    return create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=12, max_overflow=8)


@pytest.fixture(scope="function")
def seeded_phase2(pg_phase2_engine):
    cust_id = uuid4()
    acc_1 = uuid4()
    acc_2 = uuid4()
    store = PgStore(pg_phase2_engine)

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) "
                "VALUES (%s, %s, 'Phase2 Cust', 'IN');",
                (cust_id, f"CUST-{cust_id.hex[:20]}"),
            )
            for idx, acc in enumerate((acc_1, acc_2), start=1):
                cur.execute(
                    "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                    "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                    (acc, cust_id, f"P2A{idx}-{acc.hex[:20]}"),
                )
            conn.commit()

    yield store, pg_phase2_engine, acc_1, acc_2

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            accts = [acc_1, acc_2]
            cur.execute("DELETE FROM entity_edges WHERE src_id = ANY(%s) OR dst_id = ANY(%s);", ([str(acc_1), str(acc_2)], [str(acc_1), str(acc_2)]))
            cur.execute("DELETE FROM behavioral_projection_ledger WHERE account_id = ANY(%s);", (accts,))
            cur.execute("DELETE FROM behavioral_commit_groups WHERE account_id = ANY(%s);", (accts,))
            cur.execute("DELETE FROM account_behavioral_state WHERE account_id = ANY(%s);", (accts,))
            cur.execute("DELETE FROM transactions WHERE account_id = ANY(%s);", (accts,))
            cur.execute("DELETE FROM accounts WHERE customer_id = %s;", (cust_id,))
            cur.execute("DELETE FROM customers WHERE customer_id = %s;", (cust_id,))
            conn.commit()


def _make_txn(
    account_id: UUID,
    txn_id: UUID | None = None,
    ts: datetime | None = None,
    amount: Decimal = Decimal("123.45"),
    currency: str = "INR",
    channel: str = "card",
    counterparty_id: UUID | None = None,
) -> TransactionIn:
    return TransactionIn(
        id=txn_id or uuid4(),
        ts=ts or datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc),
        account_id=account_id,
        counterparty_id=counterparty_id,
        amount=amount,
        currency=currency,
        channel=channel,
    )


# ============================================================================
# 1. Admission, Currency, Exact-Cent, Invalid Account & Deduplication
# ============================================================================


def test_successful_admission_and_exact_cent_conversion(seeded_phase2):
    store, _, acc_1, _ = seeded_phase2
    t = _make_txn(acc_1, amount=Decimal("123.45"), currency="INR")
    res = store.admit_event(t)

    assert res.inserted is True
    assert res.txn_id == t.id
    assert res.account_id == acc_1
    assert res.admission_seq == 1
    assert res.amount_minor == 12345
    assert res.projection_status == "DEFERRED_ASSIGNMENT"

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT next_admission_seq FROM account_behavioral_state WHERE account_id = %s;", (acc_1,))
            assert cur.fetchone()[0] == 1
            cur.execute(
                "SELECT admission_seq, amount_minor, projection_status FROM behavioral_projection_ledger WHERE txn_id = %s;",
                (t.id,),
            )
            assert cur.fetchone() == (1, 12345, "DEFERRED_ASSIGNMENT")


def test_invalid_account_and_currency_mismatch_fail_closed(seeded_phase2):
    store, _, acc_1, _ = seeded_phase2

    # Unknown account -> UnknownEntity
    with pytest.raises(UnknownEntity):
        store.admit_event(_make_txn(uuid4()))

    # Mismatched currency -> CurrencyMismatchError, no state row or sequence allocated
    with pytest.raises(CurrencyMismatchError):
        store.admit_event(_make_txn(acc_1, currency="USD"))

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT next_admission_seq FROM account_behavioral_state WHERE account_id = %s;", (acc_1,))
            assert cur.fetchone() is None


def test_duplicate_and_restart_durability_do_not_consume_sequence(seeded_phase2):
    store, engine, acc_1, _ = seeded_phase2
    t = _make_txn(acc_1)
    first = store.admit_event(t)
    assert first.inserted is True
    assert first.admission_seq == 1

    # Simulate application restart via fresh PgStore instance
    restarted_store = PgStore(create_engine(DATABASE_URL, pool_pre_ping=True))
    dup = restarted_store.admit_event(t)
    assert dup.inserted is False
    assert dup.admission_seq == 1

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT next_admission_seq FROM account_behavioral_state WHERE account_id = %s;", (acc_1,))
            assert cur.fetchone()[0] == 1


def test_rollback_and_mixed_failures_preserve_gap_free_sequence(seeded_phase2):
    store, _, acc_1, _ = seeded_phase2

    # 1. Success -> seq 1
    assert store.admit_event(_make_txn(acc_1)).admission_seq == 1

    # 2. Failed transaction (invalid transfer counterparty FK 23503) -> rolls back
    bad_transfer = _make_txn(acc_1, channel="transfer", counterparty_id=uuid4())
    with pytest.raises(UnknownEntity):
        store.admit_event(bad_transfer)

    # 3. Failed currency mismatch -> rolls back
    with pytest.raises(CurrencyMismatchError):
        store.admit_event(_make_txn(acc_1, currency="EUR"))

    # 4. Next successes must be 2, 3 (gap-free!)
    assert store.admit_event(_make_txn(acc_1)).admission_seq == 2
    assert store.admit_event(_make_txn(acc_1)).admission_seq == 3

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT admission_seq FROM behavioral_projection_ledger WHERE account_id = %s ORDER BY admission_seq;",
                (acc_1,),
            )
            assert [r[0] for r in cur.fetchall()] == [1, 2, 3]


# ============================================================================
# 2. Genuine Concurrent PostgreSQL Tests
# ============================================================================


def test_concurrent_duplicate_delivery_allocates_one_sequence(seeded_phase2):
    store, _, acc_1, _ = seeded_phase2
    shared_txn = _make_txn(acc_1)
    barrier = threading.Barrier(2)
    results: list[tuple[bool, int | None]] = []
    lock = threading.Lock()

    def worker():
        local_store = PgStore(store.engine)
        barrier.wait()
        res = local_store.admit_event(shared_txn)
        with lock:
            results.append((res.inserted, res.admission_seq))

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert sorted(results) == [(False, 1), (True, 1)]
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT next_admission_seq FROM account_behavioral_state WHERE account_id = %s;", (acc_1,))
            assert cur.fetchone()[0] == 1


def test_concurrent_same_account_admissions_gap_free_and_serialized(seeded_phase2):
    store, _, acc_1, _ = seeded_phase2
    n_workers = 6
    barrier = threading.Barrier(n_workers)
    seqs: list[int] = []
    lock = threading.Lock()
    base_ts = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)

    def worker(idx: int):
        local_store = PgStore(store.engine)
        t = _make_txn(acc_1, ts=base_ts + timedelta(seconds=idx))
        barrier.wait()
        res = local_store.admit_event(t)
        assert res.inserted is True
        with lock:
            seqs.append(res.admission_seq)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=15)

    assert sorted(seqs) == list(range(1, n_workers + 1))


def test_independent_accounts_do_not_block_each_other(seeded_phase2):
    store, _, acc_1, acc_2 = seeded_phase2
    # Seed acc_1 state row
    assert store.admit_event(_make_txn(acc_1)).admission_seq == 1

    # Hold FOR UPDATE on acc_1 in connection 1 while acc_2 admits concurrently
    with psycopg.connect(PG_URL) as conn1:
        with conn1.cursor() as cur1:
            cur1.execute("SELECT account_id FROM account_behavioral_state WHERE account_id = %s FOR UPDATE;", (acc_1,))
            res_acc2 = store.admit_event(_make_txn(acc_2))
            assert res_acc2.inserted is True
            assert res_acc2.admission_seq == 1
            conn1.rollback()


# ============================================================================
# 3. Route-Level Currency 422 & Idempotency Integration
# ============================================================================


def test_route_m3_admission_currency_422_and_dedup(seeded_phase2, monkeypatch):
    store, _, acc_1, _ = seeded_phase2

    class _DummyRedis:
        pass

    monkeypatch.setattr(config, "ENABLE_M3_ADMISSION", True)
    monkeypatch.setattr(deps, "store", lambda: store)
    monkeypatch.setattr(deps, "redis_client", lambda: _DummyRedis())
    monkeypatch.setattr(routes, "account_lock", lambda *a, **kw: _NullCtx())
    monkeypatch.setattr(routes.online_features, "fenced_by", lambda *a, **kw: _NullCtx())
    monkeypatch.setattr(routes.online_features, "update", lambda *a, **kw: {})

    client = TestClient(app)
    headers = {"X-Service-Key": config.SERVICE_KEY}

    # Currency mismatch -> 422
    bad_payload = {
        "id": str(uuid4()),
        "ts": "2026-02-01T10:00:00Z",
        "account_id": str(acc_1),
        "amount": "50.00",
        "currency": "USD",
        "channel": "card",
    }
    resp_bad = client.post("/api/v1/transactions", json=bad_payload, headers=headers)
    assert resp_bad.status_code == 422

    # Valid admission -> 201, duplicate -> 200, conflict -> 409
    txn_id = str(uuid4())
    good_payload = {
        "id": txn_id,
        "ts": "2026-02-01T10:00:00Z",
        "account_id": str(acc_1),
        "amount": "50.00",
        "currency": "INR",
        "channel": "card",
    }
    r1 = client.post("/api/v1/transactions", json=good_payload, headers=headers)
    assert r1.status_code == 201
    r2 = client.post("/api/v1/transactions", json=good_payload, headers=headers)
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is True

    conflict_payload = {**good_payload, "amount": "99.00"}
    r3 = client.post("/api/v1/transactions", json=conflict_payload, headers=headers)
    assert r3.status_code == 409


# ============================================================================
# 4. Duplicate Identity, Legacy, External-Ref & Feature-Flag Regressions
# ============================================================================


def test_cross_account_duplicate_rejected_with_no_disclosure(seeded_phase2, monkeypatch):
    """Submitting an existing txn_id for a different account raises DuplicateTransactionConflictError (409) without leaking."""
    store, _, acc_1, acc_2 = seeded_phase2
    t1 = _make_txn(acc_1, amount=Decimal("75.00"), currency="INR")
    res1 = store.admit_event(t1)
    assert res1.inserted is True
    assert res1.admission_seq == 1

    cross_acct_txn = _make_txn(acc_2, txn_id=t1.id, amount=Decimal("75.00"), currency="INR")
    with pytest.raises(DuplicateTransactionConflictError):
        store.admit_event(cross_acct_txn)

    # acc_2 must have no behavioral state or ledger row
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT next_admission_seq FROM account_behavioral_state WHERE account_id = %s;", (acc_2,))
            assert cur.fetchone() is None
            cur.execute("SELECT COUNT(*) FROM behavioral_projection_ledger WHERE account_id = %s;", (acc_2,))
            assert cur.fetchone()[0] == 0

    # Route also returns 409 (not 422)
    class _DummyRedis:
        pass

    monkeypatch.setattr(config, "ENABLE_M3_ADMISSION", True)
    monkeypatch.setattr(deps, "store", lambda: store)
    monkeypatch.setattr(deps, "redis_client", lambda: _DummyRedis())
    client = TestClient(app)
    resp = client.post(
        "/api/v1/transactions",
        json={
            "id": str(t1.id),
            "ts": t1.ts.isoformat(),
            "account_id": str(acc_2),
            "amount": "75.00",
            "currency": "INR",
            "channel": "card",
        },
        headers={"X-Service-Key": config.SERVICE_KEY},
    )
    assert resp.status_code == 409


def test_material_field_conflict_rejected_directly_by_admit_event(seeded_phase2):
    """Same txn_id with different immutable fields is rejected directly by admit_event without mutating state."""
    store, _, acc_1, _ = seeded_phase2
    t1 = _make_txn(acc_1, amount=Decimal("100.00"), currency="INR", channel="card")
    assert store.admit_event(t1).admission_seq == 1

    # Different amount
    with pytest.raises(DuplicateTransactionConflictError):
        store.admit_event(_make_txn(acc_1, txn_id=t1.id, amount=Decimal("101.00")))

    # Different timestamp
    with pytest.raises(DuplicateTransactionConflictError):
        store.admit_event(_make_txn(acc_1, txn_id=t1.id, ts=t1.ts + timedelta(seconds=5), amount=Decimal("100.00")))

    # Different channel
    with pytest.raises(DuplicateTransactionConflictError):
        store.admit_event(_make_txn(acc_1, txn_id=t1.id, amount=Decimal("100.00"), channel="wallet"))

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT next_admission_seq FROM account_behavioral_state WHERE account_id = %s;", (acc_1,))
            assert cur.fetchone()[0] == 1


def test_legacy_duplicate_without_ledger_row_verified_and_no_fabricated_seq(seeded_phase2):
    """Pre-Phase-1 transaction without ledger row verifies ownership & canonical fields and never fabricates a seq."""
    store, _, acc_1, acc_2 = seeded_phase2
    legacy_txn = _make_txn(acc_1, amount=Decimal("42.50"), currency="INR")
    assert store.store(legacy_txn) is True

    # Identical retry via admit_event -> verified LEGACY duplicate with admission_seq=None
    res = store.admit_event(legacy_txn)
    assert res.inserted is False
    assert res.account_id == acc_1
    assert res.admission_seq is None
    assert res.amount_minor == 4250
    assert res.projection_status == "LEGACY"

    # Cross-account or conflicting retry on legacy txn -> DuplicateTransactionConflictError
    with pytest.raises(DuplicateTransactionConflictError):
        store.admit_event(_make_txn(acc_2, txn_id=legacy_txn.id, amount=Decimal("42.50")))
    with pytest.raises(DuplicateTransactionConflictError):
        store.admit_event(_make_txn(acc_1, txn_id=legacy_txn.id, amount=Decimal("99.99")))

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT next_admission_seq FROM account_behavioral_state WHERE account_id = %s;", (acc_1,))
            assert cur.fetchone()[0] == 0
            cur.execute("SELECT COUNT(*) FROM behavioral_projection_ledger WHERE txn_id = %s;", (legacy_txn.id,))
            assert cur.fetchone()[0] == 0


def test_external_ref_conflict_consumes_no_sequence_or_ledger(seeded_phase2, monkeypatch):
    """DuplicateExternalRefError rolls back transaction and consumes zero admission_seq."""
    store, _, acc_1, _ = seeded_phase2
    t1 = _make_txn(acc_1, amount=Decimal("10.00"))
    assert store.admit_event(t1).admission_seq == 1

    # Force a different txn_id to collide on transactions_external_ref_key
    t2 = _make_txn(acc_1, amount=Decimal("20.00"))
    orig_builder = store._build_insert_stmt_and_params

    def _colliding_builder(txn):
        stmt, params = orig_builder(txn)
        params["external_ref"] = str(t1.id)
        return stmt, params

    monkeypatch.setattr(store, "_build_insert_stmt_and_params", _colliding_builder)
    with pytest.raises(DuplicateExternalRefError):
        store.admit_event(t2)

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT next_admission_seq FROM account_behavioral_state WHERE account_id = %s;", (acc_1,))
            assert cur.fetchone()[0] == 1
            cur.execute("SELECT COUNT(*) FROM behavioral_projection_ledger WHERE txn_id = %s;", (t2.id,))
            assert cur.fetchone()[0] == 0


def test_route_feature_flag_disabled_uses_m2_store_path(seeded_phase2, monkeypatch):
    """When ENABLE_M3_ADMISSION=False, POST /api/v1/transactions uses M2 store() and leaves ledger untouched."""
    store, _, acc_1, _ = seeded_phase2

    class _DummyRedis:
        pass

    monkeypatch.setattr(config, "ENABLE_M3_ADMISSION", False)
    monkeypatch.setattr(deps, "store", lambda: store)
    monkeypatch.setattr(deps, "redis_client", lambda: _DummyRedis())
    monkeypatch.setattr(routes, "account_lock", lambda *a, **kw: _NullCtx())
    monkeypatch.setattr(routes.online_features, "fenced_by", lambda *a, **kw: _NullCtx())
    monkeypatch.setattr(routes.online_features, "update", lambda *a, **kw: {})

    client = TestClient(app)
    txn_id = str(uuid4())
    resp = client.post(
        "/api/v1/transactions",
        json={
            "id": txn_id,
            "ts": "2026-02-01T10:00:00Z",
            "account_id": str(acc_1),
            "amount": "50.00",
            "currency": "INR",
            "channel": "card",
        },
        headers={"X-Service-Key": config.SERVICE_KEY},
    )
    assert resp.status_code == 201

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM behavioral_projection_ledger WHERE txn_id = %s;", (UUID(txn_id),))
            assert cur.fetchone()[0] == 0


def test_memory_store_admit_event_duplicate_identity_parity():
    """MemoryStore.admit_event enforces identical ownership, canonical parity, and legacy duplicate semantics."""
    acc_1, acc_2 = uuid4(), uuid4()
    mem = MemoryStore(known_accounts=[acc_1, acc_2], account_currencies={str(acc_1): "INR", str(acc_2): "INR"})

    t1 = _make_txn(acc_1, amount=Decimal("60.00"), currency="INR")
    r1 = mem.admit_event(t1)
    assert r1.inserted is True and r1.admission_seq == 1

    # Identical retry
    r_dup = mem.admit_event(t1)
    assert r_dup.inserted is False and r_dup.admission_seq == 1 and r_dup.amount_minor == 6000

    # Cross-account conflict
    with pytest.raises(DuplicateTransactionConflictError):
        mem.admit_event(_make_txn(acc_2, txn_id=t1.id, amount=Decimal("60.00"), currency="INR"))

    # Material field conflict
    with pytest.raises(DuplicateTransactionConflictError):
        mem.admit_event(_make_txn(acc_1, txn_id=t1.id, amount=Decimal("61.00"), currency="INR"))

    # Legacy record stored via store() without ledger entry
    t_leg = _make_txn(acc_1, amount=Decimal("15.25"), currency="INR")
    assert mem.store(t_leg) is True
    r_leg = mem.admit_event(t_leg)
    assert r_leg.inserted is False and r_leg.admission_seq is None and r_leg.projection_status == "LEGACY"
    assert r_leg.amount_minor == 1525


class _NullCtx:
    key = "k"
    token = "t"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
