"""Tests for m2_0004 durable behavioral state, commit groups, projection ledger, and concurrency invariants (ADR-0006)."""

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

from ingestion import config


DATABASE_URL = os.getenv("DATABASE_URL", config.DATABASE_URL)
if ":5433/" in DATABASE_URL:
    # Default local PG instance runs on 5432 when docker-compose 5433 is not active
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


def _ensure_pg_at_m2_0004() -> None:
    try:
        with psycopg.connect(PG_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable ({exc}); skipping m2_0004 tests.")
    command.upgrade(_alembic_cfg(), "m2_0004")


@pytest.fixture(scope="module")
def pg_m2_0004():
    _ensure_pg_at_m2_0004()
    return PG_URL


@pytest.fixture(scope="function")
def seeded_accounts(pg_m2_0004):
    cust_id = uuid4()
    acc_1 = uuid4()
    acc_2 = uuid4()
    txn_ids: list[UUID] = []

    with psycopg.connect(pg_m2_0004) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) "
                "VALUES (%s, %s, 'Test Cust', 'IN');",
                (cust_id, f"CUST-{cust_id.hex[:20]}"),
            )
            for idx, acc in enumerate((acc_1, acc_2), start=1):
                cur.execute(
                    "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                    "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                    (acc, cust_id, f"ACC{idx}-{acc.hex[:20]}"),
                )
            conn.commit()

    yield pg_m2_0004, acc_1, acc_2, txn_ids

    with psycopg.connect(pg_m2_0004) as conn:
        with conn.cursor() as cur:
            # Remove test ledger/group/state rows cleanly in dependency order
            cur.execute("DELETE FROM behavioral_projection_ledger WHERE account_id = ANY(%s);", ([acc_1, acc_2],))
            cur.execute("DELETE FROM behavioral_commit_groups WHERE account_id = ANY(%s);", ([acc_1, acc_2],))
            cur.execute("DELETE FROM account_behavioral_state WHERE account_id = ANY(%s);", ([acc_1, acc_2],))
            if txn_ids:
                cur.execute("DELETE FROM transactions WHERE txn_id = ANY(%s);", (txn_ids,))
            cur.execute("DELETE FROM accounts WHERE customer_id = %s;", (cust_id,))
            cur.execute("DELETE FROM customers WHERE customer_id = %s;", (cust_id,))
            conn.commit()


def _insert_txn(cur, account_id: UUID, occurred_at: datetime, amount: Decimal = Decimal("100.00")) -> UUID:
    txn_id = uuid4()
    cur.execute(
        """
        INSERT INTO transactions (
            txn_id, external_ref, account_id, channel, direction, amount, currency, occurred_at
        ) VALUES (%s, %s, %s, 'card', 'debit', %s, 'INR', %s);
        """,
        (txn_id, f"EXT-{txn_id.hex[:20]}", account_id, amount, occurred_at),
    )
    return txn_id


# ============================================================================
# 1. Upgrade / Downgrade / Re-upgrade & Schema Metadata
# ============================================================================


def test_migration_downgrade_and_reupgrade(pg_m2_0004):
    """Verify m2_0004 -> m2_0003 downgrade and m2_0003 -> m2_0004 re-upgrade."""
    cfg = _alembic_cfg()
    command.downgrade(cfg, "m2_0003")

    with psycopg.connect(pg_m2_0004) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name IN (
                      'account_behavioral_state',
                      'behavioral_commit_groups',
                      'behavioral_projection_ledger'
                  );
                """
            )
            assert cur.fetchall() == []

    command.upgrade(cfg, "m2_0004")

    with psycopg.connect(pg_m2_0004) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name IN (
                      'account_behavioral_state',
                      'behavioral_commit_groups',
                      'behavioral_projection_ledger'
                  )
                ORDER BY table_name;
                """
            )
            assert [r[0] for r in cur.fetchall()] == [
                "account_behavioral_state",
                "behavioral_commit_groups",
                "behavioral_projection_ledger",
            ]


def test_tables_columns_defaults_nullability_and_indexes(pg_m2_0004):
    """Verify exact column types, defaults, nullability, and partial indexes."""
    with psycopg.connect(pg_m2_0004) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name, column_name, data_type, is_nullable, column_default
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name IN (
                      'account_behavioral_state',
                      'behavioral_commit_groups',
                      'behavioral_projection_ledger'
                  );
                """
            )
            cols = {(t, c): (dt, nul, dflt) for t, c, dt, nul, dflt in cur.fetchall()}

            assert cols[("account_behavioral_state", "account_id")][:2] == ("uuid", "NO")
            assert cols[("account_behavioral_state", "fencing_generation")][:2] == ("bigint", "NO")
            assert cols[("account_behavioral_state", "next_admission_seq")][:2] == ("bigint", "NO")
            assert cols[("account_behavioral_state", "committed_ts")][:2] == ("timestamp with time zone", "YES")
            assert cols[("account_behavioral_state", "w_mean_minor")][:2] == ("double precision", "NO")
            assert cols[("account_behavioral_state", "w_m2_minor")][:2] == ("double precision", "NO")

            assert cols[("behavioral_commit_groups", "group_id")][:2] == ("uuid", "NO")
            assert cols[("behavioral_commit_groups", "expected_member_count")][:2] == ("integer", "YES")
            assert cols[("behavioral_commit_groups", "group_status")][:2] == ("character varying", "NO")

            assert cols[("behavioral_projection_ledger", "txn_id")][:2] == ("uuid", "NO")
            assert cols[("behavioral_projection_ledger", "projection_status")][:2] == ("character varying", "NO")
            assert "DEFERRED_ASSIGNMENT" in (cols[("behavioral_projection_ledger", "projection_status")][2] or "")

            cur.execute(
                """
                SELECT indexname FROM pg_indexes
                WHERE schemaname = 'public'
                  AND indexname IN (
                      'uq_bcg_one_open_per_acct',
                      'uq_bcg_one_sealing_per_acct',
                      'idx_bpl_acct_deferred',
                      'idx_bpl_group_id'
                  )
                ORDER BY indexname;
                """
            )
            assert [r[0] for r in cur.fetchall()] == [
                "idx_bpl_acct_deferred",
                "idx_bpl_group_id",
                "uq_bcg_one_open_per_acct",
                "uq_bcg_one_sealing_per_acct",
            ]


# ============================================================================
# 2. Foreign Keys, Composite Keys, Uniqueness & Lifecycle Invariants
# ============================================================================


def test_foreign_keys_composite_keys_and_on_delete_restrict(seeded_accounts):
    """Verify FK enforcement, cross-account group rejection, and ON DELETE RESTRICT."""
    pg_url, acc_1, acc_2, txn_ids = seeded_accounts
    ts = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    g1 = uuid4()

    with psycopg.connect(pg_url) as conn:
        with conn.cursor() as cur:
            txn_1 = _insert_txn(cur, acc_1, ts)
            txn_ids.append(txn_1)
            cur.execute("INSERT INTO account_behavioral_state (account_id) VALUES (%s);", (acc_1,))
            cur.execute(
                """
                INSERT INTO behavioral_commit_groups (group_id, account_id, group_ts, group_status)
                VALUES (%s, %s, %s, 'OPEN');
                """,
                (g1, acc_1, ts),
            )
            conn.commit()

    # Cross-account group assignment rejected by composite FK (group_id, account_id)
    with psycopg.connect(pg_url) as conn:
        with conn.cursor() as cur:
            txn_2 = _insert_txn(cur, acc_2, ts)
            txn_ids.append(txn_2)
            conn.commit()
            with pytest.raises(psycopg.errors.ForeignKeyViolation):
                cur.execute(
                    """
                    INSERT INTO behavioral_projection_ledger
                        (txn_id, account_id, occurred_at, admission_seq, amount_minor, projection_status, group_id)
                    VALUES (%s, %s, %s, 1, 10000, 'PENDING_PROJECTION', %s);
                    """,
                    (txn_2, acc_2, ts, g1),
                )
            conn.rollback()

    # Valid assignment to acc_1's OPEN group
    with psycopg.connect(pg_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO behavioral_projection_ledger
                    (txn_id, account_id, occurred_at, admission_seq, amount_minor, projection_status, group_id)
                VALUES (%s, %s, %s, 1, 10000, 'PENDING_PROJECTION', %s);
                """,
                (txn_1, acc_1, ts, g1),
            )
            conn.commit()

            # ON DELETE RESTRICT blocks deleting transaction or group referenced by ledger
            with pytest.raises(psycopg.errors.ForeignKeyViolation):
                cur.execute("DELETE FROM transactions WHERE txn_id = %s;", (txn_1,))
            conn.rollback()

            with pytest.raises(psycopg.errors.ForeignKeyViolation):
                cur.execute("DELETE FROM behavioral_commit_groups WHERE group_id = %s;", (g1,))
            conn.rollback()


def test_open_sealing_mutual_exclusion_and_lifecycle_transitions(seeded_accounts):
    """Verify (1 OPEN, 1 SEALING) is forbidden and invalid transitions are rejected."""
    pg_url, acc_1, _, txn_ids = seeded_accounts
    ts1 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    ts2 = ts1 + timedelta(seconds=10)
    g1, g2 = uuid4(), uuid4()

    with psycopg.connect(pg_url) as conn:
        with conn.cursor() as cur:
            t1 = _insert_txn(cur, acc_1, ts1)
            t2 = _insert_txn(cur, acc_1, ts2)
            txn_ids.extend([t1, t2])
            cur.execute("INSERT INTO account_behavioral_state (account_id) VALUES (%s);", (acc_1,))
            cur.execute(
                "INSERT INTO behavioral_commit_groups (group_id, account_id, group_ts, group_status) "
                "VALUES (%s, %s, %s, 'OPEN');",
                (g1, acc_1, ts1),
            )
            cur.execute(
                """
                INSERT INTO behavioral_projection_ledger
                    (txn_id, account_id, occurred_at, admission_seq, amount_minor, projection_status, group_id)
                VALUES (%s, %s, %s, 1, 10000, 'PENDING_PROJECTION', %s);
                """,
                (t1, acc_1, ts1, g1),
            )
            conn.commit()

            # Creating a second OPEN group fails partial unique index
            with pytest.raises(psycopg.errors.UniqueViolation):
                cur.execute(
                    "INSERT INTO behavioral_commit_groups (group_id, account_id, group_ts, group_status) "
                    "VALUES (%s, %s, %s, 'OPEN');",
                    (g2, acc_1, ts2),
                )
            conn.rollback()

            # Creating SEALING while OPEN exists fails trigger
            with pytest.raises(psycopg.errors.RaiseException):
                cur.execute(
                    "INSERT INTO behavioral_commit_groups "
                    "(group_id, account_id, group_ts, expected_member_count, group_status) "
                    "VALUES (%s, %s, %s, 1, 'SEALING');",
                    (g2, acc_1, ts2),
                )
            conn.rollback()

            # DEFERRABLE member count mismatch on OPEN -> SEALING fails at COMMIT
            cur.execute(
                "UPDATE behavioral_commit_groups SET group_status = 'SEALING', expected_member_count = 2 "
                "WHERE group_id = %s;",
                (g1,),
            )
            with pytest.raises(psycopg.errors.RaiseException):
                conn.commit()
            conn.rollback()

            # Valid OPEN -> SEALING with expected_member_count = 1
            cur.execute(
                "UPDATE behavioral_commit_groups SET group_status = 'SEALING', expected_member_count = 1 "
                "WHERE group_id = %s;",
                (g1,),
            )
            conn.commit()

            # Creating OPEN while SEALING exists fails trigger
            with pytest.raises(psycopg.errors.RaiseException):
                cur.execute(
                    "INSERT INTO behavioral_commit_groups (group_id, account_id, group_ts, group_status) "
                    "VALUES (%s, %s, %s, 'OPEN');",
                    (g2, acc_1, ts2),
                )
            conn.rollback()

            # Joining a SEALING group fails trigger
            with pytest.raises(psycopg.errors.RaiseException):
                cur.execute(
                    """
                    INSERT INTO behavioral_projection_ledger
                        (txn_id, account_id, occurred_at, admission_seq, amount_minor, projection_status, group_id)
                    VALUES (%s, %s, %s, 2, 10000, 'PENDING_PROJECTION', %s);
                    """,
                    (t2, acc_1, ts2, g1),
                )
            conn.rollback()

            # Setting ledger COMMITTED while group is SEALING fails trigger
            with pytest.raises(psycopg.errors.RaiseException):
                cur.execute(
                    "UPDATE behavioral_projection_ledger SET projection_status = 'COMMITTED', checkpoint_seq = 1 "
                    "WHERE txn_id = %s;",
                    (t1,),
                )
            conn.rollback()

            # Valid SEALING -> COMMITTED and STAGED_PENDING/PENDING_PROJECTION -> COMMITTED
            cur.execute(
                "UPDATE behavioral_commit_groups SET group_status = 'COMMITTED', checkpoint_seq = 1, committed_at = NOW() "
                "WHERE group_id = %s;",
                (g1,),
            )
            cur.execute(
                "UPDATE behavioral_projection_ledger SET projection_status = 'COMMITTED', checkpoint_seq = 1 "
                "WHERE txn_id = %s;",
                (t1,),
            )
            conn.commit()

            # Terminal status immutability: COMMITTED cannot revert
            with pytest.raises(psycopg.errors.RaiseException):
                cur.execute(
                    "UPDATE behavioral_projection_ledger SET projection_status = 'PENDING_PROJECTION' "
                    "WHERE txn_id = %s;",
                    (t1,),
                )
            conn.rollback()


# ============================================================================
# 3. Genuine Concurrent PostgreSQL Invariant Tests
# ============================================================================


def test_concurrent_open_and_sealing_serialization(seeded_accounts):
    """Concurrent connections attempting conflicting OPEN/SEALING states are serialized; (1 OPEN, 1 SEALING) is prevented."""
    pg_url, acc_1, _, _ = seeded_accounts
    ts1 = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    ts2 = ts1 + timedelta(seconds=5)

    with psycopg.connect(pg_url) as conn:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO account_behavioral_state (account_id) VALUES (%s);", (acc_1,))
            conn.commit()

    barrier = threading.Barrier(2)
    results: list[str] = []
    lock = threading.Lock()

    def worker(status: str, ts: datetime, count: int | None):
        with psycopg.connect(pg_url) as conn:
            with conn.cursor() as cur:
                barrier.wait()
                try:
                    cur.execute(
                        """
                        INSERT INTO behavioral_commit_groups
                            (group_id, account_id, group_ts, expected_member_count, group_status)
                        VALUES (%s, %s, %s, %s, %s);
                        """,
                        (uuid4(), acc_1, ts, count, status),
                    )
                    conn.commit()
                    outcome = f"{status}:COMMITTED"
                except Exception as exc:
                    conn.rollback()
                    outcome = f"{status}:REJECTED:{type(exc).__name__}"
                with lock:
                    results.append(outcome)

    # Note: SEALING requires a matching ledger row at COMMIT, so if SEALING wins the race
    # it will fail DEFERRABLE check at COMMIT; if OPEN wins, SEALING fails trigger immediately.
    # Either way, (1 OPEN, 1 SEALING) can NEVER exist simultaneously.
    t_open = threading.Thread(target=worker, args=("OPEN", ts1, None))
    t_seal = threading.Thread(target=worker, args=("SEALING", ts2, 1))
    t_open.start()
    t_seal.start()
    t_open.join(timeout=10)
    t_seal.join(timeout=10)

    assert len(results) == 2
    with psycopg.connect(pg_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT group_status FROM behavioral_commit_groups WHERE account_id = %s;",
                (acc_1,),
            )
            statuses = [r[0] for r in cur.fetchall()]
            assert not ("OPEN" in statuses and "SEALING" in statuses)
            assert len(statuses) <= 1


def test_concurrent_two_open_groups_only_one_commits(seeded_accounts):
    """Two concurrent transactions inserting OPEN groups for the same account result in exactly 1 commit."""
    pg_url, acc_1, _, _ = seeded_accounts
    ts1 = datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc)
    ts2 = ts1 + timedelta(seconds=5)

    with psycopg.connect(pg_url) as conn:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO account_behavioral_state (account_id) VALUES (%s);", (acc_1,))
            conn.commit()

    barrier = threading.Barrier(2)
    results: list[str] = []
    lock = threading.Lock()

    def worker(ts: datetime):
        with psycopg.connect(pg_url) as conn:
            with conn.cursor() as cur:
                barrier.wait()
                try:
                    cur.execute(
                        "INSERT INTO behavioral_commit_groups (group_id, account_id, group_ts, group_status) "
                        "VALUES (%s, %s, %s, 'OPEN');",
                        (uuid4(), acc_1, ts),
                    )
                    conn.commit()
                    res = "COMMITTED"
                except psycopg.errors.UniqueViolation:
                    conn.rollback()
                    res = "UNIQUE_VIOLATION"
                with lock:
                    results.append(res)

    t1 = threading.Thread(target=worker, args=(ts1,))
    t2 = threading.Thread(target=worker, args=(ts2,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert sorted(results) == ["COMMITTED", "UNIQUE_VIOLATION"]
