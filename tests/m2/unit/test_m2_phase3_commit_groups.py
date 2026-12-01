"""Phase 3 tests: Deferred event processing, 14-case ADMIT_EVENT protocol,
queue-bypass prevention, PG Txn 2 Welford seal, rollback, and concurrency (ADR-0006).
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
from sqlalchemy import create_engine

from ingestion import config
from ingestion.commit_groups import (
    CheckpointConflictError,
    FencingMismatchError,
    admit_with_group_lifecycle,
    drain_oldest_deferred,
    freeze_open_group,
    mark_ledger_staged_pending,
    seal_sealing_group_and_drain,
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
def pg_phase3_engine():
    try:
        with psycopg.connect(PG_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable ({exc}); skipping Phase 3 tests.")
    command.upgrade(_alembic_cfg(), "m2_0004")
    return create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=12, max_overflow=8)


@pytest.fixture(scope="function")
def seeded_phase3(pg_phase3_engine):
    cust_id = uuid4()
    acc_1 = uuid4()

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) "
                "VALUES (%s, %s, 'Phase3 Cust', 'IN');",
                (cust_id, f"CUST-{cust_id.hex[:20]}"),
            )
            cur.execute(
                "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                (acc_1, cust_id, f"P3A1-{acc_1.hex[:20]}"),
            )
            conn.commit()

    yield pg_phase3_engine, acc_1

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
    return datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=sec)


def _txn(acc_1: UUID, sec: int, amount: str = "100.00", txn_id: UUID | None = None) -> TransactionIn:
    return TransactionIn(
        id=txn_id or uuid4(),
        ts=_ts(sec),
        account_id=acc_1,
        amount=Decimal(amount),
        currency="INR",
        channel="card",
    )


# ============================================================================
# 1. ADMIT_EVENT 14-Case Protocol & Queue-Bypass Prevention (100/120/130/119/125/130)
# ============================================================================


def test_admit_event_cases_late_open_sealing_and_welford_seal(seeded_phase3):
    """Covers cold start, same-ts join, freeze->SEALING, late rejection, STAGED_PENDING, and PG Txn 2 Welford seal."""
    engine, acc_1 = seeded_phase3

    # Case 1: Cold start at t=100 -> OPEN(100), PENDING_PROJECTION
    r1 = admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    assert r1.projection_status == "PENDING_PROJECTION"
    assert r1.group_id is not None

    # Case 5: t=100 joins OPEN(100)
    r2 = admit_with_group_lifecycle(engine, _txn(acc_1, 100, "20.00"))
    assert r2.projection_status == "PENDING_PROJECTION"
    assert r2.group_id == r1.group_id

    # Advisory STAGED_PENDING transition
    assert mark_ledger_staged_pending(engine, acc_1, [r1.txn_id]) == 1

    # Case 6: t=120 > open_ts(100) -> freezes OPEN(100) to SEALING (count=2), defers t=120
    r3 = admit_with_group_lifecycle(engine, _txn(acc_1, 120, "30.00"))
    assert r3.projection_status == "DEFERRED_ASSIGNMENT"
    assert r3.group_id is None

    # Case 7: t=100 == sealing_ts -> terminal SKIPPED_LATE
    r_late_seal = admit_with_group_lifecycle(engine, _txn(acc_1, 100, "99.00"))
    assert r_late_seal.projection_status == "SKIPPED_LATE"
    assert r_late_seal.group_id is None

    # Case 2: t=90 < active_frontier_ts(100) -> terminal SKIPPED_LATE
    r_late_old = admit_with_group_lifecycle(engine, _txn(acc_1, 90, "99.00"))
    assert r_late_old.projection_status == "SKIPPED_LATE"

    # Case 8/10/11: t=130 and t=115 while SEALING(100) -> DEFERRED_ASSIGNMENT
    r4 = admit_with_group_lifecycle(engine, _txn(acc_1, 130, "40.00"))
    r5 = admit_with_group_lifecycle(engine, _txn(acc_1, 115, "50.00"))
    assert r4.projection_status == "DEFERRED_ASSIGNMENT"
    assert r5.projection_status == "DEFERRED_ASSIGNMENT"

    # PG Txn 2: seal SEALING(100) -> COMMITTED (ckpt=1), Welford over {1000, 2000} minor, drain min=115
    seal = seal_sealing_group_and_drain(engine, acc_1, expected_fencing_gen=0, expected_checkpoint_seq=0)
    assert seal is not None
    assert seal.checkpoint_seq == 1
    assert seal.member_count == 2
    assert seal.w_count == 2
    assert seal.w_mean_minor == pytest.approx(1500.0)
    assert seal.w_m2_minor == pytest.approx(500000.0)
    assert seal.max_amt_minor == 2000
    assert seal.drained_group is not None
    assert seal.drained_group.group_ts == _ts(115)
    assert seal.drained_group.drained_count == 1

    # Case 3: t=100 == committed_ts -> terminal SKIPPED_LATE
    r_late_comm = admit_with_group_lifecycle(engine, _txn(acc_1, 100, "99.00"))
    assert r_late_comm.projection_status == "SKIPPED_LATE"


def test_queue_bypass_prevention_100_120_130_119_125_130(seeded_phase3):
    """Verifies ADR-0006 Section 8.1 Scenario 3: C(125) never bypasses A(120), and 119 precedes 120."""
    engine, acc_1 = seeded_phase3

    # Setup: committed_ts = 100, A(120) and B(130) DEFERRED_ASSIGNMENT, no OPEN/SEALING group
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    admit_with_group_lifecycle(engine, _txn(acc_1, 120, "20.00"))
    admit_with_group_lifecycle(engine, _txn(acc_1, 130, "30.00"))
    # Seal 100 without draining by checking direct state, OR test both branches:
    # First seal 100 -> drains 120 into OPEN; let's also test raw (committed=100, no OPEN/SEALING, A(120) & B(130) deferred)
    seal = seal_sealing_group_and_drain(engine, acc_1)
    assert seal is not None and seal.drained_group is not None
    assert seal.drained_group.group_ts == _ts(120)

    # Now test full 100 / 120 / 130 / 119 / 125 / 130 on a fresh account
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM behavioral_projection_ledger WHERE account_id = %s;", (acc_1,))
            cur.execute("DELETE FROM behavioral_commit_groups WHERE account_id = %s;", (acc_1,))
            cur.execute("DELETE FROM account_behavioral_state WHERE account_id = %s;", (acc_1,))
            cur.execute("DELETE FROM transactions WHERE account_id = %s;", (acc_1,))
            conn.commit()

    # Commit t=100 with no deferred rows
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)

    # Seed A(120) and B(130) as DEFERRED_ASSIGNMENT directly via a sealed 100?
    # Simpler: insert 120 & 130 into transactions + ledger as DEFERRED_ASSIGNMENT (simulating post-crash/pre-drain)
    for sec in (120, 130):
        t_def = _txn(acc_1, sec, "25.00")
        with psycopg.connect(PG_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO transactions (txn_id, external_ref, account_id, channel, direction, amount, currency, occurred_at) "
                    "VALUES (%s, %s, %s, 'card', 'debit', 25.00, 'INR', %s);",
                    (t_def.id, str(t_def.id), acc_1, t_def.ts),
                )
                cur.execute(
                    "UPDATE account_behavioral_state SET next_admission_seq = next_admission_seq + 1 "
                    "WHERE account_id = %s RETURNING next_admission_seq;",
                    (acc_1,),
                )
                seq = cur.fetchone()[0]
                cur.execute(
                    "INSERT INTO behavioral_projection_ledger (txn_id, account_id, occurred_at, admission_seq, amount_minor, projection_status) "
                    "VALUES (%s, %s, %s, %s, 2500, 'DEFERRED_ASSIGNMENT');",
                    (t_def.id, acc_1, t_def.ts, seq),
                )
                conn.commit()

    # 119 arrives while 120 & 130 are deferred (no OPEN/SEALING) -> Case 4a creates OPEN(119)
    r119 = admit_with_group_lifecycle(engine, _txn(acc_1, 119, "15.00"))
    assert r119.projection_status == "PENDING_PROJECTION"
    assert r119.drained_group_id is None

    # 125 arrives while OPEN(119) exists -> Case 6 freezes 119->SEALING, defers 125
    r125 = admit_with_group_lifecycle(engine, _txn(acc_1, 125, "35.00"))
    assert r125.projection_status == "DEFERRED_ASSIGNMENT"

    # 130 arrives while SEALING(119) exists -> Case 8/11 defers 130 alongside B(130)
    r130_2 = admit_with_group_lifecycle(engine, _txn(acc_1, 130, "45.00"))
    assert r130_2.projection_status == "DEFERRED_ASSIGNMENT"

    # Seal 119 -> drains 120; freeze+seal 120 -> drains 125; freeze+seal 125 -> drains both 130 rows
    s119 = seal_sealing_group_and_drain(engine, acc_1)
    assert s119.drained_group.group_ts == _ts(120) and s119.drained_group.drained_count == 1
    freeze_open_group(engine, acc_1)
    s120 = seal_sealing_group_and_drain(engine, acc_1)
    assert s120.drained_group.group_ts == _ts(125) and s120.drained_group.drained_count == 1
    freeze_open_group(engine, acc_1)
    s125 = seal_sealing_group_and_drain(engine, acc_1)
    assert s125.drained_group.group_ts == _ts(130) and s125.drained_group.drained_count == 2


def test_c125_drain_before_admit_when_no_open_or_sealing(seeded_phase3):
    """Case 4c: committed_ts=100, A(120) & B(130) deferred, no OPEN/SEALING -> C(125) drains A(120) and freezes it."""
    engine, acc_1 = seeded_phase3
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)

    for sec in (120, 130):
        t_def = _txn(acc_1, sec, "20.00")
        with psycopg.connect(PG_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO transactions (txn_id, external_ref, account_id, channel, direction, amount, currency, occurred_at) "
                    "VALUES (%s, %s, %s, 'card', 'debit', 20.00, 'INR', %s);",
                    (t_def.id, str(t_def.id), acc_1, t_def.ts),
                )
                cur.execute(
                    "UPDATE account_behavioral_state SET next_admission_seq = next_admission_seq + 1 "
                    "WHERE account_id = %s RETURNING next_admission_seq;",
                    (acc_1,),
                )
                seq = cur.fetchone()[0]
                cur.execute(
                    "INSERT INTO behavioral_projection_ledger (txn_id, account_id, occurred_at, admission_seq, amount_minor, projection_status) "
                    "VALUES (%s, %s, %s, %s, 2000, 'DEFERRED_ASSIGNMENT');",
                    (t_def.id, acc_1, t_def.ts, seq),
                )
                conn.commit()

    # C(125) triggers Case 4c: drains A(120) -> OPEN -> SEALING, C(125) -> DEFERRED_ASSIGNMENT
    r125 = admit_with_group_lifecycle(engine, _txn(acc_1, 125, "25.00"))
    assert r125.projection_status == "DEFERRED_ASSIGNMENT"
    assert r125.drained_group_id is not None
    assert r125.drained_count == 1

    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT group_ts, group_status, expected_member_count FROM behavioral_commit_groups WHERE group_id = %s;",
                (r125.drained_group_id,),
            )
            assert cur.fetchone() == (_ts(120), "SEALING", 1)


def test_noop_fence_checkpoint_and_rollback_safety(seeded_phase3):
    """Empty/no-op calls return None; fencing/checkpoint mismatch aborts without partial writes."""
    engine, acc_1 = seeded_phase3
    assert freeze_open_group(engine, acc_1) is None
    assert drain_oldest_deferred(engine, acc_1) is None
    assert seal_sealing_group_and_drain(engine, acc_1) is None

    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "50.00"))
    freeze_open_group(engine, acc_1)

    with pytest.raises(FencingMismatchError):
        seal_sealing_group_and_drain(engine, acc_1, expected_fencing_gen=99)
    with pytest.raises(CheckpointConflictError):
        seal_sealing_group_and_drain(engine, acc_1, expected_checkpoint_seq=99)

    # Group remains SEALING and seals cleanly on valid retry
    seal = seal_sealing_group_and_drain(engine, acc_1, expected_fencing_gen=0, expected_checkpoint_seq=0)
    assert seal is not None and seal.checkpoint_seq == 1


# ============================================================================
# 2. Genuine Concurrency Tests (Admission vs Drain & Same-Timestamp Burst)
# ============================================================================


def test_concurrent_same_timestamp_admissions_join_single_open_group(seeded_phase3):
    """4 concurrent connections submitting at t=100 all join one OPEN(100) group with gap-free seqs 1..4."""
    engine, acc_1 = seeded_phase3
    n = 4
    barrier = threading.Barrier(n)
    results = []
    lock = threading.Lock()

    def worker():
        barrier.wait()
        res = admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
        with lock:
            results.append(res)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=15)

    assert len(results) == n
    assert len({r.group_id for r in results}) == 1
    assert all(r.projection_status == "PENDING_PROJECTION" for r in results)
    assert sorted(r.admission_seq for r in results) == [1, 2, 3, 4]


def test_concurrent_c125_admission_vs_drain_never_bypasses_a120(seeded_phase3):
    """Concurrent C(125) admission racing standalone drain_oldest_deferred when A(120) is deferred."""
    engine, acc_1 = seeded_phase3
    admit_with_group_lifecycle(engine, _txn(acc_1, 100, "10.00"))
    freeze_open_group(engine, acc_1)
    seal_sealing_group_and_drain(engine, acc_1)

    t_a = _txn(acc_1, 120, "20.00")
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO transactions (txn_id, external_ref, account_id, channel, direction, amount, currency, occurred_at) "
                "VALUES (%s, %s, %s, 'card', 'debit', 20.00, 'INR', %s);",
                (t_a.id, str(t_a.id), acc_1, t_a.ts),
            )
            cur.execute(
                "UPDATE account_behavioral_state SET next_admission_seq = next_admission_seq + 1 "
                "WHERE account_id = %s RETURNING next_admission_seq;",
                (acc_1,),
            )
            seq = cur.fetchone()[0]
            cur.execute(
                "INSERT INTO behavioral_projection_ledger (txn_id, account_id, occurred_at, admission_seq, amount_minor, projection_status) "
                "VALUES (%s, %s, %s, %s, 2000, 'DEFERRED_ASSIGNMENT');",
                (t_a.id, acc_1, t_a.ts, seq),
            )
            conn.commit()

    barrier = threading.Barrier(2)
    admit_res = []
    drain_res = []

    def run_admit():
        barrier.wait()
        admit_res.append(admit_with_group_lifecycle(engine, _txn(acc_1, 125, "25.00")))

    def run_drain():
        barrier.wait()
        drain_res.append(drain_oldest_deferred(engine, acc_1))

    t1 = threading.Thread(target=run_admit)
    t2 = threading.Thread(target=run_drain)
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)

    assert admit_res[0].projection_status == "DEFERRED_ASSIGNMENT"
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT group_ts, group_status FROM behavioral_commit_groups WHERE account_id = %s AND group_status != 'COMMITTED';",
                (acc_1,),
            )
            active = cur.fetchall()
            # Only G2(120) SEALING exists; C(125) never bypassed A(120)
            assert active == [(_ts(120), "SEALING")]
