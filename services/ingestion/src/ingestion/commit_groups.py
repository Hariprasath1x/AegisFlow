"""Phase 3: Deferred event processing and commit-group lifecycle (ADR-0006 Sections 8.1–8.4, 9.1).

Implements the authoritative PostgreSQL state machine for:
- ADMIT_EVENT (14-case timestamp protocol with active_frontier_ts and drain-before-admit)
- DRAIN_OLDEST_DEFERRED (atomic promotion of min(occurred_at) DEFERRED_ASSIGNMENT rows)
- OPEN -> SEALING freeze
- PG Txn 2 SEALING -> COMMITTED seal (Welford minor-unit accumulators + checkpoint_seq + drain)
- Advisory PENDING_PROJECTION -> STAGED_PENDING transition helper
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import UUID, uuid4

from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from aegis_ml.features import definitions as D
from ingestion.persistence import (
    CurrencyMismatchError,
    DuplicateTransactionConflictError,
    PgStore,
    UnknownEntity,
    edges_for,
)
from ingestion.schemas import TransactionIn, compare_canonical_fields


class FencingMismatchError(Exception):
    """Raised when expected fencing_generation does not match account_behavioral_state."""


class CheckpointConflictError(Exception):
    """Raised when expected checkpoint_seq does not match account_behavioral_state."""


class GroupStateError(Exception):
    """Raised when a commit group violates expected membership or lifecycle invariants."""


@dataclass(frozen=True)
class GroupAdmissionResult:
    """Result of ADMIT_EVENT with commit-group assignment."""

    inserted: bool
    txn_id: UUID
    account_id: UUID
    admission_seq: int | None
    amount_minor: int
    projection_status: str
    group_id: UUID | None
    drained_group_id: UUID | None = None
    drained_count: int = 0


@dataclass(frozen=True)
class DrainResult:
    """Result of draining the oldest deferred timestamp into a new OPEN group."""

    group_id: UUID
    account_id: UUID
    group_ts: datetime
    drained_count: int
    txn_ids: tuple[UUID, ...]


@dataclass(frozen=True)
class SealResult:
    """Result of PG Txn 2 sealing a SEALING group to COMMITTED and draining next deferred ts."""

    group_id: UUID
    account_id: UUID
    group_ts: datetime
    checkpoint_seq: int
    member_count: int
    w_count: int
    w_mean_minor: float
    w_m2_minor: float
    max_amt_minor: int
    drained_group: DrainResult | None = None


def _ensure_utc(ts: datetime) -> datetime:
    return ts.astimezone(timezone.utc) if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)


def _lock_account_state(conn: Any, account_id: UUID) -> dict[str, Any]:
    """Ensure account_behavioral_state row exists and lock it FOR UPDATE."""
    conn.execute(
        text(
            "INSERT INTO account_behavioral_state (account_id) "
            "VALUES (:account_id) ON CONFLICT (account_id) DO NOTHING;"
        ),
        {"account_id": account_id},
    )
    row = conn.execute(
        text(
            "SELECT account_id, fencing_generation, next_admission_seq, committed_ts, "
            "       checkpoint_seq, last_group_id, w_count, w_mean_minor, w_m2_minor, max_amt_minor "
            "FROM account_behavioral_state "
            "WHERE account_id = :account_id "
            "FOR UPDATE;"
        ),
        {"account_id": account_id},
    ).mappings().one()
    return dict(row)


def _drain_oldest_deferred_in_txn(conn: Any, account_id: UUID, deferred_min_ts: datetime) -> DrainResult:
    """Atomically promote all DEFERRED_ASSIGNMENT rows at deferred_min_ts into a new OPEN group."""
    rows = conn.execute(
        text(
            "SELECT txn_id "
            "FROM behavioral_projection_ledger "
            "WHERE account_id = :account_id "
            "  AND projection_status = 'DEFERRED_ASSIGNMENT' "
            "  AND occurred_at = :deferred_min_ts "
            "ORDER BY admission_seq ASC, txn_id ASC "
            "FOR UPDATE;"
        ),
        {"account_id": account_id, "deferred_min_ts": deferred_min_ts},
    ).fetchall()
    if not rows:
        raise GroupStateError(f"No DEFERRED_ASSIGNMENT rows found at {deferred_min_ts} for {account_id}")

    txn_ids = tuple(r[0] for r in rows)
    new_group_id = uuid4()

    conn.execute(
        text(
            "INSERT INTO behavioral_commit_groups ("
            "    group_id, account_id, group_ts, group_status"
            ") VALUES ("
            "    :group_id, :account_id, :group_ts, 'OPEN'"
            ");"
        ),
        {"group_id": new_group_id, "account_id": account_id, "group_ts": deferred_min_ts},
    )

    conn.execute(
        text(
            "UPDATE behavioral_projection_ledger "
            "SET projection_status = 'PENDING_PROJECTION', "
            "    group_id = :group_id, "
            "    updated_at = NOW() "
            "WHERE txn_id = ANY(:txn_ids);"
        ),
        {"group_id": new_group_id, "txn_ids": list(txn_ids)},
    )

    return DrainResult(
        group_id=new_group_id,
        account_id=account_id,
        group_ts=_ensure_utc(deferred_min_ts),
        drained_count=len(txn_ids),
        txn_ids=txn_ids,
    )


def _freeze_group_in_txn(conn: Any, group_id: UUID) -> int:
    """Freeze an OPEN behavioral_commit_groups row to SEALING with exact member count."""
    member_count = int(
        conn.execute(
            text("SELECT COUNT(*) FROM behavioral_projection_ledger WHERE group_id = :group_id;"),
            {"group_id": group_id},
        ).scalar_one()
    )
    conn.execute(
        text(
            "UPDATE behavioral_commit_groups "
            "SET group_status = 'SEALING', expected_member_count = :cnt "
            "WHERE group_id = :group_id AND group_status = 'OPEN';"
        ),
        {"group_id": group_id, "cnt": member_count},
    )
    return member_count


def admit_with_group_lifecycle(
    engine: Engine,
    t: TransactionIn,
    *,
    store: PgStore | None = None,
) -> GroupAdmissionResult:
    """Execute ADR-0006 ADMIT_EVENT (Cases 1–14) atomically in one PostgreSQL transaction.

    Preserves Phase 2 currency, deduplication, and gap-free admission_seq guarantees while
    assigning behavioral_commit_groups / behavioral_projection_ledger states according to
    active_frontier_ts = max(committed_ts, sealing_ts, open_ts) and the Drain-Before-Admit gate.
    """
    pg_store = store or PgStore(engine)
    amount_minor = D.amount_minor(t.amount)
    edge_list = edges_for(t)
    stmt, params = pg_store._build_insert_stmt_and_params(t)
    ts_utc = _ensure_utc(t.ts)

    try:
        with engine.begin() as conn:
            acct_currency = conn.execute(
                text("SELECT currency FROM accounts WHERE account_id = :account_id;"),
                {"account_id": t.account_id},
            ).scalar_one_or_none()
            if acct_currency is None:
                raise UnknownEntity("Unknown account_id.")

            normalized_acct_currency = acct_currency.strip()
            if normalized_acct_currency != t.currency:
                raise CurrencyMismatchError(expected=normalized_acct_currency, got=t.currency)

            state = _lock_account_state(conn, t.account_id)

            res = conn.execute(stmt, params).scalar_one_or_none()
            inserted = res is not None

            if not inserted:
                existing_txn = pg_store._fetch_transaction(conn, t.id)
                if existing_txn is None:
                    raise RuntimeError("Transaction conflict detected but durable record could not be retrieved")
                if existing_txn.account_id != t.account_id:
                    raise DuplicateTransactionConflictError("Transaction ID already exists for a different account")
                if not compare_canonical_fields(existing_txn, t):
                    raise DuplicateTransactionConflictError("Transaction ID already exists with conflicting payload")

                existing_ledger = conn.execute(
                    text(
                        "SELECT account_id, admission_seq, amount_minor, projection_status, group_id "
                        "FROM behavioral_projection_ledger "
                        "WHERE txn_id = :txn_id;"
                    ),
                    {"txn_id": t.id},
                ).mappings().one_or_none()
                if existing_ledger is not None:
                    if existing_ledger["account_id"] != existing_txn.account_id:
                        raise DuplicateTransactionConflictError(
                            "Behavioral ledger account_id mismatch for existing transaction"
                        )
                    return GroupAdmissionResult(
                        inserted=False,
                        txn_id=existing_txn.id,
                        account_id=existing_txn.account_id,
                        admission_seq=int(existing_ledger["admission_seq"]),
                        amount_minor=int(existing_ledger["amount_minor"]),
                        projection_status=str(existing_ledger["projection_status"]),
                        group_id=existing_ledger["group_id"],
                    )
                return GroupAdmissionResult(
                    inserted=False,
                    txn_id=existing_txn.id,
                    account_id=existing_txn.account_id,
                    admission_seq=None,
                    amount_minor=D.amount_minor(existing_txn.amount),
                    projection_status="LEGACY",
                    group_id=None,
                )

            pg_store._upsert_edges(conn, t, edge_list)

            seq = int(
                conn.execute(
                    text(
                        "UPDATE account_behavioral_state "
                        "SET next_admission_seq = next_admission_seq + 1, updated_at = NOW() "
                        "WHERE account_id = :account_id "
                        "RETURNING next_admission_seq;"
                    ),
                    {"account_id": t.account_id},
                ).scalar_one()
            )

            committed_ts = _ensure_utc(state["committed_ts"]) if state["committed_ts"] is not None else None
            open_row = conn.execute(
                text(
                    "SELECT group_id, group_ts FROM behavioral_commit_groups "
                    "WHERE account_id = :account_id AND group_status = 'OPEN';"
                ),
                {"account_id": t.account_id},
            ).mappings().one_or_none()
            sealing_row = conn.execute(
                text(
                    "SELECT group_id, group_ts FROM behavioral_commit_groups "
                    "WHERE account_id = :account_id AND group_status = 'SEALING';"
                ),
                {"account_id": t.account_id},
            ).mappings().one_or_none()
            deferred_min_raw = conn.execute(
                text(
                    "SELECT MIN(occurred_at) FROM behavioral_projection_ledger "
                    "WHERE account_id = :account_id AND projection_status = 'DEFERRED_ASSIGNMENT';"
                ),
                {"account_id": t.account_id},
            ).scalar_one()

            open_ts = _ensure_utc(open_row["group_ts"]) if open_row else None
            sealing_ts = _ensure_utc(sealing_row["group_ts"]) if sealing_row else None
            deferred_min_ts = _ensure_utc(deferred_min_raw) if deferred_min_raw is not None else None

            frontier_candidates = [x for x in (committed_ts, sealing_ts, open_ts) if x is not None]
            active_frontier_ts = max(frontier_candidates) if frontier_candidates else None

            drained_group_id: UUID | None = None
            drained_count = 0
            assigned_group_id: UUID | None = None
            projection_status: str

            # Cases 2, 3, 7: strictly before active_frontier_ts or equal to committed_ts/sealing_ts
            if active_frontier_ts is not None and (
                ts_utc < active_frontier_ts
                or (committed_ts is not None and ts_utc == committed_ts)
                or (sealing_ts is not None and ts_utc == sealing_ts)
            ):
                projection_status = "SKIPPED_LATE"

            # Cases 5, 6: OPEN group exists
            elif open_row is not None and open_ts is not None:
                if ts_utc == open_ts:
                    projection_status = "PENDING_PROJECTION"
                    assigned_group_id = open_row["group_id"]
                else:
                    # ts_utc > open_ts -> freeze OPEN -> SEALING, defer incoming ts
                    _freeze_group_in_txn(conn, open_row["group_id"])
                    projection_status = "DEFERRED_ASSIGNMENT"

            # Cases 8–11: SEALING group exists (open_row is None)
            elif sealing_row is not None:
                projection_status = "DEFERRED_ASSIGNMENT"

            # Cases 1, 4a, 4b, 4c: no OPEN or SEALING group exists
            else:
                if deferred_min_ts is None or ts_utc < deferred_min_ts:
                    # Case 1 or Case 4a: create OPEN at ts_utc
                    assigned_group_id = uuid4()
                    conn.execute(
                        text(
                            "INSERT INTO behavioral_commit_groups (group_id, account_id, group_ts, group_status) "
                            "VALUES (:group_id, :account_id, :group_ts, 'OPEN');"
                        ),
                        {"group_id": assigned_group_id, "account_id": t.account_id, "group_ts": ts_utc},
                    )
                    projection_status = "PENDING_PROJECTION"
                else:
                    # Drain-Before-Admit Gate (Cases 4b & 4c): drain deferred_min_ts first
                    drain_res = _drain_oldest_deferred_in_txn(conn, t.account_id, deferred_min_ts)
                    drained_group_id = drain_res.group_id
                    drained_count = drain_res.drained_count
                    if ts_utc == deferred_min_ts:
                        # Case 4b: join drained OPEN group
                        assigned_group_id = drain_res.group_id
                        projection_status = "PENDING_PROJECTION"
                    else:
                        # Case 4c: ts_utc > deferred_min_ts -> freeze drained OPEN -> SEALING, defer ts_utc
                        _freeze_group_in_txn(conn, drain_res.group_id)
                        projection_status = "DEFERRED_ASSIGNMENT"

            conn.execute(
                text(
                    "INSERT INTO behavioral_projection_ledger ("
                    "    txn_id, account_id, occurred_at, admission_seq, amount_minor, projection_status, group_id"
                    ") VALUES ("
                    "    :txn_id, :account_id, :occurred_at, :admission_seq, :amount_minor, :projection_status, :group_id"
                    ");"
                ),
                {
                    "txn_id": t.id,
                    "account_id": t.account_id,
                    "occurred_at": ts_utc,
                    "admission_seq": seq,
                    "amount_minor": amount_minor,
                    "projection_status": projection_status,
                    "group_id": assigned_group_id,
                },
            )

            return GroupAdmissionResult(
                inserted=True,
                txn_id=t.id,
                account_id=t.account_id,
                admission_seq=seq,
                amount_minor=amount_minor,
                projection_status=projection_status,
                group_id=assigned_group_id,
                drained_group_id=drained_group_id,
                drained_count=drained_count,
            )
    except IntegrityError as exc:
        pg_store._translate_integrity_error(exc)
        raise


def freeze_open_group(engine: Engine, account_id: UUID) -> tuple[UUID, int] | None:
    """Freeze the current OPEN group for account_id to SEALING under FOR UPDATE."""
    with engine.begin() as conn:
        _lock_account_state(conn, account_id)
        open_row = conn.execute(
            text(
                "SELECT group_id FROM behavioral_commit_groups "
                "WHERE account_id = :account_id AND group_status = 'OPEN';"
            ),
            {"account_id": account_id},
        ).one_or_none()
        if open_row is None:
            return None
        gid = open_row[0]
        cnt = _freeze_group_in_txn(conn, gid)
        return gid, cnt


def drain_oldest_deferred(engine: Engine, account_id: UUID) -> DrainResult | None:
    """Drain the oldest deferred timestamp into a new OPEN group if no OPEN/SEALING group exists."""
    with engine.begin() as conn:
        _lock_account_state(conn, account_id)
        active_group = conn.execute(
            text(
                "SELECT 1 FROM behavioral_commit_groups "
                "WHERE account_id = :account_id AND group_status IN ('OPEN', 'SEALING') "
                "LIMIT 1;"
            ),
            {"account_id": account_id},
        ).one_or_none()
        if active_group is not None:
            return None

        deferred_min = conn.execute(
            text(
                "SELECT MIN(occurred_at) FROM behavioral_projection_ledger "
                "WHERE account_id = :account_id AND projection_status = 'DEFERRED_ASSIGNMENT';"
            ),
            {"account_id": account_id},
        ).scalar_one()
        if deferred_min is None:
            return None

        return _drain_oldest_deferred_in_txn(conn, account_id, deferred_min)


def seal_sealing_group_and_drain(
    engine: Engine,
    account_id: UUID,
    *,
    expected_fencing_gen: int | None = None,
    expected_checkpoint_seq: int | None = None,
) -> SealResult | None:
    """Execute PG Txn 2: seal SEALING group -> COMMITTED, update Welford state, and drain next deferred ts."""
    with engine.begin() as conn:
        state = _lock_account_state(conn, account_id)

        if expected_fencing_gen is not None and int(state["fencing_generation"]) != expected_fencing_gen:
            raise FencingMismatchError(
                f"Expected fencing_generation={expected_fencing_gen}, got {state['fencing_generation']}"
            )
        if expected_checkpoint_seq is not None and int(state["checkpoint_seq"]) != expected_checkpoint_seq:
            raise CheckpointConflictError(
                f"Expected checkpoint_seq={expected_checkpoint_seq}, got {state['checkpoint_seq']}"
            )

        sealing_row = conn.execute(
            text(
                "SELECT group_id, group_ts, expected_member_count "
                "FROM behavioral_commit_groups "
                "WHERE account_id = :account_id AND group_status = 'SEALING';"
            ),
            {"account_id": account_id},
        ).mappings().one_or_none()
        if sealing_row is None:
            return None

        gid = sealing_row["group_id"]
        group_ts = _ensure_utc(sealing_row["group_ts"])
        expected_count = int(sealing_row["expected_member_count"])

        members = conn.execute(
            text(
                "SELECT txn_id, amount_minor, projection_status "
                "FROM behavioral_projection_ledger "
                "WHERE group_id = :group_id "
                "ORDER BY admission_seq ASC, txn_id ASC "
                "FOR UPDATE;"
            ),
            {"group_id": gid},
        ).mappings().all()

        if len(members) != expected_count:
            raise GroupStateError(
                f"Group {gid} member count mismatch: expected {expected_count}, found {len(members)}"
            )

        w_count = int(state["w_count"])
        w_mean = float(state["w_mean_minor"])
        w_m2 = float(state["w_m2_minor"])
        max_amt = int(state["max_amt_minor"])

        for m in members:
            if m["projection_status"] not in ("PENDING_PROJECTION", "STAGED_PENDING"):
                raise GroupStateError(
                    f"Cannot seal txn {m['txn_id']} with status {m['projection_status']}"
                )
            amt = int(m["amount_minor"])
            w_count += 1
            delta = float(amt) - w_mean
            w_mean += delta / float(w_count)
            delta2 = float(amt) - w_mean
            w_m2 += delta * delta2
            if amt > max_amt:
                max_amt = amt

        new_ckpt = int(state["checkpoint_seq"]) + 1

        conn.execute(
            text(
                "UPDATE behavioral_commit_groups "
                "SET group_status = 'COMMITTED', checkpoint_seq = :ckpt, committed_at = NOW() "
                "WHERE group_id = :group_id;"
            ),
            {"ckpt": new_ckpt, "group_id": gid},
        )
        conn.execute(
            text(
                "UPDATE behavioral_projection_ledger "
                "SET projection_status = 'COMMITTED', checkpoint_seq = :ckpt, updated_at = NOW() "
                "WHERE group_id = :group_id;"
            ),
            {"ckpt": new_ckpt, "group_id": gid},
        )
        conn.execute(
            text(
                "UPDATE account_behavioral_state "
                "SET committed_ts = :committed_ts, "
                "    checkpoint_seq = :ckpt, "
                "    last_group_id = :last_group_id, "
                "    w_count = :w_count, "
                "    w_mean_minor = :w_mean, "
                "    w_m2_minor = :w_m2, "
                "    max_amt_minor = :max_amt, "
                "    updated_at = NOW() "
                "WHERE account_id = :account_id;"
            ),
            {
                "committed_ts": group_ts,
                "ckpt": new_ckpt,
                "last_group_id": gid,
                "w_count": w_count,
                "w_mean": w_mean,
                "w_m2": w_m2,
                "max_amt": max_amt,
                "account_id": account_id,
            },
        )

        next_deferred_min = conn.execute(
            text(
                "SELECT MIN(occurred_at) FROM behavioral_projection_ledger "
                "WHERE account_id = :account_id AND projection_status = 'DEFERRED_ASSIGNMENT';"
            ),
            {"account_id": account_id},
        ).scalar_one()

        drained: DrainResult | None = None
        if next_deferred_min is not None:
            drained = _drain_oldest_deferred_in_txn(conn, account_id, next_deferred_min)

        return SealResult(
            group_id=gid,
            account_id=account_id,
            group_ts=group_ts,
            checkpoint_seq=new_ckpt,
            member_count=len(members),
            w_count=w_count,
            w_mean_minor=w_mean,
            w_m2_minor=w_m2,
            max_amt_minor=max_amt,
            drained_group=drained,
        )


def mark_ledger_staged_pending(engine: Engine, account_id: UUID, txn_ids: Sequence[UUID]) -> int:
    """Advisory transition PENDING_PROJECTION -> STAGED_PENDING under account FOR UPDATE."""
    if not txn_ids:
        return 0
    with engine.begin() as conn:
        _lock_account_state(conn, account_id)
        res = conn.execute(
            text(
                "UPDATE behavioral_projection_ledger "
                "SET projection_status = 'STAGED_PENDING', updated_at = NOW() "
                "WHERE account_id = :account_id "
                "  AND txn_id = ANY(:txn_ids) "
                "  AND projection_status = 'PENDING_PROJECTION';"
            ),
            {"account_id": account_id, "txn_ids": list(txn_ids)},
        )
        return int(res.rowcount or 0)
