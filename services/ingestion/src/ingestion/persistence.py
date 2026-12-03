"""PostgreSQL and in-memory persistence layer for transaction ingestion and entity edges."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol, Sequence
from uuid import UUID
from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from aegis_ml.features import definitions as D
from ingestion.schemas import TransactionIn, compare_canonical_fields


_M2_CHANNELS: frozenset[str] = frozenset({"card", "transfer", "wallet"})


class UnknownEntity(Exception):
    """Raised when a foreign-key constraint is violated (e.g. unknown account reference)."""


class LegacyReconstructionError(Exception):
    """Base exception for stored legacy transactions that cannot be reconstructed as M2 TransactionIn."""

    def __init__(self, field: str, error_code: str = "ERR_LEGACY_RECONSTRUCTION") -> None:
        self.field = field
        self.error_code = error_code
        super().__init__(f"Legacy reconstruction failed for field={field!r} (code={error_code})")


class LegacyTransactionError(LegacyReconstructionError):
    """Raised when a stored channel or currency cannot be represented in M2 TransactionIn schema."""

    def __init__(self, field: str, error_code: str = "ERR_LEGACY_RECONSTRUCTION") -> None:
        super().__init__(field=field, error_code=error_code)


class LegacyDeviceIdError(LegacyReconstructionError):
    """Raised when a stored device_id cannot be parsed as a UUID. Never stores or logs raw device ID strings."""

    def __init__(self, error_code: str = "ERR_LEGACY_DEVICE_ID") -> None:
        super().__init__(field="device_id", error_code=error_code)


class DuplicateExternalRefError(Exception):
    """Raised when an insert violates the unique constraint on external_ref (SQLSTATE 23505) with a differing txn_id."""

    def __init__(self, error_code: str = "ERR_EXTERNAL_REF_CONFLICT") -> None:
        self.error_code = error_code
        super().__init__(f"External reference conflict ({error_code})")


class DuplicateTransactionConflictError(Exception):
    """Raised when an existing txn_id is re-submitted with a different account_id or conflicting canonical fields."""

    def __init__(self, detail: str = "Transaction ID already exists with conflicting identity or payload") -> None:
        self.detail = detail
        super().__init__(detail)


class CurrencyMismatchError(Exception):
    """Raised when TransactionIn.currency does not match the account's immutable single currency."""

    def __init__(self, expected: str, got: str) -> None:
        self.expected = expected
        self.got = got
        super().__init__(f"Currency mismatch: account currency is {expected!r}, got {got!r}")


@dataclass(frozen=True)
class AdmissionResult:
    """Result of an idempotent Phase 2 transaction admission."""

    inserted: bool
    txn_id: UUID
    account_id: UUID
    admission_seq: int | None
    amount_minor: int
    projection_status: str


def _safe_device_uuid(raw: str | None) -> UUID | None:
    """Convert a stored device_id string to UUID.

    Returns UUID if valid, None if None or empty.
    Raises LegacyDeviceIdError if non-empty and non-UUID.
    The exception is raised outside the except block to decouple __cause__ and __context__.
    """
    if raw is None or raw == "":
        return None

    parsed: UUID | None = None
    try:
        parsed = UUID(raw)
    except (ValueError, AttributeError):
        pass

    if parsed is None:
        raise LegacyDeviceIdError(error_code="ERR_LEGACY_DEVICE_ID")

    return parsed


def edges_for(t: TransactionIn) -> list[tuple[str, str, str, str, str]]:
    """Derive entity edges for transaction t: (src_type, src_id, dst_type, dst_id, edge_type)."""
    edges: list[tuple[str, str, str, str, str]] = []
    acc_id = str(t.account_id)

    if t.device_id is not None:
        edges.append(("account", acc_id, "device", str(t.device_id), "uses_device"))

    if t.ip_id is not None:
        edges.append(("account", acc_id, "ip", str(t.ip_id), "uses_ip"))

    if t.merchant_id is not None:
        edges.append(("account", acc_id, "merchant", str(t.merchant_id), "pays_merchant"))

    if t.counterparty_id is not None and t.channel == "transfer":
        edges.append(("account", acc_id, "account", str(t.counterparty_id), "transfers_to"))

    return edges


class Store(Protocol):
    """Protocol defining transaction persistence interface."""

    def store(self, t: TransactionIn) -> bool:
        """Persist transaction and entity edges. Returns True if newly inserted, False if duplicate."""
        ...

    def get(self, txn_id: UUID) -> TransactionIn | None:
        """Retrieve existing persisted transaction by ID."""
        ...

    def ping(self) -> bool:
        """Check whether the underlying datastore is healthy and reachable."""
        ...


_SCORER_TO_DB_DECISION = {
    "APPROVE": "allow",
    "REVIEW": "review",
    "DECLINE": "block",
}
_DB_TO_SCORER_DECISION = {
    "allow": "APPROVE",
    "allow_monitor": "APPROVE",
    "review": "REVIEW",
    "block": "DECLINE",
}


class PgStore:
    """PostgreSQL implementation of transaction and entity-edge persistence."""

    def __init__(self, engine: Engine | str):
        if isinstance(engine, str):
            self.engine = create_engine(engine, pool_pre_ping=True)
        else:
            self.engine = engine
        self._id_col, self._ts_col, self._has_m1_cols, self._has_raw_payload, self._has_dest_account = self._detect_columns()

    def _detect_columns(self) -> tuple[str, str, bool, bool, bool]:
        """Detect whether transactions table uses M2 guide columns or M1 schema columns."""
        try:
            inspector = inspect(self.engine)
            cols = {c["name"] for c in inspector.get_columns("transactions")}
        except Exception:
            cols = set()

        has_raw_payload = "raw_payload" in cols
        has_dest_account = "destination_account_id" in cols
        if "id" in cols:
            return "id", "ts", False, has_raw_payload, has_dest_account
        return "txn_id", "occurred_at", True, has_raw_payload, has_dest_account

    def ping(self) -> bool:
        """Execute simple probe query to verify database health."""
        try:
            with self.engine.connect() as conn:
                res = conn.execute(text("SELECT 1")).scalar()
                return res == 1
        except Exception:
            return False

    def get(self, txn_id: UUID) -> TransactionIn | None:
        """Retrieve existing persisted transaction by ID.

        Returns canonical TransactionIn if found, or None.
        Raises LegacyReconstructionError subclasses if stored data is incompatible with M2.
        """
        with self.engine.connect() as conn:
            return self._fetch_transaction(conn, txn_id)

    def _fetch_transaction(self, conn: Any, txn_id: UUID) -> TransactionIn | None:
        """Fetch and reconstruct canonical TransactionIn on an active database connection."""
        if not self._has_m1_cols:
            stmt = text("""
                SELECT id, ts, account_id, counterparty_id, merchant_id,
                       device_id, ip_id, amount, currency, channel
                FROM transactions
                WHERE id = :id;
            """)
            row = conn.execute(stmt, {"id": txn_id}).mappings().one_or_none()
            if row is None:
                return None
            occurred = row["ts"] if row["ts"].tzinfo else row["ts"].replace(tzinfo=timezone.utc)
            raw_currency = (row["currency"] or "").strip()
            if not re.fullmatch(r"^[A-Z]{3}$", raw_currency):
                raise LegacyTransactionError(field="currency", error_code="ERR_LEGACY_CURRENCY")
            stored_channel = row["channel"]
            if stored_channel not in _M2_CHANNELS:
                raise LegacyTransactionError(field="channel", error_code="ERR_LEGACY_CHANNEL")
            safe_device = _safe_device_uuid(str(row["device_id"]) if row["device_id"] else None)
            return TransactionIn(
                id=row["id"],
                ts=occurred,
                account_id=row["account_id"],
                counterparty_id=row["counterparty_id"],
                merchant_id=row["merchant_id"],
                device_id=safe_device,
                ip_id=row["ip_id"],
                amount=row["amount"],
                currency=raw_currency,
                channel=stored_channel,
            )

        if self._has_dest_account:
            stmt = text("""
                SELECT txn_id, occurred_at, account_id, destination_account_id, counterparty_id,
                       merchant_id, device_id, ip_id, amount, currency, channel
                FROM transactions
                WHERE txn_id = :id;
            """)
        else:
            stmt = text("""
                SELECT txn_id, occurred_at, account_id, counterparty_id,
                       device_id, amount, currency, channel
                FROM transactions
                WHERE txn_id = :id;
            """)

        row = conn.execute(stmt, {"id": txn_id}).mappings().one_or_none()
        if row is None:
            return None

        stored_channel = row["channel"]
        if stored_channel not in _M2_CHANNELS:
            raise LegacyTransactionError(field="channel", error_code="ERR_LEGACY_CHANNEL")

        safe_device = _safe_device_uuid(row["device_id"])
        occurred = row["occurred_at"]
        if occurred.tzinfo is None:
            occurred = occurred.replace(tzinfo=timezone.utc)

        raw_currency = (row["currency"] or "").strip()
        if not re.fullmatch(r"^[A-Z]{3}$", raw_currency):
            raise LegacyTransactionError(field="currency", error_code="ERR_LEGACY_CURRENCY")

        wire_counterparty = (
            row["destination_account_id"] if (self._has_dest_account and stored_channel == "transfer")
            else row["counterparty_id"]
        )
        return TransactionIn(
            id=row["txn_id"],
            ts=occurred,
            account_id=row["account_id"],
            counterparty_id=wire_counterparty,
            merchant_id=row["merchant_id"] if self._has_dest_account else None,
            device_id=safe_device,
            ip_id=row["ip_id"] if self._has_dest_account else None,
            amount=row["amount"],
            currency=raw_currency,
            channel=stored_channel,
        )

    def _build_insert_stmt_and_params(self, t: TransactionIn) -> tuple[Any, dict[str, Any]]:
        """Build the dialect-compatible transactions INSERT statement and parameters."""
        if t.channel == "transfer":
            dest_acc_id = t.counterparty_id
            m1_cp_id = None
        else:
            dest_acc_id = None
            m1_cp_id = t.counterparty_id

        if not self._has_m1_cols:
            stmt = text("""
                INSERT INTO transactions (
                    id, ts, account_id, counterparty_id, merchant_id,
                    device_id, ip_id, amount, currency, channel
                ) VALUES (
                    :id, :ts, :account_id, :counterparty_id, :merchant_id,
                    :device_id, :ip_id, :amount, :currency, :channel
                )
                ON CONFLICT (id) DO NOTHING
                RETURNING id;
            """)
            params: dict[str, Any] = {
                "id": t.id,
                "ts": t.ts,
                "account_id": t.account_id,
                "counterparty_id": t.counterparty_id,
                "merchant_id": t.merchant_id,
                "device_id": t.device_id,
                "ip_id": t.ip_id,
                "amount": t.amount,
                "currency": t.currency,
                "channel": t.channel,
            }
            return stmt, params

        if self._has_dest_account:
            stmt = text("""
                INSERT INTO transactions (
                    txn_id, occurred_at, account_id, destination_account_id, counterparty_id,
                    merchant_id, device_id, ip_id, amount, currency, channel, direction,
                    external_ref, raw_payload
                ) VALUES (
                    :id, :ts, :account_id, :dest_acc_id, :counterparty_id,
                    :merchant_id, :device_id, :ip_id, :amount, :currency, :channel, NULL,
                    :external_ref, CAST(:raw_payload AS jsonb)
                )
                ON CONFLICT (txn_id) DO NOTHING
                RETURNING txn_id;
            """)
            params = {
                "id": t.id,
                "ts": t.ts,
                "account_id": t.account_id,
                "dest_acc_id": dest_acc_id,
                "counterparty_id": m1_cp_id,
                "merchant_id": t.merchant_id,
                "device_id": str(t.device_id) if t.device_id else None,
                "ip_id": t.ip_id,
                "amount": t.amount,
                "currency": t.currency,
                "channel": t.channel,
                "external_ref": str(t.id),
                "raw_payload": t.model_dump_json(),
            }
            return stmt, params

        stmt = text("""
            INSERT INTO transactions (
                txn_id, occurred_at, account_id, counterparty_id,
                device_id, amount, currency, channel, direction, external_ref, raw_payload
            ) VALUES (
                :id, :ts, :account_id, :counterparty_id,
                :device_id, :amount, :currency, :channel, 'debit', :external_ref, CAST(:raw_payload AS jsonb)
            )
            ON CONFLICT (txn_id) DO NOTHING
            RETURNING txn_id;
        """)
        params = {
            "id": t.id,
            "ts": t.ts,
            "account_id": t.account_id,
            "counterparty_id": t.counterparty_id,
            "device_id": str(t.device_id) if t.device_id else None,
            "amount": t.amount,
            "currency": t.currency,
            "channel": t.channel,
            "external_ref": str(t.id),
            "raw_payload": t.model_dump_json(),
        }
        return stmt, params

    @staticmethod
    def _upsert_edges(conn: Any, t: TransactionIn, edge_list: list[tuple[str, str, str, str, str]]) -> None:
        """Upsert entity edges for a newly inserted transaction."""
        if not edge_list:
            return
        upsert_edge_stmt = text("""
            INSERT INTO entity_edges (
                src_type, src_id, dst_type, dst_id, edge_type,
                weight, first_seen_at, last_seen_at, properties
            ) VALUES (
                :src_type, :src_id, :dst_type, :dst_id, :edge_type,
                1.0, :ts, :ts, '{}'::jsonb
            )
            ON CONFLICT (src_type, src_id, dst_type, dst_id, edge_type)
            DO UPDATE SET
                weight = entity_edges.weight + 1.0,
                last_seen_at = GREATEST(entity_edges.last_seen_at, EXCLUDED.last_seen_at);
        """)
        for st, si, dt, di, et in edge_list:
            conn.execute(
                upsert_edge_stmt,
                {
                    "src_type": st,
                    "src_id": si,
                    "dst_type": dt,
                    "dst_id": di,
                    "edge_type": et,
                    "ts": t.ts,
                },
            )

    @staticmethod
    def _translate_integrity_error(exc: IntegrityError) -> None:
        """Translate known PostgreSQL SQLSTATE codes into domain exceptions or re-raise."""
        orig = getattr(exc, "orig", None)
        sqlstate = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
        diag = getattr(orig, "diag", None)
        constraint_name = getattr(diag, "constraint_name", None)

        if sqlstate == "23503":
            raise UnknownEntity("Foreign key constraint violated.") from exc

        if sqlstate == "23505" and constraint_name == "transactions_external_ref_key":
            raise DuplicateExternalRefError(error_code="ERR_EXTERNAL_REF_CONFLICT")

        raise exc

    def store(self, t: TransactionIn) -> bool:
        """Atomically insert transaction row and upsert entity edges in one DB transaction."""
        edge_list = edges_for(t)
        stmt, params = self._build_insert_stmt_and_params(t)

        try:
            with self.engine.begin() as conn:
                res = conn.execute(stmt, params).scalar_one_or_none()
                inserted = res is not None
                if inserted:
                    self._upsert_edges(conn, t, edge_list)
                return inserted
        except IntegrityError as exc:
            self._translate_integrity_error(exc)
            raise  # unreachable; satisfies type checker

    def admit_event(self, t: TransactionIn) -> AdmissionResult:
        """Execute ADR-0006 Phase 2 atomic admission, deduplication, currency check, and sequencing.

        1. Validate exact-cent amount_minor via D.amount_minor(t.amount).
        2. Validate account_id existence and immutable single-currency (e=2) in accounts.
        3. Serialize per account via account_behavioral_state INSERT ON CONFLICT + SELECT FOR UPDATE.
        4. Insert transactions (ON CONFLICT DO NOTHING) and entity_edges; on duplicate txn_id,
           return existing ledger sequence without incrementing next_admission_seq.
        5. On new admission, atomically increment next_admission_seq (+1) and insert
           behavioral_projection_ledger row in the same PostgreSQL transaction.
        """
        amount_minor = D.amount_minor(t.amount)
        edge_list = edges_for(t)
        stmt, params = self._build_insert_stmt_and_params(t)

        try:
            with self.engine.begin() as conn:
                acct_currency = conn.execute(
                    text("SELECT currency FROM accounts WHERE account_id = :account_id;"),
                    {"account_id": t.account_id},
                ).scalar_one_or_none()
                if acct_currency is None:
                    raise UnknownEntity("Unknown account_id.")

                normalized_acct_currency = acct_currency.strip()
                if normalized_acct_currency != t.currency:
                    raise CurrencyMismatchError(expected=normalized_acct_currency, got=t.currency)

                conn.execute(
                    text(
                        "INSERT INTO account_behavioral_state (account_id) "
                        "VALUES (:account_id) ON CONFLICT (account_id) DO NOTHING;"
                    ),
                    {"account_id": t.account_id},
                )
                conn.execute(
                    text(
                        "SELECT account_id FROM account_behavioral_state "
                        "WHERE account_id = :account_id FOR UPDATE;"
                    ),
                    {"account_id": t.account_id},
                ).one()

                res = conn.execute(stmt, params).scalar_one_or_none()
                inserted = res is not None

                if not inserted:
                    existing_txn = self._fetch_transaction(conn, t.id)
                    if existing_txn is None:
                        raise RuntimeError("Transaction conflict detected but durable record could not be retrieved")
                    if existing_txn.account_id != t.account_id:
                        raise DuplicateTransactionConflictError(
                            "Transaction ID already exists for a different account"
                        )
                    if not compare_canonical_fields(existing_txn, t):
                        raise DuplicateTransactionConflictError(
                            "Transaction ID already exists with conflicting payload"
                        )

                    existing_ledger = conn.execute(
                        text(
                            "SELECT account_id, admission_seq, amount_minor, projection_status "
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
                        return AdmissionResult(
                            inserted=False,
                            txn_id=existing_txn.id,
                            account_id=existing_txn.account_id,
                            admission_seq=int(existing_ledger["admission_seq"]),
                            amount_minor=int(existing_ledger["amount_minor"]),
                            projection_status=str(existing_ledger["projection_status"]),
                        )

                    return AdmissionResult(
                        inserted=False,
                        txn_id=existing_txn.id,
                        account_id=existing_txn.account_id,
                        admission_seq=None,
                        amount_minor=D.amount_minor(existing_txn.amount),
                        projection_status="LEGACY",
                    )

                self._upsert_edges(conn, t, edge_list)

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

                conn.execute(
                    text(
                        "INSERT INTO behavioral_projection_ledger ("
                        "    txn_id, account_id, occurred_at, admission_seq, amount_minor, projection_status"
                        ") VALUES ("
                        "    :txn_id, :account_id, :occurred_at, :admission_seq, :amount_minor, 'DEFERRED_ASSIGNMENT'"
                        ");"
                    ),
                    {
                        "txn_id": t.id,
                        "account_id": t.account_id,
                        "occurred_at": t.ts,
                        "admission_seq": seq,
                        "amount_minor": amount_minor,
                    },
                )

                return AdmissionResult(
                    inserted=True,
                    txn_id=t.id,
                    account_id=t.account_id,
                    admission_seq=seq,
                    amount_minor=amount_minor,
                    projection_status="DEFERRED_ASSIGNMENT",
                )
        except IntegrityError as exc:
            self._translate_integrity_error(exc)
            raise  # unreachable; satisfies type checker

    def get_risk_decision(
        self,
        txn_id: UUID,
        *,
        account_id: UUID | None = None,
    ) -> str | None:
        """Return durable scoring decision from risk_assessments if scored; None if pending."""
        with self.engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT r.decision, t.account_id "
                    "FROM risk_assessments r "
                    "JOIN transactions t ON t.txn_id = r.txn_id "
                    "WHERE r.txn_id = :txn_id;"
                ),
                {"txn_id": txn_id},
            ).mappings().one_or_none()
        if row is None:
            return None
        if account_id is not None and row["account_id"] != account_id:
            raise DuplicateTransactionConflictError(
                f"Transaction ID {txn_id} already exists for a different account"
            )
        db_dec = str(row["decision"])
        if db_dec not in _DB_TO_SCORER_DECISION:
            raise RuntimeError(f"Unsupported persisted risk_assessments.decision: {db_dec!r}")
        return _DB_TO_SCORER_DECISION[db_dec]

    def save_risk_assessment(
        self,
        *,
        txn_id: UUID,
        account_id: UUID,
        decision: str,
        champion_score: float,
        rule_hits_count: int,
        rule_forced_decline: bool,
        scorer_version: str,
    ) -> str:
        """Persist scoring decision idempotently in risk_assessments; concurrent retries resolve to one winner."""
        if decision not in _SCORER_TO_DB_DECISION:
            raise ValueError(f"Unsupported scorer decision: {decision!r}")
        db_decision = _SCORER_TO_DB_DECISION[decision]
        if decision == "DECLINE":
            risk_band = "critical" if rule_forced_decline else "high"
        elif decision == "REVIEW":
            risk_band = "medium"
        else:
            risk_band = "low"
        blended_score = max(0, min(100, int(round(float(champion_score) * 100.0))))

        with self.engine.begin() as conn:
            acct_row = conn.execute(
                text("SELECT account_id FROM transactions WHERE txn_id = :txn_id;"),
                {"txn_id": txn_id},
            ).scalar_one_or_none()
            if acct_row is None:
                raise UnknownEntity(f"Cannot persist risk assessment for unknown txn_id {txn_id}")
            if acct_row != account_id:
                raise DuplicateTransactionConflictError(
                    f"Transaction ID {txn_id} already exists for a different account"
                )

            inserted_dec = conn.execute(
                text(
                    "INSERT INTO risk_assessments ("
                    "    txn_id, rule_score, model_score, blended_score, risk_band, decision, scored_at, scorer_version"
                    ") VALUES ("
                    "    :txn_id, :rule_score, :model_score, :blended_score, :risk_band, :decision, NOW(), :scorer_version"
                    ") "
                    "ON CONFLICT (txn_id) DO NOTHING "
                    "RETURNING decision;"
                ),
                {
                    "txn_id": txn_id,
                    "rule_score": int(rule_hits_count),
                    "model_score": float(champion_score),
                    "blended_score": blended_score,
                    "risk_band": risk_band,
                    "decision": db_decision,
                    "scorer_version": str(scorer_version),
                },
            ).scalar_one_or_none()
            if inserted_dec is not None:
                return _DB_TO_SCORER_DECISION[str(inserted_dec)]

            existing_dec = conn.execute(
                text("SELECT decision FROM risk_assessments WHERE txn_id = :txn_id;"),
                {"txn_id": txn_id},
            ).scalar_one()
            return _DB_TO_SCORER_DECISION[str(existing_dec)]


class MemoryStore:
    """In-memory test double for transaction and entity-edge persistence."""

    def __init__(
        self,
        known_accounts: Sequence[UUID | str] | None = None,
        account_currencies: dict[str, str] | None = None,
    ):
        self.known_accounts: set[str] = (
            {str(a) for a in known_accounts} if known_accounts is not None else set()
        )
        self.account_currencies: dict[str, str] = (
            {str(k): v for k, v in account_currencies.items()} if account_currencies else {}
        )
        self.transactions: dict[UUID, TransactionIn] = {}
        self.edges: dict[tuple[str, str, str, str, str], float] = {}
        self.edge_timestamps: dict[tuple[str, str, str, str, str], tuple[datetime, datetime]] = {}
        self.admission_seqs: dict[str, int] = {}
        self.ledger: dict[UUID, AdmissionResult] = {}
        self.risk_decisions: dict[UUID, str] = {}
        self._risk_lock = __import__("threading").Lock()
        self._healthy: bool = True

    def admit_event(self, t: TransactionIn) -> AdmissionResult:
        """In-memory Phase 2 admission double matching PgStore.admit_event."""
        amount_minor = D.amount_minor(t.amount)
        acct_key = str(t.account_id)
        if acct_key in self.account_currencies and self.account_currencies[acct_key] != t.currency:
            raise CurrencyMismatchError(expected=self.account_currencies[acct_key], got=t.currency)

        inserted = self.store(t)
        if not inserted:
            existing_txn = self.transactions.get(t.id)
            if existing_txn is None:
                raise RuntimeError("Transaction conflict detected but durable record could not be retrieved")
            if existing_txn.account_id != t.account_id:
                raise DuplicateTransactionConflictError(
                    "Transaction ID already exists for a different account"
                )
            if not compare_canonical_fields(existing_txn, t):
                raise DuplicateTransactionConflictError(
                    "Transaction ID already exists with conflicting payload"
                )

            existing_ledger = self.ledger.get(t.id)
            if existing_ledger is not None:
                return AdmissionResult(
                    inserted=False,
                    txn_id=existing_txn.id,
                    account_id=existing_txn.account_id,
                    admission_seq=existing_ledger.admission_seq,
                    amount_minor=existing_ledger.amount_minor,
                    projection_status=existing_ledger.projection_status,
                )

            return AdmissionResult(
                inserted=False,
                txn_id=existing_txn.id,
                account_id=existing_txn.account_id,
                admission_seq=None,
                amount_minor=D.amount_minor(existing_txn.amount),
                projection_status="LEGACY",
            )

        seq = self.admission_seqs.get(acct_key, 0) + 1
        self.admission_seqs[acct_key] = seq
        res = AdmissionResult(
            inserted=True,
            txn_id=t.id,
            account_id=t.account_id,
            admission_seq=seq,
            amount_minor=amount_minor,
            projection_status="DEFERRED_ASSIGNMENT",
        )
        self.ledger[t.id] = res
        return res

    def set_healthy(self, healthy: bool) -> None:
        """Control simulated health for readiness testing."""
        self._healthy = healthy

    def ping(self) -> bool:
        """Simulated readiness check."""
        return self._healthy

    def get(self, txn_id: UUID) -> TransactionIn | None:
        """Retrieve existing persisted transaction by ID."""
        return self.transactions.get(txn_id)

    def store(self, t: TransactionIn) -> bool:
        """Persist transaction and entity edges in memory.

        Raises UnknownEntity if account_id or counterparty_id is not in known_accounts.
        """
        # Validate known entities if known_accounts was configured
        if self.known_accounts:
            if str(t.account_id) not in self.known_accounts:
                raise UnknownEntity(f"Unknown account: {t.account_id}")
            if t.counterparty_id and str(t.counterparty_id) not in self.known_accounts:
                raise UnknownEntity(f"Unknown counterparty: {t.counterparty_id}")

        if t.id in self.transactions:
            return False

        # Mark transaction inserted
        self.transactions[t.id] = t

        # Upsert entity edges only on initial insert
        for edge in edges_for(t):
            if edge in self.edges:
                self.edges[edge] += 1.0
                first_seen, _ = self.edge_timestamps[edge]
                self.edge_timestamps[edge] = (first_seen, t.ts)
            else:
                self.edges[edge] = 1.0
                self.edge_timestamps[edge] = (t.ts, t.ts)

        return True

    def get_risk_decision(
        self,
        txn_id: UUID,
        *,
        account_id: UUID | None = None,
    ) -> str | None:
        with self._risk_lock:
            existing_txn = self.transactions.get(txn_id)
            if existing_txn is not None and account_id is not None and existing_txn.account_id != account_id:
                raise DuplicateTransactionConflictError(
                    f"Transaction ID {txn_id} already exists for a different account"
                )
            return self.risk_decisions.get(txn_id)

    def save_risk_assessment(
        self,
        *,
        txn_id: UUID,
        account_id: UUID,
        decision: str,
        champion_score: float,
        rule_hits_count: int,
        rule_forced_decline: bool,
        scorer_version: str,
    ) -> str:
        with self._risk_lock:
            existing_txn = self.transactions.get(txn_id)
            if existing_txn is None:
                raise UnknownEntity(f"Cannot persist risk assessment for unknown txn_id {txn_id}")
            if existing_txn.account_id != account_id:
                raise DuplicateTransactionConflictError(
                    f"Transaction ID {txn_id} already exists for a different account"
                )
            return self.risk_decisions.setdefault(txn_id, decision)
