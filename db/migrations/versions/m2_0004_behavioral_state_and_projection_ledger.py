"""M3/M2 Durable Behavioral State, Commit Groups & Projection Ledger (ADR-0006)

Revision ID: m2_0004
Revises: m2_0003
Create Date: 2026-12-01 08:58:00

Implements the PostgreSQL foundation specified in ADR-0006 Section 8.2:
- account_behavioral_state
- behavioral_commit_groups (with partial unique indexes uq_bcg_one_open_per_acct,
  uq_bcg_one_sealing_per_acct)
- behavioral_projection_ledger (with idx_bpl_acct_deferred)
- Database triggers enforcing:
  1. Mutually exclusive (OPEN, SEALING) per-account invariant & immutable
     expected_member_count / COMMITTED status
  2. Ledger group-join (OPEN only), immutable non-null group_id, terminal
     status immutability, and COMMITTED group consistency
  3. DEFERRABLE INITIALLY DEFERRED member-count verification at COMMIT
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'm2_0004'
down_revision: Union[str, None] = 'm2_0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. account_behavioral_state
    op.create_table(
        'account_behavioral_state',
        sa.Column('account_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('fencing_generation', sa.BigInteger(), server_default=sa.text('0'), nullable=False),
        sa.Column('next_admission_seq', sa.BigInteger(), server_default=sa.text('0'), nullable=False),
        sa.Column('committed_ts', sa.DateTime(timezone=True), nullable=True),
        sa.Column('checkpoint_seq', sa.BigInteger(), server_default=sa.text('0'), nullable=False),
        sa.Column('last_group_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('w_count', sa.BigInteger(), server_default=sa.text('0'), nullable=False),
        sa.Column('w_mean_minor', sa.Float(precision=53), server_default=sa.text('0.0'), nullable=False),
        sa.Column('w_m2_minor', sa.Float(precision=53), server_default=sa.text('0.0'), nullable=False),
        sa.Column('max_amt_minor', sa.BigInteger(), server_default=sa.text('0'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('NOW()'), nullable=False),
        sa.ForeignKeyConstraint(['account_id'], ['accounts.account_id'], name='fk_abs_account_id'),
        sa.PrimaryKeyConstraint('account_id', name='pk_account_behavioral_state'),
    )

    # 2. behavioral_commit_groups
    op.create_table(
        'behavioral_commit_groups',
        sa.Column('group_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('account_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('group_ts', sa.DateTime(timezone=True), nullable=False),
        sa.Column('checkpoint_seq', sa.BigInteger(), nullable=True),
        sa.Column('expected_member_count', sa.Integer(), nullable=True),
        sa.Column('group_status', sa.String(length=16), nullable=False),
        sa.Column('committed_at', sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(['account_id'], ['accounts.account_id'], name='fk_bcg_account_id'),
        sa.PrimaryKeyConstraint('group_id', name='pk_behavioral_commit_groups'),
        sa.UniqueConstraint('group_id', 'account_id', name='uq_bcg_group_account'),
        sa.UniqueConstraint('account_id', 'group_ts', name='uq_bcg_account_group_ts'),
        sa.UniqueConstraint('account_id', 'checkpoint_seq', name='uq_bcg_account_checkpoint_seq'),
        sa.CheckConstraint(
            "group_status IN ('OPEN', 'SEALING', 'COMMITTED')",
            name='ck_bcg_group_status',
        ),
        sa.CheckConstraint(
            "(group_status = 'OPEN' AND expected_member_count IS NULL) "
            "OR (group_status IN ('SEALING', 'COMMITTED') "
            "AND expected_member_count IS NOT NULL AND expected_member_count >= 1)",
            name='ck_bcg_expected_member_count',
        ),
        sa.CheckConstraint(
            "group_status != 'COMMITTED' "
            "OR (checkpoint_seq IS NOT NULL AND checkpoint_seq > 0 AND committed_at IS NOT NULL)",
            name='ck_bcg_committed_fields',
        ),
    )

    op.create_index(
        'uq_bcg_one_open_per_acct',
        'behavioral_commit_groups',
        ['account_id'],
        unique=True,
        postgresql_where=sa.text("group_status = 'OPEN'"),
    )
    op.create_index(
        'uq_bcg_one_sealing_per_acct',
        'behavioral_commit_groups',
        ['account_id'],
        unique=True,
        postgresql_where=sa.text("group_status = 'SEALING'"),
    )

    # 3. behavioral_projection_ledger
    op.create_table(
        'behavioral_projection_ledger',
        sa.Column('txn_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('account_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('occurred_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('admission_seq', sa.BigInteger(), nullable=False),
        sa.Column('amount_minor', sa.BigInteger(), nullable=False),
        sa.Column(
            'projection_status',
            sa.String(length=32),
            server_default=sa.text("'DEFERRED_ASSIGNMENT'"),
            nullable=False,
        ),
        sa.Column('group_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('checkpoint_seq', sa.BigInteger(), nullable=True),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('NOW()'), nullable=False),
        sa.ForeignKeyConstraint(['txn_id'], ['transactions.txn_id'], name='fk_bpl_txn_id', ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['account_id'], ['accounts.account_id'], name='fk_bpl_account_id'),
        sa.ForeignKeyConstraint(
            ['group_id', 'account_id'],
            ['behavioral_commit_groups.group_id', 'behavioral_commit_groups.account_id'],
            name='fk_bpl_group_account',
            ondelete='RESTRICT',
        ),
        sa.PrimaryKeyConstraint('txn_id', name='pk_behavioral_projection_ledger'),
        sa.UniqueConstraint('account_id', 'admission_seq', name='uq_bpl_account_admission_seq'),
        sa.CheckConstraint(
            "projection_status IN ('DEFERRED_ASSIGNMENT', 'PENDING_PROJECTION', "
            "'STAGED_PENDING', 'COMMITTED', 'SKIPPED_LATE', 'RECONCILIATION_FAILED')",
            name='ck_bpl_projection_status',
        ),
        sa.CheckConstraint(
            "(projection_status IN ('DEFERRED_ASSIGNMENT', 'SKIPPED_LATE') AND group_id IS NULL) "
            "OR (projection_status IN ('PENDING_PROJECTION', 'STAGED_PENDING', 'COMMITTED') "
            "AND group_id IS NOT NULL) "
            "OR (projection_status = 'RECONCILIATION_FAILED')",
            name='ck_bpl_status_group_id',
        ),
        sa.CheckConstraint(
            "projection_status != 'COMMITTED' OR checkpoint_seq IS NOT NULL",
            name='ck_bpl_committed_checkpoint_seq',
        ),
    )

    op.create_index(
        'idx_bpl_acct_deferred',
        'behavioral_projection_ledger',
        ['account_id', sa.text('occurred_at ASC'), sa.text('admission_seq ASC'), sa.text('txn_id ASC')],
        unique=False,
        postgresql_where=sa.text("projection_status = 'DEFERRED_ASSIGNMENT'"),
    )
    op.create_index(
        'idx_bpl_group_id',
        'behavioral_projection_ledger',
        ['group_id'],
        unique=False,
        postgresql_where=sa.text("group_id IS NOT NULL"),
    )

    # 4. Concurrency-safe trigger functions & triggers
    op.execute("""
        CREATE OR REPLACE FUNCTION fn_bcg_enforce_invariants()
        RETURNS TRIGGER
        LANGUAGE plpgsql
        AS $$
        BEGIN
            -- Serialize group lifecycle mutations per account even under READ COMMITTED
            PERFORM 1
            FROM account_behavioral_state
            WHERE account_id = NEW.account_id
            FOR UPDATE;

            PERFORM pg_advisory_xact_lock(hashtext('bcg:' || NEW.account_id::text));

            IF TG_OP = 'UPDATE' THEN
                IF OLD.group_status = 'COMMITTED' AND NEW.group_status IS DISTINCT FROM 'COMMITTED' THEN
                    RAISE EXCEPTION 'Cannot revert COMMITTED behavioral_commit_groups row %', OLD.group_id;
                END IF;

                IF OLD.group_status = 'OPEN' AND NEW.group_status = 'COMMITTED' THEN
                    RAISE EXCEPTION 'behavioral_commit_groups row % must transition OPEN -> SEALING -> COMMITTED', OLD.group_id;
                END IF;

                IF OLD.group_status = 'SEALING' AND NEW.group_status = 'OPEN' THEN
                    RAISE EXCEPTION 'Cannot revert SEALING behavioral_commit_groups row % to OPEN', OLD.group_id;
                END IF;

                IF OLD.expected_member_count IS NOT NULL
                   AND NEW.expected_member_count IS DISTINCT FROM OLD.expected_member_count THEN
                    RAISE EXCEPTION 'Cannot mutate expected_member_count once set for group %', OLD.group_id;
                END IF;
            END IF;

            IF NEW.group_status = 'OPEN' THEN
                IF EXISTS (
                    SELECT 1
                    FROM behavioral_commit_groups
                    WHERE account_id = NEW.account_id
                      AND group_status = 'SEALING'
                      AND group_id <> NEW.group_id
                ) THEN
                    RAISE EXCEPTION 'Cannot create or open group % while a SEALING group exists for account %',
                        NEW.group_id, NEW.account_id;
                END IF;
            END IF;

            IF NEW.group_status = 'SEALING' THEN
                IF EXISTS (
                    SELECT 1
                    FROM behavioral_commit_groups
                    WHERE account_id = NEW.account_id
                      AND group_status = 'OPEN'
                      AND group_id <> NEW.group_id
                ) THEN
                    RAISE EXCEPTION 'Cannot create SEALING group % while an OPEN group exists for account %',
                        NEW.group_id, NEW.account_id;
                END IF;
            END IF;

            RETURN NEW;
        END;
        $$;

        CREATE TRIGGER trg_bcg_enforce_invariants
        BEFORE INSERT OR UPDATE ON behavioral_commit_groups
        FOR EACH ROW
        EXECUTE FUNCTION fn_bcg_enforce_invariants();
    """)

    op.execute("""
        CREATE OR REPLACE FUNCTION fn_bpl_enforce_lifecycle()
        RETURNS TRIGGER
        LANGUAGE plpgsql
        AS $$
        DECLARE
            v_group_status VARCHAR(16);
        BEGIN
            IF TG_OP = 'UPDATE' THEN
                IF OLD.projection_status IN ('COMMITTED', 'SKIPPED_LATE', 'RECONCILIATION_FAILED')
                   AND NEW.projection_status IS DISTINCT FROM OLD.projection_status THEN
                    RAISE EXCEPTION 'Terminal projection_status % cannot transition to % for txn %',
                        OLD.projection_status, NEW.projection_status, OLD.txn_id;
                END IF;

                IF OLD.group_id IS NOT NULL AND NEW.group_id IS DISTINCT FROM OLD.group_id THEN
                    RAISE EXCEPTION 'Cannot change non-null group_id on behavioral_projection_ledger for txn %',
                        OLD.txn_id;
                END IF;

                IF OLD.projection_status = 'DEFERRED_ASSIGNMENT' AND NEW.projection_status = 'COMMITTED' THEN
                    RAISE EXCEPTION 'DEFERRED_ASSIGNMENT txn % cannot transition directly to COMMITTED',
                        OLD.txn_id;
                END IF;
            ELSE
                IF NEW.projection_status = 'COMMITTED' THEN
                    RAISE EXCEPTION 'Cannot insert txn % directly as COMMITTED', NEW.txn_id;
                END IF;
            END IF;

            IF NEW.group_id IS NOT NULL AND (TG_OP = 'INSERT' OR NEW.group_id IS DISTINCT FROM OLD.group_id) THEN
                SELECT group_status INTO v_group_status
                FROM behavioral_commit_groups
                WHERE group_id = NEW.group_id;

                IF v_group_status IS DISTINCT FROM 'OPEN' THEN
                    RAISE EXCEPTION 'Txn % can only join an OPEN group (group % is %)',
                        NEW.txn_id, NEW.group_id, COALESCE(v_group_status, 'MISSING');
                END IF;
            END IF;

            IF NEW.projection_status = 'COMMITTED' THEN
                SELECT group_status INTO v_group_status
                FROM behavioral_commit_groups
                WHERE group_id = NEW.group_id;

                IF v_group_status IS DISTINCT FROM 'COMMITTED' THEN
                    RAISE EXCEPTION 'Cannot mark txn % COMMITTED while group % is %',
                        NEW.txn_id, NEW.group_id, COALESCE(v_group_status, 'MISSING');
                END IF;
            END IF;

            RETURN NEW;
        END;
        $$;

        CREATE TRIGGER trg_bpl_enforce_lifecycle
        BEFORE INSERT OR UPDATE ON behavioral_projection_ledger
        FOR EACH ROW
        EXECUTE FUNCTION fn_bpl_enforce_lifecycle();
    """)

    op.execute("""
        CREATE OR REPLACE FUNCTION fn_bcg_verify_member_count()
        RETURNS TRIGGER
        LANGUAGE plpgsql
        AS $$
        DECLARE
            v_actual_count BIGINT;
        BEGIN
            IF NEW.group_status IN ('SEALING', 'COMMITTED') THEN
                SELECT COUNT(*) INTO v_actual_count
                FROM behavioral_projection_ledger
                WHERE group_id = NEW.group_id;

                IF v_actual_count <> NEW.expected_member_count THEN
                    RAISE EXCEPTION 'Member count mismatch for group % (%): expected %, actual %',
                        NEW.group_id, NEW.group_status, NEW.expected_member_count, v_actual_count;
                END IF;
            END IF;

            RETURN NULL;
        END;
        $$;

        CREATE CONSTRAINT TRIGGER trg_bcg_verify_member_count
        AFTER INSERT OR UPDATE ON behavioral_commit_groups
        DEFERRABLE INITIALLY DEFERRED
        FOR EACH ROW
        EXECUTE FUNCTION fn_bcg_verify_member_count();
    """)


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_bcg_verify_member_count ON behavioral_commit_groups;")
    op.execute("DROP FUNCTION IF EXISTS fn_bcg_verify_member_count();")

    op.execute("DROP TRIGGER IF EXISTS trg_bpl_enforce_lifecycle ON behavioral_projection_ledger;")
    op.execute("DROP FUNCTION IF EXISTS fn_bpl_enforce_lifecycle();")

    op.execute("DROP TRIGGER IF EXISTS trg_bcg_enforce_invariants ON behavioral_commit_groups;")
    op.execute("DROP FUNCTION IF EXISTS fn_bcg_enforce_invariants();")

    op.drop_index('idx_bpl_group_id', table_name='behavioral_projection_ledger')
    op.drop_index('idx_bpl_acct_deferred', table_name='behavioral_projection_ledger')
    op.drop_table('behavioral_projection_ledger')

    op.drop_index('uq_bcg_one_sealing_per_acct', table_name='behavioral_commit_groups')
    op.drop_index('uq_bcg_one_open_per_acct', table_name='behavioral_commit_groups')
    op.drop_table('behavioral_commit_groups')

    op.drop_table('account_behavioral_state')
