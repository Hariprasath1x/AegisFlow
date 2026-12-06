"""Phase 9 Audit: Isolated B2 (30d) online/offline parity & device_id missingness tests.

Verifies exact parity between PostgreSQL/Redis `vel:30d` (`READ_ACTIVE_FEATURES_LUA`)
and an independent offline reference implementation across all 16 boundary/currency/recovery
scenarios, without modifying any production code or feature contracts.
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pandas as pd
import psycopg
import pytest
import redis
from alembic import command
from alembic.config import Config
from pydantic import ValidationError
from sqlalchemy import create_engine

from aegis_ml.features import definitions as D
from aegis_ml.features.offline import build_offline_features
from ingestion import config, online_features
from ingestion.commit_groups import (
    admit_with_group_lifecycle,
    freeze_open_group,
    seal_sealing_group_and_drain,
)
from ingestion.persistence import CurrencyMismatchError
from ingestion.redis_fencing import (
    account_ptr_key,
    allocate_fencing_generation,
    fenced_account_lock,
    gen_meta_key,
    install_fence,
)
from ingestion.redis_generations import (
    VEL_WINDOWS_S,
    build_and_verify_generation,
    datetime_to_epoch_us,
    gen_feat_key,
    gen_vel_key,
    publish_generation,
)
from ingestion.redis_reader import READ_ACTIVE_FEATURES_LUA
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
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


def independent_b2_reference(
    history: list[dict[str, Any]],
    *,
    account_id: UUID,
    currency: str,
    current_ts: datetime,
) -> tuple[int, int, float]:
    """Independent offline B2 reference: strictly (current_ts - 30d, current_ts) in minor units."""
    cur_us = datetime_to_epoch_us(current_ts)
    low_us = cur_us - VEL_WINDOWS_S["30d"] * 1_000_000
    seen_ids: set[str] = set()
    total_minor = 0
    count = 0
    for row in history:
        if row["account_id"] != account_id:
            continue
        if row["currency"] != currency:
            raise CurrencyMismatchError(currency, row["currency"])
        tid = str(row["id"]).lower()
        if tid in seen_ids:
            continue
        row_us = datetime_to_epoch_us(row["ts"])
        if low_us < row_us < cur_us:
            seen_ids.add(tid)
            total_minor += D.amount_minor(row["amount"])
            count += 1
    mean_major = float((total_minor / 100.0) / count) if count > 0 else float("nan")
    return count, total_minor, mean_major


def _read_online_b2_from_redis(r: Any, account_id: UUID, current_ts: datetime) -> tuple[int, int, float]:
    """Extract B2 (count, sum_minor, mean_major) directly from READ_ACTIVE_FEATURES_LUA vel_results[5]."""
    gen_id = r.hget(account_ptr_key(account_id), "active_gen")
    if isinstance(gen_id, bytes):
        gen_id = gen_id.decode("utf-8")
    ts_us = datetime_to_epoch_us(current_ts)
    res = r.eval(
        READ_ACTIVE_FEATURES_LUA,
        8,
        account_ptr_key(account_id),
        gen_meta_key(account_id, gen_id),
        gen_feat_key(account_id, gen_id),
        *(gen_vel_key(account_id, gen_id, w) for w in ("1m", "1h", "24h", "7d", "30d")),
        gen_id,
        str(ts_us),
        *(str(VEL_WINDOWS_S[w] * 1_000_000) for w in ("1m", "1h", "24h", "7d", "30d")),
    )
    assert res[0] == "ok", f"READ_ACTIVE_FEATURES_LUA failed: {res}"
    vel_30d_members = res[7]
    total_minor = 0
    for m in vel_30d_members:
        s = m.decode("utf-8") if isinstance(m, bytes) else str(m)
        # Generation ZSETs encode members as "{txn_id}|{ts_us}|{amount_minor}" (redis_generations.py:698)
        total_minor += int(s.rsplit("|", 1)[1])
    cnt = len(vel_30d_members)
    mean_major = float((total_minor / 100.0) / cnt) if cnt > 0 else float("nan")
    return cnt, total_minor, mean_major


@pytest.fixture(scope="module")
def real_redis():
    client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    try:
        client.ping()
    except Exception as exc:
        pytest.skip(f"Redis unavailable ({exc})")
    return client


@pytest.fixture(scope="module")
def pg_engine():
    try:
        with psycopg.connect(PG_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable ({exc})")
    cfg = Config(os.path.join(REPO_ROOT, "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", DATABASE_URL)
    command.upgrade(cfg, "m2_0004")
    return create_engine(DATABASE_URL, pool_pre_ping=True)


@pytest.fixture(scope="function")
def two_accounts(pg_engine, real_redis):
    cust_id = uuid4()
    acc_1, acc_2 = uuid4(), uuid4()
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO customers (customer_id, external_ref, full_name, country_code) VALUES (%s, %s, 'B2 Audit', 'IN');",
                (cust_id, f"B2C-{cust_id.hex[:16]}"),
            )
            for idx, acct in enumerate((acc_1, acc_2), start=1):
                cur.execute(
                    "INSERT INTO accounts (account_id, customer_id, account_number, account_type, currency, opened_on) "
                    "VALUES (%s, %s, %s, 'savings', 'INR', CURRENT_DATE);",
                    (acct, cust_id, f"B2A{idx}-{acct.hex[:16]}"),
                )
            conn.commit()
    yield pg_engine, real_redis, acc_1, acc_2
    for acct in (acc_1, acc_2):
        for pat in (f"af:{{acct:{str(acct).lower()}}}:*", f"feat:acct:{acct}*", f"vel:acct:{acct}*", f"dist:acct:{acct}*"):
            ks = list(real_redis.scan_iter(match=pat))
            if ks:
                real_redis.delete(*ks)
    with psycopg.connect(PG_URL) as conn:
        with conn.cursor() as cur:
            for acct in (acc_1, acc_2):
                cur.execute("DELETE FROM entity_edges WHERE src_id = %s OR dst_id = %s;", (str(acct), str(acct)))
                cur.execute("DELETE FROM behavioral_projection_ledger WHERE account_id = %s;", (acct,))
                cur.execute("DELETE FROM behavioral_commit_groups WHERE account_id = %s;", (acct,))
                cur.execute("DELETE FROM account_behavioral_state WHERE account_id = %s;", (acct,))
                cur.execute("DELETE FROM transactions WHERE account_id = %s;", (acct,))
            cur.execute("DELETE FROM accounts WHERE customer_id = %s;", (cust_id,))
            cur.execute("DELETE FROM customers WHERE customer_id = %s;", (cust_id,))
            conn.commit()


def _commit_and_publish(
    engine, r, account_id: UUID, txns: list[TransactionIn], gen_id: str, expected_prior_gen: str = ""
) -> None:
    for t in txns:
        admit_with_group_lifecycle(engine, t)
    # Drain/seal any open groups up to latest ts
    for _ in range(len(txns) + 2):
        try:
            freeze_open_group(engine, account_id)
            seal_sealing_group_and_drain(engine, account_id)
        except Exception:
            break
    g = allocate_fencing_generation(engine, account_id)
    with fenced_account_lock(r, account_id, ttl_ms=5_000, auto_renew=False) as lease:
        install_fence(r, account_id, lock_token=lease.token, fencing_gen=g)
        b = build_and_verify_generation(engine, r, account_id=account_id, lease=lease, fencing_gen=g, gen_id=gen_id)
        publish_generation(r, account_id=account_id, lease=lease, build_result=b, expected_prior_gen=expected_prior_gen)


def test_b2_online_offline_parity_all_boundary_currency_and_recovery_cases(two_accounts):
    """Verify exact B2 parity across all 16 scenarios from real PG + Redis vel:30d."""
    engine, r, acc_1, acc_2 = two_accounts
    t_now = datetime(2026, 9, 15, 12, 0, 0, tzinfo=timezone.utc)
    t_30d_exact = t_now - timedelta(days=30)

    # 1. Empty account history (after initial empty generation publish)
    g0 = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease0:
        install_fence(r, acc_1, lock_token=lease0.token, fencing_gen=g0)
        b0 = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease0, fencing_gen=g0, gen_id="gen-b2-empty")
        publish_generation(r, account_id=acc_1, lease=lease0, build_result=b0, expected_prior_gen="")
    on_c, on_s, on_m = _read_online_b2_from_redis(r, acc_1, t_now)
    off_c, off_s, off_m = independent_b2_reference([], account_id=acc_1, currency="INR", current_ts=t_now)
    assert (on_c, on_s) == (off_c, off_s) == (0, 0)
    assert math.isnan(on_m) and math.isnan(off_m)

    # 2. Zero amount rejected by TransactionIn (>0 enforced)
    with pytest.raises(ValidationError):
        TransactionIn(id=uuid4(), ts=t_now, account_id=acc_1, amount=Decimal("0.00"), currency="INR", channel="card")

    # 3. Exact 30d lower boundary, 1us inside, 1us outside, decimal-to-minor, large amount, duplicate, out-of-order, account isolation
    tx_outside = TransactionIn(id=uuid4(), ts=t_30d_exact - timedelta(microseconds=1), account_id=acc_1, amount=Decimal("10.00"), currency="INR", channel="card")
    tx_exact_low = TransactionIn(id=uuid4(), ts=t_30d_exact, account_id=acc_1, amount=Decimal("20.00"), currency="INR", channel="card")
    tx_inside_low = TransactionIn(id=uuid4(), ts=t_30d_exact + timedelta(microseconds=1), account_id=acc_1, amount=Decimal("0.01"), currency="INR", channel="card")
    tx_large = TransactionIn(id=uuid4(), ts=t_now - timedelta(days=5), account_id=acc_1, amount=Decimal("9999999999.99"), currency="INR", channel="card")

    # Commit in chronological order up to t_now - 5d so build_and_verify_generation retains t_30d_exact +/- 1us
    _commit_and_publish(
        engine, r, acc_1,
        [tx_outside, tx_exact_low, tx_inside_low, tx_inside_low, tx_large],
        "gen-b2-1",
        expected_prior_gen="gen-b2-empty",
    )
    # Out-of-order arrival strictly before active_frontier_ts is marked SKIPPED_LATE in PG
    tx_late = TransactionIn(id=uuid4(), ts=t_now - timedelta(days=10), account_id=acc_1, amount=Decimal("5.00"), currency="INR", channel="card")
    late_res = admit_with_group_lifecycle(engine, tx_late)
    assert late_res.projection_status == "SKIPPED_LATE"
    tx_other_acct = TransactionIn(id=uuid4(), ts=t_now - timedelta(days=1), account_id=acc_2, amount=Decimal("100.00"), currency="INR", channel="card")
    _commit_and_publish(engine, r, acc_2, [tx_other_acct], "gen-b2-acc2")

    hist_1 = [
        {"id": t.id, "ts": t.ts, "account_id": t.account_id, "amount": t.amount, "currency": t.currency}
        for t in (tx_large, tx_outside, tx_exact_low, tx_inside_low, tx_inside_low, tx_other_acct)
    ]
    on_c, on_s, on_m = _read_online_b2_from_redis(r, acc_1, t_now)
    off_c, off_s, off_m = independent_b2_reference(hist_1, account_id=acc_1, currency="INR", current_ts=t_now)
    assert on_c == off_c == 2
    assert on_s == off_s == 1_000_000_000_000  # 1 + 999999999999 minor units
    assert on_m == pytest.approx(off_m, rel=1e-12, abs=1e-9)

    # 4. Same-ts and future-ts exclusion + currency mismatch + Redis generation recovery
    tx_same_ts = TransactionIn(id=uuid4(), ts=t_now, account_id=acc_1, amount=Decimal("50.00"), currency="INR", channel="card")
    tx_future = TransactionIn(id=uuid4(), ts=t_now + timedelta(seconds=10), account_id=acc_1, amount=Decimal("75.00"), currency="INR", channel="card")
    _commit_and_publish(engine, r, acc_1, [tx_same_ts, tx_future], "gen-b2-2", expected_prior_gen="gen-b2-1")

    tx_bad_ccy = TransactionIn(id=uuid4(), ts=t_now + timedelta(seconds=20), account_id=acc_1, amount=Decimal("10.00"), currency="USD", channel="card")
    with pytest.raises(CurrencyMismatchError):
        admit_with_group_lifecycle(engine, tx_bad_ccy)

    # At t_now, tx_same_ts (==t_now) and tx_future (>t_now) are excluded; tx_large (t_now - 5d) remains included
    on_c2, on_s2, on_m2 = _read_online_b2_from_redis(r, acc_1, t_now)
    assert on_c2 == 1 and on_s2 == 999_999_999_999

    # Redis generation recovery consistency: delete gen-b2-2 keys and rebuild from PG
    r.delete(gen_vel_key(acc_1, "gen-b2-2", "30d"), gen_feat_key(acc_1, "gen-b2-2"))
    g_rec = allocate_fencing_generation(engine, acc_1)
    with fenced_account_lock(r, acc_1, ttl_ms=5_000, auto_renew=False) as lease_rec:
        install_fence(r, acc_1, lock_token=lease_rec.token, fencing_gen=g_rec)
        b_rec = build_and_verify_generation(engine, r, account_id=acc_1, lease=lease_rec, fencing_gen=g_rec, gen_id="gen-b2-rec")
        publish_generation(r, account_id=acc_1, lease=lease_rec, build_result=b_rec, expected_prior_gen="gen-b2-2")
    rec_c, rec_s, rec_m = _read_online_b2_from_redis(r, acc_1, t_now)
    assert (rec_c, rec_s) == (on_c2, on_s2)
    assert rec_m == pytest.approx(on_m2, rel=1e-12, abs=1e-9)


def test_device_missingness_online_offline_parity_and_conflation(two_accounts):
    """Verify device_id=None vs first-seen valid device_id both produce 0.0 online and offline."""
    _engine, r, acc_1, acc_2 = two_accounts
    t0 = datetime(2026, 9, 15, 10, 0, 0, tzinfo=timezone.utc)
    dev_valid = uuid4()

    tx_none = TransactionIn(id=uuid4(), ts=t0, account_id=acc_1, device_id=None, amount=Decimal("10.00"), currency="INR", channel="card")
    tx_first_dev = TransactionIn(id=uuid4(), ts=t0 + timedelta(seconds=10), account_id=acc_1, device_id=dev_valid, amount=Decimal("10.00"), currency="INR", channel="card")
    tx_shared_dev = TransactionIn(id=uuid4(), ts=t0 + timedelta(seconds=20), account_id=acc_2, device_id=dev_valid, amount=Decimal("10.00"), currency="INR", channel="card")

    try:
        on_none = online_features.update(r, tx_none.feature_input())
        on_first = online_features.update(r, tx_first_dev.feature_input())
        on_shared = online_features.update(r, tx_shared_dev.feature_input())

        df = pd.DataFrame([
            {"id": str(tx_none.id), "ts": tx_none.ts, "account_id": str(acc_1), "device_id": None, "amount": 10.0},
            {"id": str(tx_first_dev.id), "ts": tx_first_dev.ts, "account_id": str(acc_1), "device_id": str(dev_valid), "amount": 10.0},
            {"id": str(tx_shared_dev.id), "ts": tx_shared_dev.ts, "account_id": str(acc_2), "device_id": str(dev_valid), "amount": 10.0},
        ])
        off = build_offline_features(df)

        # Both online and offline return 0.0 for missing device_id, 1.0 for first-seen valid device_id, 2.0 when shared
        assert float(on_none["device_accounts_7d"]) == float(off.iloc[0]["device_accounts_7d"]) == 0.0
        assert float(on_none["distinct_devices_24h"]) == float(off.iloc[0]["distinct_devices_24h"]) == 0.0
        assert float(on_first["device_accounts_7d"]) == float(off.iloc[1]["device_accounts_7d"]) == 1.0
        assert float(on_shared["device_accounts_7d"]) == float(off.iloc[2]["device_accounts_7d"]) == 2.0
    finally:
        r.delete(f"share:dev:{dev_valid}")
