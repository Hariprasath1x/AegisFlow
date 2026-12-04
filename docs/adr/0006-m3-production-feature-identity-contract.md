# ADR-0006: M3 Production Feature, Identity, State & PIT Contract (M2/M4 Integration)

- **Status:** `PROPOSED — AWAITING USER APPROVAL`
- **Date:** 2026-11-30
- **Stage:** AegisFlow M3 — Stage 3.4.4 (corrected in Stages 3.4.4.1–3.4.4.10)
- **Author:** Antigravity (Architecture & Contract Assessment)
- **Supersedes / Extends:** Extends [ADR-0004](0004-feature-store.md) (M2 Feature Store) and [ADR-0005](0005-m3-fraud-models.md) (M3 Fraud Models); does not modify frozen M2 (`v0.2.0-M2`) or existing M3 gates.

---

## 1. Title and Status

**Title:** M3 Production Feature, Identity, State & Point-in-Time Contract for M2/M4 Integration  
**Status:** `PROPOSED — AWAITING USER APPROVAL` *(Design specification only; no implementation authorized by this document.)*

---

## 2. Context

Stage 3.4.2.2 (accepted after independent Stage 3.4.2.3 audit) demonstrated that adding strictly prior (`ts < t`) behavioral features to the production-mappable `A4` feature set improves IEEE-CIS development validation PR-AUC from `0.33046` (`A4_baseline`) to `0.36525` (`A4_plus_B3_dispersion`, LightGBM, 29 features). Stage 3.4.3 assessed integration readiness and concluded **CONDITIONALLY READY — SPECIFIC CONTRACT DECISIONS REQUIRED**.

This ADR resolves the architectural, identity, source-schema, model-compatibility, durable storage, deferred admission, DB-enforced membership invariants, `STAGED_PENDING` lifecycle, timestamp ordering, Redis Cluster hash-slot compatibility, fencing, generation-verified Redis rebuild, reader safety, missing-value, versioning, and M2/M4 boundary decisions required before any M2/M4 implementation begins.

---

## 3. Current Verified Architecture

| Layer | Verified Current Implementation | Documented Future Intent / Gap |
|---|---|---|
| **Ingestion** | Synchronous FastAPI REST `POST /api/v1/transactions` (`services/ingestion/src/ingestion/main.py`, `api/routes.py` L73–L160) | Kafka `ingest-gateway -> txn.raw -> transaction-scorer` (`docs/architecture.md`; `confluent-kafka` only in scaffolded `requirements.txt`, no runtime code) |
| **Input Schema** | `TransactionIn` (`services/ingestion/src/ingestion/schemas.py` L57–L114): `id`, `ts` (tz-aware), `account_id` (`UUID`), `counterparty_id`, `merchant_id`, `device_id`, `ip_id`, `amount` (`Decimal > 0`), `currency`, `channel` (`card\|transfer\|wallet`) | Missing `card_network`, `card_type`, `device_type`, `email_domain`, `region`, `p_email_domain`, `r_email_domain`, `device_info` |
| **PostgreSQL** | `transactions`, `accounts(account_id, customer_id)`, `customers`, `entity_edges`, `graph_feature_snapshots`, `ground_truth_labels` (`scripts/init_db.sql`, `db/migrations/versions/m2_0001..0003`) | No `account_behavioral_state`, `behavioral_commit_groups`, or `behavioral_projection_ledger` tables |
| **Redis Deployment & Store** | Standalone Redis 7 (`docker-compose.yml` L63–L69: `redis:7-alpine --appendonly yes --maxmemory 512mb --maxmemory-policy allkeys-lru`; `docker-compose.m2.yml` L17: `redis://redis:6379/0`). Atomic Lua `_FENCED_SCRIPT` under `account_lock` (`online_features.py` L24–L208, `locks.py`). `KEY_TTL_S = 8 * 86400` (`definitions.py` L45). Rejects `ts < last_ts or (ts == last_ts and txn_id <= last_id)` (L59–L62). | `allkeys-lru` can evict keys under memory pressure (Redis is never durable truth). Needs feature-specific TTLs (`>= 31d` for B2), hash-tagged Cluster-safe keys, generation-isolated rebuilds, atomic/pinned reader safety, and strict `ts < t` isolation |
| **Recovery** | `services/ingestion/src/ingestion/recovery.py` replays `transactions` (`raw_payload`, default 8d lookback) ordered by `(account_id, occurred_at, txn_id)` | Needs durable ledger/deferred-drain/checkpoint recovery and verified generation publication |
| **M4 Scorer** | `services/transaction_scorer/` contains only `Dockerfile` and `requirements.txt` | Poll MLflow `aegisflow-fraud` (`champion` / `challenger`, `registry.py`), compute features `< 100 ms` target, score `< 200 ms` p95 target |

---

## 4. Decision Drivers

1. **Zero Training/Serving Skew:** Online and offline paths must compute identical values (`check_exact=True` / `1e-9` float parity).
2. **Strict `ts < t` PIT Correctness:** Simultaneous transactions sharing `event_timestamp` must never observe one another, and post-frontier late arrivals must not retroactively alter historical snapshots.
3. **No Benchmark Leakage:** Never carry `benchmark_entity_id` or Vesta-specific IEEE-CIS artifacts into production.
4. **Latency & Availability:** Preserve the `< 200 ms` p95 end-to-end scoring **target** (`docs/architecture.md` L23; actual Redis/scorer latency under 30d/pending-ts load is **unmeasured** and must be benchmarked prior to rollout).
5. **Preserve M3 Gates:** All existing M3 promotion gates (`Recall@1%FPR >= 0.50`, `PR-AUC >= 0.60`, `Lift >= 0.30`, `ECE <= 0.05`, `Typology >= 0.80` @ `min_share=0.30`, `Challenger margin >= 0.02`) remain unchanged.

---

## 5. Decision A — Behavioral Identity Scope (`PROPOSED — AWAITING USER APPROVAL`)

| Criterion | Option A1: `account_id` only | Option A2: `customer_id` only | Option A3: Dual-scope (`account_id` primary + `customer_id` extension) |
|---|---|---|---|
| **Single-account fraud** | Exact | Diluted across unrelated accounts | Exact (`account_id`) |
| **Multi-card/account fraud** | Blind across sibling accounts | Captured | Captured in Phase 2 |
| **M2 Lock & Redis Key Parity** | 100% compatible (`af:{acct:<id>}:*`) | Requires customer-level lock (higher contention) | Primary path uses `account_id` lock; customer aggregates async/secondary |
| **Ownership changes** | Clean if account-scoped | Leaks prior owner's history on transfer | Account history isolated |
| **IEEE-CIS Benchmark Alignment** | Single entity (`benchmark_entity_id`) | Cannot validate customer-wide vs account-wide separately | Primary scope aligns with single-entity M3 pipeline |

- **Recommended Decision:** Adopt **Option A1 (`account_id: UUID`)** as the mandatory primary behavioral identity for M4 v1, with **Option A3 (`customer_id`)** deferred as a separate future extension.
- **Canonical Identity Contract:** Entity key is lowercase canonical UUID string `str(t.account_id)` (`schemas.py` L106, `online_features.py` L287). Payloads missing `account_id` or referencing unknown `accounts.account_id` are rejected (`422 Unprocessable Entity`, `routes.py` L95–L100). Both `offline.py` and `online_features.py` group strictly by `account_id`.

---

## 6. Decision B — Production Source-Field Contract (`PROPOSED — AWAITING USER APPROVAL`)

| Field | In `TransactionIn`? | In PG `transactions`? | Classification | Recommended Action |
|---|---|---|---|---|
| `amount`, `channel` | Yes | Yes | **AVAILABLE** | Retain (`amount`, `log_amount`, `amount_cents`, `cat__channel`) |
| `device_id`, `ip_id`, `merchant_id`, `destination_account_id` | Yes (optional UUIDs) | Yes | **AVAILABLE** (UUIDs only; not equivalent to IEEE `DeviceInfo` / MCC / geo) | Use for M2 velocity/graph edges, never as `DeviceInfo` |
| `card_network`, `card_type`, `device_type`, `email_domain`, `region` | No | No | **REQUIRES NEW SOURCE DATA** | Excluded from MVP; add as optional nullable fields in M2 v2 only if upstream payment gateway populates them |
| `p_email_domain`, `r_email_domain` (`F07`) | No | No | **REQUIRES NEW SOURCE DATA** | Defer (`F07` only meaningful for wallet/P2P with verified email payloads) |
| `device_info` (`F12`) | No | No | **NOT RECOMMENDED** | Exclude; raw UA/device strings are noisy and PII-adjacent; use `device_id` UUID |
| `has_identity_record` (`F01`) | No | No | **BENCHMARK-ONLY** | **Reject/Exclude** (IEEE-CIS `train_identity.csv` join artifact, no production semantic equivalent) |

---

## 7. Decision C — Minimum Viable Production Feature Contract (`PROPOSED — AWAITING USER APPROVAL`)

### 7.1 Scope & Contract Classification
The contracts below (`mvp_prod_v2_core` and `mvp_prod_v2_extended`) are **model-input contracts** (strict, ordered subsets of the full M2+M3 feature-store catalog). M2's full `definitions.py` (`19` canonical features, L56–L216) plus the Stage 3.4.1/3.4.2 behavioral extensions form the **feature-store catalog**. Optional `B2` outputs **must never** be appended silently to an active model's feature vector; enabling `B2` requires switching to the distinct `mvp_prod_v2_extended` manifest and a model trained on that exact manifest.

### 7.2 Exact Feature Breakdown & Ordered Lists
1. **Group 1 — Existing M2 Features (`14` IEEE-compatible active features from `definitions.py` L61–L179):**
   - `12` Lua account/device features: `txn_count_1m`, `amount_sum_minor_1m`, `txn_count_1h`, `amount_sum_minor_1h`, `txn_count_24h`, `amount_sum_minor_24h`, `txn_count_7d`, `amount_sum_minor_7d`, `distinct_devices_24h`, `device_accounts_7d`, `amount_zscore`, `seconds_since_prev`
   - `2` Calendar features: `hour_of_day`, `day_of_week`
   - *(Note: The remaining `5` of M2's `19` canonical features — `distinct_ips_24h`, `ip_accounts_7d`, `graph_component_size`, `graph_dist_to_fraud`, `graph_risk_rank` — are excluded from IEEE-CIS `BENCHMARK_EXCLUDED_FEATURES` in `matrix.py` L197–L204, but remain in M2 `definitions.py` for future native AegisFlow models.)*
2. **Group 2 — Additional Stateless `TransactionIn` Features (`4`):** `amount`, `log_amount`, `amount_cents` (`F04`), `cat__channel`
3. **Group 3 — Required Behavioral Features (`5`, strictly `ts < t`, `account_id`-scoped):** `prior_txn_count` (`F02`), `amount_to_prior_mean_ratio` (`F03`), `prior_velocity_ratio_1h_to_7d` (`F13`), `prior_amount_std` (`B3`), `amount_to_prior_max_ratio` (`B4`)
4. **Group 4 — Optional B2 30-Day Rolling Features (`3`, strictly `ts < t`, `account_id`-scoped):** `prior_txn_count_30d`, `prior_amount_sum_minor_30d`, `prior_amount_mean_30d`

- **Core Proposed Model-Input Contract (`mvp_prod_v2_core` — `14 + 4 + 5 = 23` features):**
  1. `txn_count_1m`, 2. `amount_sum_minor_1m`, 3. `txn_count_1h`, 4. `amount_sum_minor_1h`, 5. `txn_count_24h`, 6. `amount_sum_minor_24h`, 7. `txn_count_7d`, 8. `amount_sum_minor_7d`, 9. `distinct_devices_24h`, 10. `device_accounts_7d`, 11. `amount_zscore`, 12. `seconds_since_prev`, 13. `hour_of_day`, 14. `day_of_week`, 15. `amount`, 16. `log_amount`, 17. `amount_cents`, 18. `cat__channel`, 19. `prior_txn_count`, 20. `amount_to_prior_mean_ratio`, 21. `prior_velocity_ratio_1h_to_7d`, 22. `prior_amount_std`, 23. `amount_to_prior_max_ratio`.
- **Extended Proposed Model-Input Contract (`mvp_prod_v2_extended` — `23 + 3 = 26` features):**
  Features 1–23 above, followed by: 24. `prior_txn_count_30d`, 25. `prior_amount_sum_minor_30d`, 26. `prior_amount_mean_30d`.
- **Deferred Production Features:** `cat__card_network`, `cat__card_type`, `cat__device_type`, `cat__email_domain`, `cat__region`, `email_P_R_match` (`F07`), and native M2 IP/graph features when trained on native AegisFlow data.
- **Benchmark-Only / Excluded Features:** `has_identity_record` (`F01`), `cat__device_info_freq` (`F12`), and all `ieee_benchmark_v1` Vesta features (`C1/C13/C14`, `D1/D10/D15`, `V45/V87/V201`, `M4/M6`, `card2/card3`).

### 7.3 Model and Feature-Manifest Compatibility Gate
The accepted M3 development candidate **`A4_plus_B3_dispersion`** (`29` features, `0.36525` dev PR-AUC) is **NOT compatible** with `mvp_prod_v2_core` (`23` features) or `mvp_prod_v2_extended` (`26` features). M4 `transaction_scorer` must enforce all three checks before serving or swapping aliases, failing closed on mismatch:
```text
model.feature_schema_version == serving.feature_schema_version
AND model.manifest_sha256 == serving.manifest_sha256
AND model.feature_names == serving.feature_names
```

### 7.4 Welford Amount-Unit, Currency & Variance Parity (`PROPOSED`)
Inspecting `stage_3_4_2_features.py` (L165–L201), `definitions.py` (L290–L324), `online_features.py` (L65–L89), `tests/m2/unit/test_online_features.py` (L425–L485), `tests/m2/unit/test_m2_offline.py` (L276–L310), and `tests/m3/unit/test_m3_stage_3_4_2_features.py` (L184–L219):
- **Shared M2 Welford State:** `w_count`, `w_mean`, `w_m2` in minor units (`Decimal * 100`, `ddof=1`) can be reused without altering M2's scale-invariant `amount_zscore`.
- **Test Evidence Qualification:** **`MATHEMATICAL PARITY ESTABLISHED — END-TO-END ONLINE/OFFLINE TEST NOT YET VERIFIED.`**
- **Currency & Minor-Unit Semantics (Mandatory — H4):**
  - **Single-Currency Immutable Account Contract (M4 v1):** `accounts.currency` (`CHAR(3)`, `init_db.sql` L33) is **immutable** once an account has any behavioral history (`w_count > 0` or any `behavioral_projection_ledger` row). `TransactionIn.currency` (`^[A-Z]{3}$`, `schemas.py` L68) **must** equal `accounts.currency`; incomparable currencies are **rejected fail-closed (`422 Unprocessable Entity`)** at ingestion before admission (never aggregated into shared Welford state). Changing an account's currency requires a new `account_id` (or v2 `(account_id, currency)` partitioning if approved under Section 16 #2).
  - **Minor-Unit Exponent & Calculation:** Current M2 `D.amount_minor(amount)` (`definitions.py` L290–L330, `schemas.py` L109) and `transactions.amount NUMERIC(18, 2)` (`init_db.sql` L68) implement exact 2-decimal minor units (`int(Decimal * 100)`, rejecting sub-cent fractional values — no silent rounding). M4 v1 supports $e = 2$ currencies (`INR`, `USD`, `EUR`) with `amount_cents` (`F04`) = `float64(amount_minor % 100)`; supporting $e \neq 2$ currencies (`JPY`, `KWD`) requires extending `D.amount_minor(amount, currency)` and `transactions.amount` precision.

| Feature | Offline Formula / Units (`stage_3_4_1/2`) | Proposed Online Formula / Units (`online_features.py`) | Parity Status |
|---|---|---|---|
| `F02` (`prior_txn_count`) | `counts[ent]` (`ts < t`, `0.0` cold start) | `w_count` (`ts < t`, `0.0` cold start) | **MATHEMATICAL PARITY ESTABLISHED — E2E TEST NOT YET VERIFIED** |
| `F03` (`amount_to_prior_mean_ratio`) | `amt_major / (sum_major / count)` (`NaN` if `c==0` or `mean<=0`) | `amt_minor / w_mean_minor` (`NaN` if `w_count==0` or `w_mean_minor<=0`) | **MATHEMATICAL PARITY ESTABLISHED — E2E TEST NOT YET VERIFIED** |
| `B3` (`prior_amount_std`) | `sqrt(w_m2_major / (wc - 1))`, `ddof=1` (`NaN` if `wc<2`, `0.0` zero var) | `sqrt(w_m2_minor / (w_count - 1)) / 100.0`, `ddof=1` (`NaN` if `w_count<2`, `0.0` zero var) | **MATHEMATICAL PARITY ESTABLISHED — E2E TEST NOT YET VERIFIED** |
| `B4` (`amount_to_prior_max_ratio`) | `amt_major / ent_max` (`NaN` if `wc==0` or `prev_max<=0`) | `amt_minor / max_amt_minor` (`NaN` if `w_count==0` or `max_amt_minor<=0`) | **MATHEMATICAL PARITY ESTABLISHED — E2E TEST NOT YET VERIFIED** |

---

## 8. Decision D — Durable State, Deferred Admission, Fencing & Recovery (`PROPOSED — AWAITING USER APPROVAL`)

PostgreSQL and Redis **do not** share an atomic distributed transaction.

### 8.1 Mandatory PostgreSQL Admission, Admission Sequence & Closure Serialization (`PROPOSED`)
Every admission, deferred-drain, closure, and recovery writer **must** follow one consistent lock order and transaction protocol: **never** hold a PG transaction open across Redis I/O, and whenever holding both locks, always acquire **`account_lock` (Redis) -> PG `FOR UPDATE` -> commit/rollback PG txn -> Redis Lua -> release `account_lock`**. All PG mutations use short-lived `READ COMMITTED` transactions with `FOR UPDATE` on `account_behavioral_state`:
1. **Acquire PG Per-Account Row Lock:** `INSERT INTO account_behavioral_state(account_id) VALUES (:acct) ON CONFLICT DO NOTHING`, then `SELECT ... FROM account_behavioral_state WHERE account_id = :acct FOR UPDATE`.
2. **Allocate Gap-Free Per-Account `admission_seq` (H5 — No `nextval()`):** PostgreSQL `SEQUENCE` (`nextval()`) is **explicitly prohibited** because sequence increments persist across `ROLLBACK` and create gaps. Instead, *after* duplicate `txn_id` check (so duplicate retries return the original `admission_seq` without advancing the counter), PG Txn 1 atomically executes `UPDATE account_behavioral_state SET next_admission_seq = next_admission_seq + 1 WHERE account_id = :acct RETURNING next_admission_seq`.
   - **Lifecycle:** Committed admissions advance `next_admission_seq` by `+1`; rolled-back transactions leave it unchanged (gap-free); concurrent admissions serialize on `FOR UPDATE`; `DRAIN_OLDEST_DEFERRED` and recovery reuse each row's existing `admission_seq` (`ORDER BY admission_seq ASC, txn_id ASC`) without incrementing `next_admission_seq`. **`admission_seq` governs deterministic tie-breaking only — never event-time eligibility.**
3. **Authoritative Timestamp Evaluation (`active_frontier_ts` & Drain-Before-Admit Gate):** Apply Section 9.1 `ADMIT_EVENT` using `committed_ts`, `sealing_ts`, `open_ts`, `deferred_min_ts`, `deferred_max_ts`, and **`active_frontier_ts = max(committed_ts, sealing_ts, open_ts)`**. (`DEFERRED_ASSIGNMENT` rows have not yet entered an `OPEN`/`SEALING`/`COMMITTED` group, so `deferred_max_ts` does **not** advance `active_frontier_ts`.)
   - **Queue-Ordering Invariant (`open_ts IS NULL AND sealing_ts IS NULL AND deferred_min_ts IS NOT NULL`):** Even when no `OPEN` or `SEALING` group exists, an incoming event `ts > committed_ts` **must never** create an `OPEN` group ahead of an older `DEFERRED_ASSIGNMENT` row:
     - If `ts < deferred_min_ts`: `ts` is strictly older than all deferred rows -> create `OPEN` at `ts` (`PENDING_PROJECTION`); existing deferred rows remain `DEFERRED_ASSIGNMENT`.
     - If `ts >= deferred_min_ts`: inside the **same** PG `FOR UPDATE` transaction, `ADMIT_EVENT` **must first** invoke `DRAIN_OLDEST_DEFERRED` (atomically promoting all `DEFERRED_ASSIGNMENT` rows at `occurred_at = deferred_min_ts` in `(admission_seq ASC, txn_id ASC)` order into a new `OPEN` group `G(deferred_min_ts)` as `PENDING_PROJECTION`), and **then** evaluate `ts` against `open_ts = deferred_min_ts` (`ts == deferred_min_ts` joins `G(deferred_min_ts)`; `ts > deferred_min_ts` freezes `G(deferred_min_ts)` `OPEN -> SEALING` and inserts `ts` as `DEFERRED_ASSIGNMENT`).
4. **Deterministic Concurrency Walkthroughs:**
   - **Scenario 1 — Deferred Drain Obtains PG `FOR UPDATE` First (`G1(100)` `SEALING`, deferred `A(120)` seq=10, concurrent `B(130)` & `C(120)`):**
     1. Recovery holds `account_lock` + PG `FOR UPDATE` (`PG Txn 2`), seals `G1(100)` (`COMMITTED`, `committed_ts=100`, `checkpoint_seq=1`), and atomically drains `min(occurred_at)=120` (`A`) into new `OPEN` `G2(120)` (`expected_member_count=NULL`, `A -> PENDING_PROJECTION`). Now `active_frontier_ts = open_ts = 120`.
     2. Next, `C(120)` obtains `FOR UPDATE` (`PG Txn 1`, `admission_seq=11`): `120 == open_ts (120)` -> `C` joins `G2(120)` as `PENDING_PROJECTION`.
     3. Next, `B(130)` obtains `FOR UPDATE` (`PG Txn 1`, `admission_seq=12`): `130 > open_ts (120)` -> `G2(120)` transitions `OPEN -> SEALING` (`expected_member_count=2` for `{A, C}`), `active_frontier_ts = 120`, and `B(130)` enters `DEFERRED_ASSIGNMENT` (`group_id=NULL`).
     4. Redis stages `{A, C}` into `G2(120)` under `account_lock` + `G_new`; on crash before `G2` seals, recovery rebuilds `G2(120)` `{A, C}` (`SEALING`) and `B(130)` (`DEFERRED_ASSIGNMENT`) from PG.
   - **Scenario 2 — Concurrent Admission (`B(130)`, `C(120)`) Obtains PG `FOR UPDATE` Before Drain:**
     1. `G1(100)` is `SEALING` (`active_frontier_ts = 100`), `A(120)` is `DEFERRED_ASSIGNMENT`.
     2. `B(130)` obtains `FOR UPDATE` (`PG Txn 1`, `admission_seq=11`): `130 > active_frontier_ts (100)` -> `B(130)` enters `DEFERRED_ASSIGNMENT` alongside `A(120)`. (`active_frontier_ts` remains `100`!)
     3. `C(120)` obtains `FOR UPDATE` (`PG Txn 1`, `admission_seq=12`): `120 > active_frontier_ts (100)` -> `C(120)` **also** enters `DEFERRED_ASSIGNMENT` at `120`!
     4. Deferred drain (`PG Txn 2`, `FOR UPDATE`) seals `G1(100)` and drains `min(occurred_at)=120` -> **both `A(120)` and `C(120)`** enter `OPEN` `G2(120)` (`PENDING_PROJECTION`), while `B(130)` remains `DEFERRED_ASSIGNMENT` (never bypassing `120`). Crash at any point rolls back the uncommitted PG txn cleanly.
   - **Scenario 3 — Queue-Bypass Prevention & Full `100 / 120 / 130 / 119 / 125 / 130` Sequence (`committed_ts=100`, `A(120)` & `B(130)` `DEFERRED_ASSIGNMENT`, `open_ts=NULL`, `sealing_ts=NULL`):**
     1. **If `C(125)` arrives and acquires `FOR UPDATE` before drain:** `active_frontier_ts = 100`, `deferred_min_ts = 120 <= 125`. `ADMIT_EVENT` runs `DRAIN_OLDEST_DEFERRED` inside `PG Txn 1`, creating `OPEN G2(120)` (`A(120) -> PENDING_PROJECTION`). Evaluating `125 > open_ts (120)` immediately freezes `G2(120)` `OPEN -> SEALING` (`expected_member_count = 1`) and inserts `C(125)` as `DEFERRED_ASSIGNMENT`. Result: `G2(120)` `SEALING` (`{A}`), `C(125)` and `B(130)` `DEFERRED_ASSIGNMENT`; `C(125)` cannot bypass `A(120)`.
     2. **If `C(120)` arrives instead:** `120 == deferred_min_ts (120)` -> `DRAIN_OLDEST_DEFERRED` creates `OPEN G2(120)` (`A(120) -> PENDING_PROJECTION`), then `C(120)` joins `G2(120)` (`PENDING_PROJECTION`), while `B(130)` stays `DEFERRED_ASSIGNMENT`.
     3. **Full `100 / 120 / 130 / 119 / 125 / 130` sequence:** With `committed_ts=100` and `A(120), B(130)` deferred (`open_ts=NULL, sealing_ts=NULL`), `119` arrives (`100 < 119 < deferred_min_ts(120)`) -> Case **4a** creates `OPEN G2(119)` (`PENDING_PROJECTION`) while `A(120), B(130)` stay `DEFERRED_ASSIGNMENT`. Next, `125` arrives while `G2(119)` is `OPEN` -> Case **6** freezes `G2(119) -> SEALING` (`count=1`) and defers `125`. Next, `130` arrives while `G2(119)` is `SEALING` -> Case **8/11** defers `130` alongside `B(130)`. When `G2(119)` seals (`COMMITTED`), `DRAIN_OLDEST_DEFERRED` drains `120` (`A`) into `OPEN G3(120)`, leaving `125` (`deferred_min_ts=125`) and `{B(130), 130}` deferred (subsequently draining `125` then both `130` rows together).
     4. **Crash, Rollback & Lost-Response Safety:** Because selecting deferred rows (`FOR UPDATE`), creating `G2`, updating deferred rows to `PENDING_PROJECTION`, and admitting/freezing `C` occur in one ACID PG transaction, any failure between selecting deferred rows and creating `G2` rolls back completely (`A(120)` and `B(130)` remain `DEFERRED_ASSIGNMENT`, `next_admission_seq` is not advanced). If `PG Txn 1` commits and the response is lost, retry hits `txn_id` deduplication (Rule 1 / Case 13) and returns the original assignment idempotently.

### 8.2 Proposed Durable Schema & Database-Enforced Invariants (`PROPOSED`, `m2_0004`)
```sql
-- PROPOSED: m2_0004 (not yet implemented)
CREATE TABLE account_behavioral_state (
    account_id UUID PRIMARY KEY REFERENCES accounts(account_id),
    fencing_generation BIGINT NOT NULL DEFAULT 0,
    next_admission_seq BIGINT NOT NULL DEFAULT 0,
    committed_ts TIMESTAMPTZ NULL,
    checkpoint_seq BIGINT NOT NULL DEFAULT 0,
    last_group_id UUID NULL,
    w_count BIGINT NOT NULL DEFAULT 0,
    w_mean_minor DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    w_m2_minor DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    max_amt_minor BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE behavioral_commit_groups (
    group_id UUID PRIMARY KEY,
    account_id UUID NOT NULL REFERENCES accounts(account_id),
    group_ts TIMESTAMPTZ NOT NULL,
    checkpoint_seq BIGINT NULL,
    expected_member_count INT NULL,
    group_status VARCHAR(16) NOT NULL CHECK (group_status IN ('OPEN', 'SEALING', 'COMMITTED')),
    committed_at TIMESTAMPTZ NULL,
    UNIQUE (group_id, account_id),
    UNIQUE (account_id, group_ts),
    UNIQUE (account_id, checkpoint_seq),
    CHECK (
        (group_status = 'OPEN' AND expected_member_count IS NULL)
        OR (group_status IN ('SEALING', 'COMMITTED') AND expected_member_count IS NOT NULL AND expected_member_count >= 1)
    ),
    CHECK (group_status != 'COMMITTED' OR (checkpoint_seq IS NOT NULL AND checkpoint_seq > 0 AND committed_at IS NOT NULL))
);
CREATE UNIQUE INDEX uq_bcg_one_open_per_acct ON behavioral_commit_groups(account_id) WHERE group_status = 'OPEN';
CREATE UNIQUE INDEX uq_bcg_one_sealing_per_acct ON behavioral_commit_groups(account_id) WHERE group_status = 'SEALING';

CREATE TABLE behavioral_projection_ledger (
    txn_id UUID PRIMARY KEY REFERENCES transactions(txn_id) ON DELETE RESTRICT,
    account_id UUID NOT NULL REFERENCES accounts(account_id),
    occurred_at TIMESTAMPTZ NOT NULL,
    admission_seq BIGINT NOT NULL,
    amount_minor BIGINT NOT NULL,
    projection_status VARCHAR(32) NOT NULL DEFAULT 'DEFERRED_ASSIGNMENT'
        CHECK (projection_status IN ('DEFERRED_ASSIGNMENT', 'PENDING_PROJECTION', 'STAGED_PENDING', 'COMMITTED', 'SKIPPED_LATE', 'RECONCILIATION_FAILED')),
    group_id UUID NULL,
    checkpoint_seq BIGINT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (account_id, admission_seq),
    CHECK (
        (projection_status IN ('DEFERRED_ASSIGNMENT', 'SKIPPED_LATE') AND group_id IS NULL)
        OR (projection_status IN ('PENDING_PROJECTION', 'STAGED_PENDING', 'COMMITTED') AND group_id IS NOT NULL)
        OR (projection_status = 'RECONCILIATION_FAILED')
    ),
    CHECK (projection_status != 'COMMITTED' OR checkpoint_seq IS NOT NULL),
    FOREIGN KEY (group_id, account_id) REFERENCES behavioral_commit_groups(group_id, account_id) ON DELETE RESTRICT
);
CREATE INDEX idx_bpl_acct_deferred ON behavioral_projection_ledger(account_id, occurred_at ASC, admission_seq ASC, txn_id ASC)
    WHERE projection_status = 'DEFERRED_ASSIGNMENT';
```
- **Declarative vs. Trigger Enforcement & Drain Query Boundary:** Declarative SQL enforces at most 1 `OPEN` and 1 `SEALING` group per account (`uq_bcg_one_open_per_acct`, `uq_bcg_one_sealing_per_acct`), `group_id`/`account_id` co-ownership (`FOREIGN KEY (group_id, account_id)`), no multi-group membership (`txn_id PK`), `ON DELETE RESTRICT`, and status-specific nullability. `idx_bpl_acct_deferred` serves `DRAIN_OLDEST_DEFERRED` (`SELECT ... WHERE account_id = :acct AND projection_status = 'DEFERRED_ASSIGNMENT' AND occurred_at = :deferred_min_ts ORDER BY admission_seq ASC, txn_id ASC FOR UPDATE`) inside the same `account_behavioral_state FOR UPDATE` transaction that creates `OPEN` and transitions all matching rows together — any failure between selection and group creation rolls back the entire PG transaction. Because PostgreSQL `CHECK` constraints cannot enforce cross-row aggregate invariants, **`PROPOSED` triggers** (executed under the mandatory `account_behavioral_state FOR UPDATE` lock so `READ COMMITTED` snapshots cannot race) enforce: (1) `BEFORE INSERT OR UPDATE` on `behavioral_projection_ledger` forbidding joining a non-`OPEN` group, changing a non-null `group_id`, or setting `COMMITTED` while the referenced group is not `COMMITTED`; (2) `BEFORE INSERT OR UPDATE` on `behavioral_commit_groups` forbidding creating an `OPEN` group while a `SEALING` group exists for the same `account_id`, mutating `expected_member_count` once set, or reverting `COMMITTED`; and (3) `CONSTRAINT TRIGGER ... DEFERRABLE INITIALLY DEFERRED` at `COMMIT` verifying `COUNT(*) == expected_member_count` for `SEALING`/`COMMITTED` groups.
- **Permitted Per-Account `OPEN` / `SEALING` State Combinations (C2 — Mutually Exclusive Invariant):** `OPEN` and `SEALING` **never coexist** for the same `account_id`:

| `(OPEN, SEALING)` State | Permitted? | Allowed Transitions & Preservation Rule |
|---|---|---|
| `(0 OPEN, 0 SEALING)` | **Yes** | Idle / post-commit. `ADMIT_EVENT` may create `1 OPEN` (or `DRAIN_OLDEST_DEFERRED` -> `OPEN`, and freeze `-> SEALING` if `ts > deferred_min_ts`). |
| `(1 OPEN, 0 SEALING)` | **Yes** | Accepting `ts == open_ts` into `OPEN`. On `ts > open_ts`, freezes `OPEN -> SEALING` and defers `ts` (`(0 OPEN, 1 SEALING)`). |
| `(0 OPEN, 1 SEALING)` | **Yes** | Frozen group awaiting PG Txn 2 `COMMITTED`. All `ts > sealing_ts` enter `DEFERRED_ASSIGNMENT`; `ts <= sealing_ts` -> `SKIPPED_LATE`. `OPEN` creation is **forbidden** until `SEALING -> COMMITTED` completes. |
| `(1 OPEN, 1 SEALING)` | **FORBIDDEN** | Blocked by `ADMIT_EVENT`, `DRAIN_OLDEST_DEFERRED` (runs only after `SEALING -> COMMITTED`), and `PROPOSED` `behavioral_commit_groups` trigger. |

### 8.3 `STAGED_PENDING` Lifecycle, Cross-Store Ordering & Formal Ledger Transitions (`PROPOSED`)
- **Cross-Store Ordering:** PG Txn 1 (including any inline `DRAIN_OLDEST_DEFERRED` transition `DEFERRED_ASSIGNMENT -> PENDING_PROJECTION`) **always** commits `PENDING_PROJECTION` to PostgreSQL *before* Redis staging is attempted (never Redis before PG commit).
- **Authoritative Meaning:** `STAGED_PENDING` is an **advisory intermediate cross-store hint** indicating that a `PENDING_PROJECTION` transaction has been staged into Redis `:gen:{active_gen}:pending`. Redis acknowledgement alone **never** creates an irreversible durable commitment; only PG `COMMITTED` (PG Txn 2) is durable commitment.
- **Visibility vs. Recoverability:** A `STAGED_PENDING` transaction is **recoverable** (never lost on Redis failure) and **not yet visible** in `committed_state` (`ts < t` PIT).
- **Formal `behavioral_projection_ledger` Transition Table (H3):**

| From -> To | Triggering Operation | PG Boundary | Redis Side Effect | Retry / Recovery & Idempotency |
|---|---|---|---|---|
| `INSERT -> DEFERRED_ASSIGNMENT` | `ADMIT_EVENT` (Cases 4c/6/8–11) | PG Txn 1 | None (`group_id = NULL`) | Deduped by `txn_id` PK + `compare_canonical_fields()` (`409` on mismatch) |
| `INSERT -> PENDING_PROJECTION` | `ADMIT_EVENT` (Cases 1/4a/4b/5) | PG Txn 1 | None until post-commit `STAGE_PENDING` | Retry returns existing row; missing Redis staging rebuilt on flush/recovery |
| `INSERT -> SKIPPED_LATE` | `ADMIT_EVENT` (Cases 2/3/4/7) | PG Txn 1 | None (terminal) | Idempotent; `SKIPPED_LATE` never transitions further |
| `DEFERRED_ASSIGNMENT -> PENDING_PROJECTION` | `DRAIN_OLDEST_DEFERRED` | PG Txn 1 / PG Txn 2 | Staged post-PG-commit | Rollback keeps `DEFERRED_ASSIGNMENT`; retry drains deterministically |
| `PENDING_PROJECTION -> STAGED_PENDING` | Advisory PG ack after `STAGE_PENDING` | Short PG ack txn | `STAGE_PENDING` wrote `pending`, `pending_txns`, `seen:<txn_id>` | If PG ack fails, row stays `PENDING_PROJECTION` and reconciles on flush; if Redis staging failed, retry `STAGE_PENDING` |
| `PENDING_PROJECTION -> COMMITTED` | PG Txn 2 (`SEALING -> COMMITTED`) | PG Txn 2 | Phase 2 materializes/publishes `:gen:{new}` | Handles skipped/failed PG ack cleanly; already-`COMMITTED` rows are never re-applied |
| `STAGED_PENDING -> COMMITTED` | PG Txn 2 (`SEALING -> COMMITTED`) | PG Txn 2 | Phase 2 materializes/publishes `:gen:{new}` | If Redis evicted post-staging, Section 8.5 rebuilds from PG before seal |
| `PENDING_PROJECTION / STAGED_PENDING -> RECONCILIATION_FAILED` | Unresolvable canonical mismatch | Recovery quarantine txn | Aborts flush; triggers rebuild | Terminal quarantine; requires operator inspection |

- **Forbidden Ledger Transitions:** Any transition *out* of `COMMITTED`, `SKIPPED_LATE`, or `RECONCILIATION_FAILED`; `DEFERRED_ASSIGNMENT -> COMMITTED` (must pass through `PENDING_PROJECTION`); `-> COMMITTED` while referenced group is not `COMMITTED` (blocked by PG trigger).
- **Reconciliation Outcomes:** (1) *PG `PENDING_PROJECTION` + Redis staged:* treated as staged on pre-flush set/payload check, sealed to `COMMITTED` in PG Txn 2. (2) *PG ack failure:* row stays `PENDING_PROJECTION`, reconciled on flush. (3) *Redis staging failure:* PG `PENDING_PROJECTION` remains truth; retry `STAGE_PENDING` or rebuild. (4) *Redis eviction after `STAGED_PENDING`:* pre-flush check detects missing Redis key/payload -> Section 8.5 rebuild from PG. (5) *Lost responses (PG Txn 1 or 2):* retry hits `txn_id` PK / `COMMITTED` check and returns original outcome without double-apply. (6) *Already `COMMITTED`:* skipped during replay. (7) *`RECONCILIATION_FAILED`:* quarantined, excluded from active Welford/flush.

### 8.4 Lock Lifecycle, Fencing & PG/Redis Visibility Consistency (`PROPOSED`)
- **Account Lock Lifecycle (H1):** Workers acquire `SET af:{acct:<id>}:lock <lock_token> NX PX 30000` (`30s` TTL, `locks.py` pattern), renew every `10s` (`TTL / 3`) via `_RENEW_LOCK_LUA` (`GET == lock_token -> PEXPIRE 30000`), and release via compare-and-delete Lua (`GET == lock_token -> DEL`). Every fenced Lua script validates `GET af:{acct:<id>}:lock == lock_token` (mirrored in `ptr.owner_token = lock_token`). If renewal fails (expired, stolen, or Redis error), the worker **must immediately abort**, taint local state, and issue **no** further PG commits or Redis mutations. Lock order is strictly `account_lock` (Redis) -> PG `FOR UPDATE` -> commit/rollback PG txn -> Redis Lua -> release `account_lock` (PG transactions are never held across Redis I/O).
- **Authoritative Generation & Fence Comparison (H1):** Each recovery/writer epoch allocates a monotonically increasing `fencing_generation` in PG (`UPDATE account_behavioral_state SET fencing_generation = fencing_generation + 1 RETURNING fencing_generation`) and a unique `generation_id` (`<g>`). `INSTALL_FENCE` advances `ptr.fencing_gen` only if `G_new > tonumber(ptr.fencing_gen)` and sets `ptr.owner_token = lock_token`; subsequent fenced Lua calls validate `GET lock == lock_token` and `tonumber(ptr.fencing_gen) == G_new`. Takeover worker W2 acquires a new `account_lock` (`tok_2`), increments PG `fencing_generation` (`G2 > G1`), and runs `INSTALL_FENCE`; stale worker W1 (`tok_1, G1`) is rejected by both PG (`WHERE fencing_generation = G1`) and Redis Lua (`GET lock == tok_1` and `ptr.fencing_gen == G1`).
- **PG/Redis Visibility Consistency — Commit-First Generation Publication Protocol (C1):** Redis Lua atomicity **does not** provide a distributed transaction with PostgreSQL. To guarantee M4 `READ_ACTIVE_FEATURES_LUA` **never** observes uncommitted behavioral state, generation materialization **never** mutates the currently `ACTIVE` generation's `feat` or `vel:*` before PG commits:
  1. **Phase 1 — PG Durable Commit:** Under PG `FOR UPDATE`, PG Txn 2 (`seal_sealing_group_and_drain` in `commit_groups.py`, *Implemented, not yet wired into live REST API*) validates `fencing_generation == G_new`, `checkpoint_seq == expected_prior_seq`, `group_status == 'SEALING'`, and `COUNT(*) == expected_member_count`; commits updated Welford state, `committed_ts`, `checkpoint_seq + 1`, `COMMITTED` group/members, and optional `DRAIN_OLDEST_DEFERRED` (`OPEN`). If PG Txn 2 fails/rolls back, `<g_old>` remains `ACTIVE` and untouched — **zero uncommitted state is exposed**.
  2. **Phase 2 — PG-Authoritative Generation Materialization & Atomic Swap:** *After* PG commits, `build_and_verify_generation` (`redis_generations.py`, *Implemented, not yet wired into live REST API*) reads a PG `REPEATABLE READ` snapshot (`_fetch_pg_generation_snapshot`), reserves `<g_new>` via `RESERVE_GENERATION_LUA` (`ALLOCATED -> BUILDING`), materializes `feat`, `pending`/`pending_txns`, and `vel:*` in bounded 500-item batches without touching `<g_old>`, verifies Redis state via `_verify_materialized_generation_in_redis` (`VERIFYING -> READY`), and atomically swaps `ptr.active_gen = <g_new>` via `PUBLISH_GENERATION_LUA`. If publication fails after PG committed, PG `COMMITTED` (`checkpoint_seq + 1`) is durable truth; `recover_account_generation` rebuilds `<g_next>` from PG without re-applying `COMMITTED` groups.
- **Stale Publication Race Proof (W1 vs W2):** W1 builds `gen_A` from PG `ckpt = N` (`G1`) and pauses. W2 acquires `account_lock` (`tok_2`), increments PG `fencing_generation` (`G2 > G1`), installs `(tok_2, G2)` in `ptr` via `INSTALL_FENCE`, and advances PG to `N+1`. When W1 resumes, `PUBLISH_GENERATION` checks `GET lock == W1.tok_1` AND `tonumber(ptr.fencing_gen) == W1.G1`; both fail immediately at the Redis publication boundary.

### 8.5 Redis Generation Lifecycle, Complete Digest Verification & Atomic Publication (`PROPOSED`)
- **Generation Metadata (`af:{acct:<id>}:gen:<g>:meta`):** `account_id`, `generation_id`, `build_status` (`ALLOCATED -> BUILDING -> VERIFYING -> READY -> ACTIVE -> RETIRED`), `source_checkpoint_seq`, `source_fencing_gen`, `owner_token`, `expected_key_family`, `expected_pending_count`, `expected_zset_1m_count`, `expected_zset_1h_count`, `expected_zset_24h_count`, `expected_zset_7d_count`, `expected_zset_30d_count`, `canonical_digest`, `created_at`, `verified_at`, `activated_at`, `retired_at`, `failure_reason`.
- **Complete 9-Key Canonical Digest Verification (`BUILDING -> VERIFYING -> READY` — H2):**
  1. Resolve ambiguous PG outcome first (`group_id` `COMMITTED` -> do not replay into Welford state).
  2. Materialize all 9 data keys of `:gen:<g>:*` in bounded batches (500 items/batch); empty collection keys (`pending`, `pending_txns`, `vel:*`, `readers:<g>`) are absent in Redis (**Approach A**: absent collection key = canonical empty collection).
  3. Verify `EXISTS` + `TYPE == hash` for `meta` and `feat`; for collection keys (`pending`, `pending_txns`, `vel:1m..30d`), require `TYPE == expected` when `expected_count > 0` (and if `EXISTS == 1` when `expected_count == 0`, require `TYPE == expected`), exact `txn_id` set equality between `pending` and `pending_txns`, and exact counts (`expected_pending_count`, `expected_zset_1m/1h/24h/7d/30d_count`). Recompute SHA-256 `canonical_digest` (UTF-8, lowercase hex) over `uint32` big-endian length-prefixed canonical JSON (`sort_keys=True`, `separators=(",", ":")`, `allow_nan=False`, `-0.0` normalized to `0.0`, `null` for `committed_ts_us` when `checkpoint_seq == 0`) covering all 9 materialized data keys: `meta` immutable identity fields (`account_id`, `generation_id`, `source_checkpoint_seq`, `source_fencing_gen`, `expected_key_family`) + `feat` (`committed_ts_us`, `checkpoint_seq`, `w_count`, `%.17g w_mean_minor`, `%.17g w_m2_minor`, `max_amt_minor`) + sorted `pending`/`pending_txns` `(occurred_at_us, admission_seq, txn_id, amount_minor)` + sorted `vel:1m`, `vel:1h`, `vel:24h`, `vel:7d`, `vel:30d` `(ts_us, txn_id, amount_minor)`, matching PG-computed `pg_expected_digest`. **`readers:<g>`** (10th key) is excluded from `canonical_digest` because it is a runtime reader-lease ZSET populated only after `ACTIVE`; if `EXISTS == 1` before `READY`, it is independently verified as `TYPE == zset` and `ZCARD == 0`. Any missing `meta`/`feat`, type/count mismatch, or digest mismatch blocks `READY`, marks `<g>` `RETIRED`, and aborts.
  4. Re-verify PG `checkpoint_seq == source_checkpoint_seq` & `fencing_generation == G_new`; if PG advanced, mark `RETIRED` and abort.
- **Atomic Publication (`READY -> ACTIVE`, `IMPL-01`):** Fenced `PUBLISH_GENERATION` Lua validates `GET lock == lock_token`, `ptr.owner_token == lock_token`, `tonumber(ptr.fencing_gen) == G_new`, `new_meta.generation_id == new_gen_id`, `source_checkpoint_seq == expected_ckpt_seq`, `source_fencing_gen == G_new`, `new_meta.owner_token == lock_token`, `canonical_digest == expected_digest`, and (when `expected_prior_gen != ""`) `old_meta.generation_id == expected_prior_gen`. In normal replacement (`ptr.active_gen == expected_prior_gen`), `old_meta.build_status` must be `ACTIVE`; writes execute strictly in safe order: **`gen:<new>:meta = ACTIVE` -> `ptr.active_gen = <new>` -> `gen:<old>:meta = RETIRED`** (`retired_at = srv_now_ms` via Redis server `TIME`) so an active generation is never retired before the pointer switches. When `ptr.active_gen == <new>` and `new_meta == ACTIVE` (all identity/fence/digest checks passing), `old_meta == RETIRED` (or cold-start `expected_prior_gen == ""`) returns idempotent success (lost-response retry), and `old_meta == ACTIVE` retires `<old>` cleanly; `READY` with `ptr == <new>` fails closed (`INCONSISTENT_PTR_STATE`). Abandoned unreferenced `ACTIVE` generations from a stale fence (`src_fence < expected_fencing_gen`) can be retired via `RETIRE_ABANDONED_GENERATION` only when `ptr.active_gen != gen_id` and `ZCARD(readers:<g>) == 0`.

### 8.6 Reader Consistency & Safe Cleanup (`PROPOSED`)
- **Primary M4 Scorer Read Path (`READ_ACTIVE_FEATURES` Atomic Lua — Mandatory for Production Scoring):** Because all per-account keys share hash tag `{acct:<id>}` (Section 8.7) and undeclared dynamic key access is prohibited, M4 reads `ptr.active_gen` (`<g>`) and executes **one atomic Redis Lua script** passing `KEYS = [ptr, gen:<g>:meta, gen:<g>:feat, gen:<g>:vel:1m..30d]`. Lua validates `ptr.active_gen == <g>` and `gen:<g>:meta.build_status == 'ACTIVE'` (returning `RETRY_PTR_CHANGED` if a concurrent swap occurred so M4 retries with the new `<g>`), filters ZSETs to `(ts - window, ts)`, and reads all features in a single server-side execution — **zero** lease-expiry or cleanup race is possible.
- **Multi-Step Reader Pinning (External/Batch Readers Only — H6):** Multi-step readers acquire a renewable `5s` lease via `ACQUIRE_READ_GEN` Lua (uses Redis server `TIME` to eliminate cross-client clock skew: atomically reads `ptr.active_gen`, verifies `meta.build_status == 'ACTIVE'`, and executes `ZADD af:{acct:<id>}:readers:<g> <srv_now_ms + 5000> <reader_id>` — impossible to pin a `RETIRED` generation). Readers renew every `1.5s` via `RENEW_READ_GEN` Lua (uses Redis server `TIME`; fails if `meta.build_status == 'RETIRED'` with grace expired or if the pin was already pruned) and release via `RELEASE_READ_GEN`. **Pre-Operation & Failure Contract:** Anchoring a local monotonic deadline (`local_mono_ms + 5000`) at acquisition/renewal, the reader must validate `local_mono_now_ms < local_lease_expiry_ms - 500ms` before every generation-dependent read; on process pause, local deadline expiry, or failed `RENEW_READ_GEN`, it **must immediately abort, discard partial state, and never return results assembled from an expired generation**, retrying from `ptr.active_gen`. `READ_ACTIVE_FEATURES` single-script atomic Lua remains mandatory for M4 scoring.
- **Fenced Cleanup (`CLEANUP_GENERATION` Lua) & Lease-Expiry Retry:** Cleanup acquires `SET af:{acct:<id>}:cleanup_lock:<g> <cleanup_token> NX PX 30000` (with fenced `GET == cleanup_token -> PEXPIRE 30000` renewal), then executes `CLEANUP_GENERATION` Lua passing the **explicit fixed 12-key `KEYS[]` list** (no wildcards, no undeclared dynamic keys): `KEYS[1] = cleanup_lock:<g>`, `KEYS[2] = ptr` (read-only), and `KEYS[3..12]` = the 10 generation-owned keys for `<g>`. Using Redis server `TIME` (`srv_now_ms`), Lua atomically validates `GET cleanup_lock:<g> == cleanup_token`, `<g> != ptr.active_gen`, `meta.build_status == 'RETIRED'`, `srv_now_ms - retired_at >= 10000`, prunes expired pins (`< srv_now_ms`), and deletes **only** `KEYS[1]` (`cleanup_lock:<g>`) + `KEYS[3..12]` (the 10 generation-owned keys) **only if `ZCARD == 0`**. `ptr` is read-only and never modified/deleted; `lock` and `seen:<txn_id>` are never accessed or deleted. If a cleanup worker stalls and its `30s` `cleanup_lock:<g>` expires (or fails mid-run), any subsequent cleanup worker safely re-acquires `cleanup_lock:<g>` via `SET NX PX 30000` and retries `CLEANUP_GENERATION` idempotently.
- **E4 Race Walkthrough:** R1 pins `gen_A`; `gen_B` activates and `gen_A` becomes `RETIRED`; R1 pauses `> 5s` -> R1's pin expires. If cleanup runs before R1 renews, `CLEANUP_GENERATION` atomically sees `ZCARD == 0` and deletes `gen_A`; R1's subsequent `RENEW_READ_GEN` is **rejected** (forcing R1 to abort and re-read `gen_B`). New readers (`ACQUIRE_READ_GEN`) only ever pin `ptr.active_gen` (`gen_B`).

### 8.7 Redis Deployment & Explicit Cluster Key-Slot Inventory (`PROPOSED`)
Verified deployment (`docker-compose.yml` L63–L69) is **Standalone Redis 7** (`--maxmemory 512mb --maxmemory-policy allkeys-lru`). To ensure **both** Standalone and future Redis Cluster compatibility (`CROSSSLOT`-free multi-key Lua), every key uses hash tag `{acct:<canonical_account_id>}` (`CRC16("acct:<id>") mod 16384`), all multi-key Lua scripts receive **explicit fixed `KEYS[]`**, and **undeclared dynamic key access and wildcard key discovery (`KEYS`, `SCAN`) inside Lua scripts are strictly prohibited**:
- **Account-Owned Keys (never deleted by `CLEANUP_GENERATION`; `lock` & `seen:<txn_id>` are omitted from `CLEANUP_GENERATION` `KEYS[]`, and `ptr` is read-only `KEYS[2]`):** `af:{acct:<id>}:lock`, `af:{acct:<id>}:ptr`, `af:{acct:<id>}:seen:<txn_id>`.
- **Generation Cleanup Fence Key (`KEYS[1]` in `CLEANUP_GENERATION`, deleted atomically with the 10 generation-owned keys only when `ZCARD == 0`):** `af:{acct:<id>}:cleanup_lock:<g>`.
- **Generation-Owned Keys (`KEYS[3..12]` in `CLEANUP_GENERATION`, all 10 deleted together when `ZCARD == 0`):**
  1. `af:{acct:<id>}:gen:<g>:meta`, 2. `af:{acct:<id>}:gen:<g>:feat`, 3. `af:{acct:<id>}:gen:<g>:pending`, 4. `af:{acct:<id>}:gen:<g>:pending_txns`, 5. `af:{acct:<id>}:gen:<g>:vel:1m`, 6. `af:{acct:<id>}:gen:<g>:vel:1h`, 7. `af:{acct:<id>}:gen:<g>:vel:24h`, 8. `af:{acct:<id>}:gen:<g>:vel:7d`, 9. `af:{acct:<id>}:gen:<g>:vel:30d`, 10. `af:{acct:<id>}:readers:<g>`.

**Implemented `*_LUA` Inventory (14 Scripts Verified in Source):** All 14 `*_LUA` scripts in `services/ingestion/src/ingestion/` use explicit `KEYS[]` (zero dynamic key construction or `KEYS`/`SCAN` wildcards). All 13 `{acct:<id>}`-scoped scripts share the `{acct:<canonical_account_id>}` hash-tag; `_RESET_FENCED_LUA` targets legacy M2 `feat:acct:*` / `vel:acct:*` / `dist:acct:*` / `seen:txn:*` keys for recovery resets. *(Note: the live REST path `routes.py:220` currently still calls `online_features.update()`, which executes the legacy M2 `online_features.SCRIPT` / `_FENCED_SCRIPT`.)*

| Lua Script (`Source`) | `KEYS[]` Passed by Python | Actual `KEYS[]` Accessed in Lua & Mutations | Same `{acct}` Slot? |
|---|---|---|---|
| `INSTALL_FENCE_LUA` (`redis_fencing.py:111`) | `KEYS[1..2]`: `lock`, `ptr` | Reads `lock`, `ptr`; writes `ptr.fencing_gen`, `ptr.owner_token` (`new_gen > cur_gen`); no `DEL` | Yes |
| `STAGE_PENDING_LUA` (`redis_fencing.py:151`) | `KEYS[1..6]`: `lock`, `ptr`, `seen:<txn_id>`, `gen:<g>:meta`, `pending`, `pending_txns` | Reads `lock`, `ptr`, `meta`, `pending`, `pending_txns`, `seen`; writes `pending`, `pending_txns`, `seen` (`EX 8d`); no `DEL` | Yes |
| `RESERVE_GENERATION_LUA` (`redis_generations.py:206`) | `KEYS[1..12]`: `lock`, `ptr`, `meta`, `feat`, `pending`, `pending_txns`, `readers`, `vel:1m..30d` | Reads `lock`, `ptr`, `EXISTS` on `KEYS[3..12]`; writes `meta` (`build_status=ALLOCATED`, digest/counts); no `DEL` | Yes |
| `PUBLISH_GENERATION_LUA` (`redis_generations.py:284`) | `KEYS[1..4]`: `lock`, `ptr`, `new_meta`, `old_meta` (`__none__` on cold start) | Reads `lock`, `ptr`, `new_meta`, and `old_meta` (`KEYS[4]` when `expected_prior_gen != ""`); writes `new_meta=ACTIVE -> ptr.active_gen=<new> -> old_meta=RETIRED`; no `DEL` | Yes |
| `READ_ACTIVE_FEATURES_LUA` (`redis_reader.py:35`) | `KEYS[1..8]`: `ptr`, `meta`, `feat`, `vel:1m..30d` | Read-only: reads `ptr`, `meta`, `feat`, score-bounded `ZRANGEBYSCORE` on `vel:*`; no writes/deletes | Yes |
| `ACQUIRE_READ_GEN_LUA` (`redis_lifecycle.py:74`) | `KEYS[1..3]`: `ptr`, `meta`, `readers:<g>` | Reads `ptr`, `meta`, `readers:<g>`; `ZADD readers:<g>` (`srv_now_ms + ttl_ms`); no `DEL` | Yes |
| `RENEW_READ_GEN_LUA` (`redis_lifecycle.py:116`) | `KEYS[1..3]`: `ptr`, `meta`, `readers:<g>` | **Accesses `KEYS[2..3]` only** (`KEYS[1]` `ptr` bound but not read); checks `meta`, `readers:<g>` score & grace; `ZADD readers:<g>` | Yes |
| `RELEASE_READ_GEN_LUA` (`redis_lifecycle.py:165`) | `KEYS[1..3]`: `ptr`, `meta`, `readers:<g>` | **Accesses `KEYS[3]` (`readers:<g>`) only** (`KEYS[1..2]` unused); `ZREM readers:<g>` | Yes |
| `CLEANUP_GENERATION_LUA` (`redis_lifecycle.py:188`) | `KEYS[1..12]`: `cleanup_lock:<g>`, `ptr`, `meta`, `readers:<g>`, `feat`, `pending`, `pending_txns`, `vel:1m..30d` | Reads `cleanup_lock`, `ptr` (read-only), `meta`, `readers`; prunes expired `readers`; if `ZCARD == 0` atomically `DEL`s `KEYS[1]` + `KEYS[3..12]` | Yes |
| `RETIRE_ABANDONED_GENERATION_LUA` (`redis_lifecycle.py:268`) | `KEYS[1..4]`: `lock`, `ptr`, `meta`, `readers:<g>` | Reads `lock`, `ptr`, `meta`, `readers` (when `ACTIVE`); writes `meta.build_status=RETIRED` | Yes |
| `CLEAR_DANGLING_ACTIVE_PTR_LUA` (`redis_lifecycle.py:344`) | `KEYS[1..3]`: `lock`, `ptr`, `old_meta` | Reads `lock`, `ptr`, `old_meta` (`EXISTS`/`TYPE`); sets `ptr.active_gen=''` when `old_meta` absent | Yes |
| `_RELEASE_LOCK_LUA` (`locks.py:14`) | `KEYS[1]`: `lock` | Reads `lock`; `DEL lock` if `GET == token` | Yes (1 key) |
| `_RENEW_LOCK_LUA` (`locks.py:21`) | `KEYS[1]`: `lock` | Reads `lock`; `PEXPIRE lock` if `GET == token` | Yes (1 key) |
| `_RESET_FENCED_LUA` (`recovery.py:29`) | `KEYS[1]`: `lock_key`; `KEYS[2..N]`: explicit `target_keys` | Reads `KEYS[1]`; `DEL`s `KEYS[2..#KEYS]` when `GET lock_key == lock_token` | Legacy M2 keys (no `{acct}` tag) |

- **Generation Materialization Workflow (Supersedes Documented `FLUSH_GROUP`):** No `FLUSH_GROUP` Lua script exists. Generation materialization uses: (1) `_fetch_pg_generation_snapshot` (PG `REPEATABLE READ` snapshot), (2) `RESERVE_GENERATION_LUA` (`ALLOCATED`), (3) Python `build_and_verify_generation` (`BUILDING`, bounded 500-item batches), (4) `_verify_materialized_generation_in_redis` (`VERIFYING -> READY`), and (5) `PUBLISH_GENERATION_LUA` (`ACTIVE`).
- **Lua Atomicity vs. Partial-Failure Safety (C3 — No Lua Rollback):** Redis Lua execution is **atomic against concurrent Redis commands**, **not** transactional with rollback (if a script errors after an earlier write, Redis does not undo earlier writes). Therefore, every mutating script **must**:
  1. **Validate All Preconditions Before First Write:** Check key `EXISTS` / `TYPE` (`hash` for `ptr`/`meta`/`feat`, `zset` for `vel:*`/`readers:*`, `set` for `pending_txns`), `GET lock == lock_token` & `tonumber(ptr.fencing_gen) == G_new` (or `cleanup_lock:<g> == cleanup_token`), `meta.build_status`, `ptr.active_gen`, and numeric `ARGV` bounds before issuing any write/delete.
  2. **Order Mutations Safely & Recover Partial Writes:** Write target-generation keys before pointer keys (`PUBLISH_GENERATION_LUA` sets `gen:<new>:meta = ACTIVE` -> `ptr.active_gen = <new>` -> `gen:<old>:meta = RETIRED`, never retiring `<old>` before `ptr` switches). If a runtime error occurs mid-script after earlier writes: `INSTALL_FENCE_LUA` retries idempotently with higher `G_new`; `STAGE_PENDING_LUA` leaves PG `PENDING_PROJECTION` authoritative for retry/rebuild; `PUBLISH_GENERATION_LUA` leaves `<g_old>` `ACTIVE` (if `ptr` unswapped) for reconciliation or Section 8.5 rebuild of `<g_next>` from PG; `CLEANUP_GENERATION_LUA` deletes `cleanup_lock:<g>` and all 10 generation keys in one atomic `DEL` command (`ptr`/`lock`/`seen:*` untouched).

---

## 9. Decision E — Authoritative Timestamp Protocol & Strict PIT (`IMPLEMENTED — NOT YET WIRED INTO LIVE API`)

### 9.1 Authoritative 14-Case Decision Table (`ADMIT_EVENT` — Phase 3 Contract)
> [!NOTE]
> **Runtime Boundary:** The 14-case `ADMIT_EVENT` protocol below is **implemented** and **unit/PG-tested** in `commit_groups.admit_with_group_lifecycle` (`services/ingestion/src/ingestion/commit_groups.py:182-389`), **but is not yet wired into the live REST API**: `routes.py:130-133` defaults `ENABLE_M3_ADMISSION=false` (`store.store()`) and when `true` invokes Phase 2 `PgStore.admit_event()` (`persistence.py:434`), while `routes.py:220` continues to call `online_features.update()`.

`active_frontier_ts = max(committed_ts, sealing_ts, open_ts)` (excludes `deferred_max_ts` because deferred rows have not yet entered an active/sealed group). All Phase 3 `commit_groups` paths execute `ADMIT_EVENT` under PG `FOR UPDATE` in strict precedence order:
1. Duplicate `txn_id` (`compare_canonical_fields()` -> `409` on conflict; else preserve original).
2. Cold start (`active_frontier_ts IS NULL` and `deferred_min_ts IS NULL`) -> create `OPEN` at `ts`.
3. `ts < active_frontier_ts` -> terminal `SKIPPED_LATE`.
4. `ts == committed_ts` or `ts == sealing_ts` -> terminal `SKIPPED_LATE`.
5. `ts == open_ts` -> join `OPEN` (`PENDING_PROJECTION`).
6. `ts > open_ts` -> freeze `OPEN -> SEALING`, defer `ts` (`DEFERRED_ASSIGNMENT`).
7. `ts > sealing_ts` (while `SEALING` exists, `open_ts IS NULL`) -> defer `ts` (`DEFERRED_ASSIGNMENT`; drains in ascending `(occurred_at, admission_seq, txn_id)` order).
8. `ts > committed_ts` (`open_ts IS NULL` and `sealing_ts IS NULL`):
   - **8a.** `deferred_min_ts IS NULL` or `ts < deferred_min_ts` -> create `OPEN` at `ts` (`PENDING_PROJECTION`).
   - **8b.** `deferred_min_ts IS NOT NULL` and `ts >= deferred_min_ts` -> **must not** create `OPEN` at `ts`; atomically execute `DRAIN_OLDEST_DEFERRED` (`OPEN G(deferred_min_ts)` with all `deferred_min_ts` rows `-> PENDING_PROJECTION`), then evaluate `ts` against `open_ts = deferred_min_ts` (`ts == deferred_min_ts` joins `OPEN`; `ts > deferred_min_ts` freezes `OPEN -> SEALING` and defers `ts` as `DEFERRED_ASSIGNMENT`).

| Case (Preconditions & State) | Outcome | Group Assignment | Ledger Transition | Eligible? | Late? |
|---|---|---|---|---|---|
| **1. No checkpoint & no pending/deferred group** | Create `OPEN` at `ts` | Immediate (`OPEN`) | `-> PENDING_PROJECTION` | Yes | No |
| **2. `ts < committed_ts`** | Terminal late | `NULL` | `-> SKIPPED_LATE` | No | **Yes** |
| **3. `ts == committed_ts`** | Terminal late | `NULL` | `-> SKIPPED_LATE` | No | **Yes** |
| **4a. `ts > committed_ts`, no `OPEN`/`SEALING`, (`deferred_min_ts IS NULL` or `ts < deferred_min_ts`, e.g. `C(119)`)** | Create `OPEN` at `ts` | Immediate (`OPEN`) | `-> PENDING_PROJECTION` | Yes | No |
| **4b. `ts > committed_ts`, no `OPEN`/`SEALING`, `ts == deferred_min_ts` (e.g. `C(120)` with `A(120)` deferred)** | `DRAIN_OLDEST_DEFERRED` creates `OPEN(120)`; `ts` joins `OPEN` | Immediate (`OPEN`) | `A, C -> PENDING_PROJECTION` | Yes | No |
| **4c. `ts > committed_ts`, no `OPEN`/`SEALING`, `ts > deferred_min_ts` (e.g. `C(125)` with `A(120), B(130)` deferred)** | `DRAIN_OLDEST_DEFERRED` creates `OPEN(120)`, freezes `OPEN -> SEALING`; defer `ts` | `A -> G(120) SEALING`; `C -> DEFERRED_ASSIGNMENT` | `A -> PENDING_PROJECTION`; `C -> DEFERRED_ASSIGNMENT` | Yes | No |
| **5. `ts == open_ts` (even if `B(130)` deferred)** | Join `OPEN` (`ts == open_ts == active_frontier_ts`) | Immediate (`OPEN`) | `-> PENDING_PROJECTION` | Yes | No |
| **6. `open_ts < ts` (e.g. `125` or `130` while `G2(120)` `OPEN`)** | Freeze `OPEN -> SEALING`; defer `ts` | `DEFERRED_ASSIGNMENT` | `-> DEFERRED_ASSIGNMENT` | Yes | No |
| **7. `ts == sealing_ts`** | Terminal late (`SEALING` closed) | `NULL` | `-> SKIPPED_LATE` | No | **Yes** |
| **8. `ts > sealing_ts` (no `OPEN` group, e.g. `130`)** | Defer `ts` | `DEFERRED_ASSIGNMENT` | `-> DEFERRED_ASSIGNMENT` | Yes | No |
| **9. `ts == deferred_min_ts` (while `SEALING`, no `OPEN`)** | Defer `ts` alongside existing `DEFERRED` | `DEFERRED_ASSIGNMENT` | `-> DEFERRED_ASSIGNMENT` | Yes | No |
| **10. `sealing_ts < ts < deferred_min_ts` (while `SEALING`)** | Defer `ts` (drains **before** `deferred_min_ts`) | `DEFERRED_ASSIGNMENT` | `-> DEFERRED_ASSIGNMENT` | Yes | No |
| **11. `ts > deferred_max_ts` (while `SEALING`)** | Defer `ts` | `DEFERRED_ASSIGNMENT` | `-> DEFERRED_ASSIGNMENT` | Yes | No |
| **12. Simultaneous admission & drain** | Serialized by PG `FOR UPDATE` | Drain runs first or admission runs `DRAIN_OLDEST_DEFERRED` / defers | Per Cases 4a–11 | Yes | Per frontier |
| **13. Duplicate `txn_id` retry** | `compare_canonical_fields()` (`409` on mismatch) | Preserve original | Unchanged | Original | Original |
| **14. Redis rebuild in progress** | `admit_with_group_lifecycle` serializes via PG `FOR UPDATE`; `recover_account_generation` uses Redis `fenced_account_lock` + PG `REPEATABLE READ` snapshot & `checkpoint_seq` re-check *(Phase 3 does not acquire Redis `account_lock`)* | Evaluated normally under PG `FOR UPDATE` | Per Cases 1–13 | Per Cases 1–13 | Per Cases 1–13 |

### 9.2 Completeness Limitation
This is an **explicit late-event exclusion policy** based on `active_frontier_ts = max(committed_ts, sealing_ts, open_ts)`: without an upstream watermark, any event arriving with `ts < active_frontier_ts` or `ts == committed_ts` / `ts == sealing_ts` is terminally `SKIPPED_LATE`. Pre-closure `DEFERRED_ASSIGNMENT` rows are never downgraded to `SKIPPED_LATE` and never bypassed by newer arrivals (`ts >= deferred_min_ts` with no `OPEN`/`SEALING` group triggers `DRAIN_OLDEST_DEFERRED` before admitting `ts`), draining strictly atomically by `occurred_at` in `(occurred_at ASC, admission_seq ASC, txn_id ASC)` order.

---

## 10. Decision E.2 — Unified 26-Scenario Lifecycle & Failure Matrix (`PROPOSED`)

| # | Scenario | Initial PG / Redis | Crash / Trigger | Recovery & Permitted Final State (Forbidden Outcome) |
|---|---|---|---|---|
| **1** | PG Txn 2 fails/rolls back during seal | `SEALING` / `<g_old>` `ACTIVE` | PG seal error | Phase 2 never runs; `<g_old>` stays `ACTIVE` & untouched *(Forbids exposing uncommitted state)* |
| **2** | PG Txn 2 commits; `PUBLISH_GENERATION` or response fails | `COMMITTED` / `<g_old>` `ACTIVE` | Network/Redis drop | Section 8.5 sees PG `COMMITTED` (`seq+1`), builds `<g_new>` without re-applying `COMMITTED`, publishes via `PUBLISH_GENERATION` *(Forbids re-applying / lost visibility)* |
| **3** | Stale worker during PG->Redis fence | `G+1` / `INSTALL_FENCE` | W1 resumes | Lua rejects `W1.lock_token`/`W1.G`; PG rejects `G` *(Forbids stale publish)* |
| **4** | Generation materialization / `pending` mismatch | PG authoritative / `<g_new>` `VERIFYING` | `_verify_materialized_generation_in_redis` (`pending`/`pending_txns` key-set & count, `feat`, `vel:*`, SHA-256 digest, empty `readers:<g>`, `checkpoint_seq` & `fencing_generation` re-check) | Abort `<g_new>` -> mark `<g_new>` `RETIRED`; `<g_old>` stays `ACTIVE` until `PUBLISH_GENERATION_LUA` succeeds *(Forbids replacing `<g_old>` on mismatch)* |
| **5** | Admission races with `OPEN -> SEALING` | `OPEN` / `OPEN` | Concurrent `ts > open_ts` | PG `FOR UPDATE` serializes; `ts > open_ts` becomes `DEFERRED_ASSIGNMENT` *(Forbids `SEALING` mutation)* |
| **6** | Duplicate `txn_id` retry | Any / Any | Retry | `compare_canonical_fields()` (`409` on conflict); else idempotent *(Forbids double-count)* |
| **7** | Rebuild crash before `ptr` swap | Authoritative / `:gen:{new}` `BUILDING` | Crash | `ptr` stays on old gen; next recovery uses fresh `gen_2` *(Forbids half-built read)* |
| **8** | Rebuild crash after `ptr` swap | Authoritative / `ptr=new` | Crash | `ptr` points to `READY->ACTIVE` gen *(Forbids rollback to stale)* |
| **9** | Two recovery workers compete | `G` / `ptr` | Takeover | Higher `(G, lock_token)` wins; loser rejected *(Forbids split-brain)* |
| **10** | Canonical payload / digest mismatch during build | PG canonical / Corrupted `<g_new>` | `_verify_materialized_generation_in_redis` SHA-256 `canonical_digest` check | Abort `<g_new>` -> mark `<g_new>` `RETIRED`; `<g_old>` remains `ACTIVE` until publication succeeds *(Forbids corrupt `READY`)* |
| **11** | Section 8.1/9.1 `ts == sealing_ts` | `SEALING` / `SEALING` | Arrival `ts == sealing_ts` | Unified Rule 7 -> terminal `SKIPPED_LATE` *(Forbids `SEALING` admission)* |
| **12** | Two `OPEN`-group or `OPEN`+`SEALING` creation attempts | `OPEN` or `SEALING` exists / Any | Concurrent Txn 1 | `uq_bcg_one_open_per_acct` + trigger + `FOR UPDATE` blocks second `OPEN` or `(1 OPEN, 1 SEALING)` *(Forbids 2 `OPEN` or `OPEN`+`SEALING`)* |
| **13** | Two `SEALING` transitions | `SEALING` exists / Any | Concurrent seal | `uq_bcg_one_sealing_per_acct` + `FOR UPDATE` blocks second *(Forbids 2 `SEALING` groups)* |
| **14** | Cross-account group assignment | `acct_1` vs `acct_2` | Buggy insert | Composite FK `(group_id, account_id)` rejects *(Forbids cross-account leak)* |
| **15** | Admission racing deferred drain | `DEFERRED` / `SEALING` or no `OPEN`/`SEALING` | Concurrent arrival | `FOR UPDATE` serializes drain & admission; `ts >= deferred_min_ts` runs `DRAIN_OLDEST_DEFERRED` first *(Forbids stranded `NULL` & queue bypass)* |
| **16** | Equal `occurred_at`, diff `admission_seq` | `OPEN` / `OPEN` | Concurrent same `ts` | Both join same `OPEN` group; drained deterministically *(Forbids intra-group PIT leak)* |
| **17** | `STAGED_PENDING` PG ack fails | `PENDING_PROJECTION` / Staged | PG ack error | Stays `PENDING_PROJECTION`; reconciled on flush *(Forbids lost txn)* |
| **18** | Redis staging lost after PG `STAGED_PENDING` | `STAGED_PENDING` / Lost | Redis eviction | Pre-flush / recovery rebuilds from PG *(Forbids silent drop)* |
| **19** | Stale gen publisher after newer fence | `G+1` / `ptr.G=G+1` | W1 `PUBLISH_GENERATION` | Lua rejects `W1.G` & `W1.tok` *(Forbids stale `ptr` overwrite)* |
| **20** | Reader lease expires while reading | Authoritative / `RETIRED` | R1 pauses `> 5s` | `RENEW_READ_GEN` rejected; R1 aborts & retries `gen_B` *(Forbids use-after-delete)* |
| **21** | Reader renewal racing cleanup | Authoritative / `RETIRED` | Concurrent Lua | Atomic Lua serializes `RENEW` vs `CLEANUP` *(Forbids deleting pinned gen)* |
| **22** | Cleanup worker loses its fence | Authoritative / `cleanup_lock` | Lease expiry | `CLEANUP_GENERATION` checks `cleanup_lock == tok` *(Forbids unauthorized delete)* |
| **23** | Redis Cluster `CROSSSLOT` risk | Any / Multi-key Lua | Cluster mode | All account keys share `{acct:<id>}` hash tag *(Forbids `CROSSSLOT`)* |
| **24** | Partial generation digest mismatch | Authoritative / `VERIFYING` | Corrupt batch | Digest fails -> mark `RETIRED`, retry fresh gen *(Forbids corrupt `READY`)* |
| **25** | Reader acquisition concurrent with retirement | Authoritative / `ptr` swap | Concurrent Lua | `ACQUIRE_READ_GEN` pins `ptr.active_gen` atomically *(Forbids pinning `RETIRED`)* |
| **26** | Recovery takeover during gen construction | `G` / `BUILDING` | W2 takes over | W2 increments `G+1`; W1's `PUBLISH_GENERATION` fails *(Forbids orphan publish)* |

---

## 11. Redis Retention and Memory Semantics (`PROPOSED — AWAITING USER APPROVAL`)

- **Sorted-Set Pruning Timing & Read Isolation:** Redis `EXPIRE` deletes whole keys on inactivity, **not** individual expired ZSET members. Generation builds (`build_and_verify_generation`) populate `vel:*` from the PG `REPEATABLE READ` snapshot with key TTLs (`8d` on `1m/1h/24h/7d`, `31d` on `30d`), and `READ_ACTIVE_FEATURES_LUA` (`ZRANGEBYSCORE` `(t - window, t)` on read) enforces `event_timestamp > current_timestamp - window_seconds` (`30 * 86400` for `vel:30d`, matching `stage_3_4_2_features.py` L140–L143), guaranteeing expired members **never** affect reads.
- **Timestamp Reference & Clock-Skew / Future Events (`OWN-01` / `IMPL-02`):** All window bounds use the evaluated transaction's UTC `occurred_at` (never wall-clock `NOW()`). Base `TransactionIn` (`services/ingestion/src/ingestion/schemas.py`) requires timezone-aware `ts` (rejecting naive timestamps) and normalizes accepted timestamps to `timezone.utc`; `TransactionIngestRequest(TransactionIn)` (used on `POST /api/v1/transactions`) enforces **`MAX_FUTURE_SKEW = 300 seconds` (`5 minutes`)**, rejecting `ts > now_utc + 300s` with HTTP `422` (`ts == now_utc + 300s` accepted) so a skewed future timestamp cannot poison `active_frontier_ts`. Historical database reconstruction (`PgStore._fetch_transaction`) and recovery (`_fetch_api_transactions`) use base `TransactionIn` and are **not** subject to the external wall-clock future-skew restriction.
- **TTLs & Eviction Recovery:** Short-window ZSETs (`1m/1h/24h/7d`) and `seen:<txn_id>` use `8d` TTL; `vel:30d` and `feat` use `31d` TTL; `RETIRED` generations are cleaned up after `10s` grace + `ZCARD == 0` (Section 8.6). These TTLs are logical expiration bounds, **not** memory-capacity guarantees: under local Compose `--maxmemory 512mb --maxmemory-policy allkeys-lru` (`docker-compose.yml` L65), Redis can evict keys before TTL expiry under memory pressure; PG `transactions` retains `>= 31d` hot so any eviction triggers Section 8.5 generation rebuild from PG. Redis memory sizing under `maxmemory 512mb` remains unbenchmarked for `B2`.

---

## 12. Missing-Value & Schema Versioning Contracts (`OWN-02` APPROVED — 2026-12-04)

- **Missing vs. Explicit `null`, Approved Legacy Fallbacks & Non-Finite Rejection:**
  - **Missing History = `np.nan` / JSON `null`:** `amount_to_prior_mean_ratio`, `amount_to_prior_max_ratio`, `prior_amount_std`, and `prior_amount_mean_30d` (B2) map empty history to `np.nan` internally and `null` on JSON wire (`train_xgboost` `tree_method="hist"` and `train_lightgbm` route `np.nan` natively).
  - **Approved Legacy Fallbacks (`OWN-02`, preserved consistently across training, offline, and online paths):** `amount_zscore = 0.0` (`w_count < 2` or zero variance), `seconds_since_prev = -1.0` (first transaction / no `last_ts`), `prior_velocity_ratio_1h_to_7d = 0.0` (7-day denominator is `0`), and `device_id=None -> 0.0` for `device_accounts_7d` and `distinct_devices_24h` (§16 #1).
  - **Non-Finite Rejection:** `ScoreRequest` (`services/transaction_scorer/src/schemas.py`) and `validate_and_build_feature_df` reject `+/-inf` (`math.isinf`) in feature values while converting JSON `null` (`None`) to `NaN` for supported missing-history features (note: direct Python `float("nan")` is not rejected by `math.isinf`). `Calibrator.transform()` (`ml/src/aegis_ml/models/calibration.py`) rejects all non-finite scores (`np.isfinite`), including `NaN` and `+/-inf`.
- **Schema, Column & Ordering Enforcement:** Extend `feature_manifest()` and `registry.py` (`model/columns.json`) with `feature_schema_version`, ordered `features`, `frequency_encoding_sha256`, and semantic `manifest_sha256`. Section 7.3 fails closed on any missing required column, unknown extra feature, feature-order mismatch, or `feature_schema_version` / `manifest_sha256` mismatch.

---

## 13. M2/M4 Responsibility Boundaries (`RECONCILED`)

| Responsibility | Owner | Status |
|---|---|---|
| Request validation (`TransactionIngestRequest` `MAX_FUTURE_SKEW = 300s`), `TransactionIn`, PG persistence, duplicate detection | **M2 Ingestion** (`services/ingestion/`) | **Wired into current runtime** *(Unit-tested; live PG integration unverified)* |
| Phase 2 admission (`PgStore.admit_event`, `ENABLE_M3_ADMISSION`) & legacy Redis update (`online_features.update`) | **M2 Ingestion / Feature Store** (`persistence.py`, `routes.py`, `online_features.py`) | **Wired into current runtime** *(`ENABLE_M3_ADMISSION` defaults to `false` -> `store.store()`; `online_features.update()` runs at `routes.py:220`)* |
| Phase 3–6 group lifecycle (`admit_with_group_lifecycle`, `seal_sealing_group_and_drain`), fenced Redis generation build/publish/cleanup (`redis_fencing.py`, `redis_generations.py`, `redis_lifecycle.py`) | **M3 Lifecycle & Generation Store** (`commit_groups.py`, `redis_*.py`) | **Implemented but not wired into current runtime** *(Unit/FakeRedis-tested; live PG/Redis & Cluster integration unverified)* |
| Offline PIT feature matrix, training, calibration, MLflow `champion`/`challenger` | **M3 Training** (`ml/src/aegis_ml/`) | **Implemented** *(Unit-tested; `CONFIRMED-MED-01` reporting clarification open)* |
| Feature-vector assembly (`null -> NaN`), `frequency_encoding.json`, `champion` + shadow `challenger` inference, isotonic calibration, rules, `risk_assessments` | **M4 `transaction_scorer`** (`services/transaction_scorer/`, `routes.py:232-270`) | **Wired into current runtime** *(via `ENABLE_M4_SCORING`; unit-tested; live DB/Redis & `< 200ms` p95 benchmark unverified)* |
| Alert deduplication & case management | **M4 `alert_orchestrator` / `case_api`** | **Proposed / deferred** (scaffold only) |

---

## 14. Rejected Alternatives and Reasons
- **Benchmark-only IEEE-CIS fields (`F01`, `V*`, `C*`, `D*`, `M*`, `card2/3`):** Rejected; unavailable in production or Vesta-specific.
- **`benchmark_entity_id` in production:** Rejected; unverified IEEE-CIS composite proxy.
- **Global `KEY_TTL_S = 31d`:** Rejected; bloats `seen:txn:*` and short-window ZSETs.
- **Micro-batch watermarking on synchronous REST:** Rejected; adds latency against `< 200 ms` p95 target.
- **Sentinel defaults (`-1.0` / `0.0`) for undefined `B3`/`B4`/`F03`:** Rejected; conflates cold-start with valid zero variance or zero ratio.

---

## 15. Consequences, Security, Migrations & Acceptance Criteria
- **Trade-offs:** Preserves synchronous REST hot-path without artificial buffering while eliminating equal-timestamp leakage and TTL state loss; increases Lua/PG ledger complexity (`behavioral_projection_ledger`, `behavioral_commit_groups`, `account_behavioral_state`).
- **Security:** Excludes `DeviceInfo` PII strings; retains `X-Service-Key` and `Decimal` wire validation; `MAX_PENDING_GROUP` bounds memory under equal-timestamp bursts.
- **Migrations:** `m2_0004` (`account_behavioral_state`, `behavioral_commit_groups`, `behavioral_projection_ledger` + triggers/indexes), Redis Lua + `recovery.py` (`31d`/generation rebuild/atomic read/reader pinning), `definitions.py` v2 + `registry.py` semantic `manifest_sha256`, M4 `transaction_scorer`.
- **Acceptance Criteria:**
  - `test_m2_parity.py` passes (`check_exact=True` / `1e-9`) across equal-ts bursts, 30d boundaries, ZSET pruning, and Welford `B3` parity.
  - Admission/drain suite covers all `ADMIT_EVENT` cases (`1`–`14`, including `4a`/`4b`/`4c`), the `100 / 120 / 130 / 119 / 125 / 130` sequence, admission-first vs. drain-first concurrency, equal-timestamp concurrent admission, drain rollback, lost-response recovery, and Redis rebuild during concurrent admission.
  - Reader/cleanup suite verifies `ACQUIRE_READ_GEN` / `RENEW_READ_GEN` expiry vs. `CLEANUP_GENERATION` races and atomic `READ_ACTIVE_FEATURES` retry on pointer swap.
  - Redis key-slot & Cluster suite validates `CRC16("acct:<id>") mod 16384` slot uniformity, explicit `KEYS[]` (zero undeclared dynamic keys/wildcards) for every Lua script, Standalone Redis integration, and Redis Cluster (`CROSSSLOT`-free) compatibility.
  - Recovery/digest suite verifies canonical payload, gap-free `admission_seq` (no `nextval()`), `checkpoint_seq` projection sequence, and 9-key SHA-256 generation digest + empty `readers:<g>` verification across cold-cache hydration, PG Txn 2 rollback (zero uncommitted visibility), and generation-isolated rebuilds.
  - Currency & Lua safety suite verifies single-currency `422` fail-closed rejection, `(1 OPEN, 1 SEALING)` trigger rejection, and Lua precondition/type checks under simulated mid-script failures.
  - M4 `transaction_scorer` meets `< 200 ms` p95 target under load & Redis-memory benchmark and enforces fail-closed schema/manifest/missing-value checks.
  - Model passes **all unchanged M3 promotion gates** (`Recall@1%FPR >= 0.50`, `PR-AUC >= 0.60`, `lift_over_rules >= 0.30` — i.e., `30%` relative improvement `(model_recall - baseline_recall) / baseline_recall` per `OWN-03`, `ECE <= 0.05`, `Typology >= 0.80` @ `min_share=0.30`, `Challenger margin >= 0.02`; historical `3.0` references are non-authoritative).

---

## 16. Unresolved Questions & Approval Status
1. **B2 Extended Manifest Activation (`APPROVED — 2026-12-04`):** Retain `mvp_prod_v2_core` (`23` features, `core_train`) unchanged, and activate the separately versioned `mvp_prod_v2_extended` (`26` features, `extended_train`) contract appending `prior_txn_count_30d`, `prior_amount_sum_minor_30d`, and `prior_amount_mean_30d` (major currency units, `NaN` on empty history). Both online (`vel:30d` via `READ_ACTIVE_FEATURES_LUA`) and offline (`stage_3_4_2_features.py`) evaluate the 30-day strictly prior window $(t - 30\text{d}, t)$ at exact microsecond (`ts_us`) precision. Device missingness (`device_id=None` -> `0.0` in `device_accounts_7d` and `distinct_devices_24h`) remains unchanged; resolving missing-device vs. zero-prior-device ambiguity is deferred as a separate future modelling/contract decision.
2. Should multi-currency accounts enforce single-currency per `account_id`, partition behavioral state by `(account_id, currency)`, or normalize via an FX rate table? *(Single-currency per `account_id` with exponent `e=2` remains enforced.)*
3. Will upstream payment gateways provide `card_network`, `card_type`, `device_type`, `email_domain`, `region`, or should M3 retrain strictly on `mvp_prod_v2_*`?
4. Will M4 v1 launch on synchronous REST (`services/ingestion/`) or wait for Kafka (`txn.raw`)?

**Approval Status:** **`MVP_PROD_V2_CORE` & `MVP_PROD_V2_EXTENDED` (B2) APPROVED — REMAINING SOURCE/MULTI-CURRENCY QUESTIONS OPEN**

---

## Appendix A: Architecture, Lifecycle, Drain, Publication & Reader Diagrams

### A. Proposed Production Architecture
```mermaid
flowchart LR
    Client["Payment Gateway / API"] -->|"POST /api/v1/transactions"| Ing["M2 Ingestion (FastAPI, Existing)"]
    Ing -->|"Validate Decimal + tz-aware ts"| Val["TransactionIn Schema (Existing)"]
    Val -->|"PG Txn 1 (FOR UPDATE)"| PG["PostgreSQL: transactions + projection_ledger (Implemented m2_0004)"]
    PG -->|"PG Txn 2 ACID Seal + Drain"| PGState["PostgreSQL: account_behavioral_state + commit_groups (Implemented, unwired)"]
    Ing -->|"account_lock + INSTALL_FENCE"| Redis["Redis: af:{acct:id}:ptr + :gen:{g} (Implemented, unwired)"]
    PGState -.->|"Verified Generation Rebuild & ptr Swap"| Redis
    Redis -->|"Atomic READ_ACTIVE_FEATURES Lua (null for NaN)"| Scorer["M4 transaction-scorer (Wired via ENABLE_M4_SCORING)"]
    MLflow["MLflow Registry: champion / challenger (Existing)"] -->|"schema_ver + manifest_sha256 + feature_names"| Scorer
    Scorer -->|"Blended Score + Decision"| Alerts["M4 alert-orchestrator & case-api (Proposed / deferred)"]
    PG -->|"Replay SEALING/OPEN/DEFERRED"| Rec["M2 recovery.py (Existing, Extended)"]
    Rec --> Redis
```

### B. State Lifecycle
```mermaid
stateDiagram-v2
    [*] --> LockAndFence: Acquire account_lock + PG fencing_gen + Redis INSTALL_FENCE
    LockAndFence --> PGTxn1: PG Txn 1 (FOR UPDATE) ADMIT_EVENT
    PGTxn1 --> CacheCheck: Check ptr & :gen:{active} + fencing_gen
    CacheCheck --> GenRebuild: Mismatch/loss -> build :gen:{new} -> VERIFYING -> READY -> ptr swap
    GenRebuild --> EvalTS
    CacheCheck --> EvalTS: Consistent cache hit
    EvalTS --> RejectDup: seen or pending_txns or PG COMMITTED -> return dup
    EvalTS --> LateEvent: ts < active_frontier_ts or in SEALING/COMMITTED -> SKIPPED_LATE
    EvalTS --> DrainFirst: no OPEN/SEALING & ts >= deferred_min_ts -> DRAIN_OLDEST_DEFERRED
    DrainFirst --> StageSameTS: ts == deferred_min_ts -> join OPEN(deferred_min_ts)
    DrainFirst --> FreezeAndDefer: ts > deferred_min_ts -> freeze OPEN->SEALING, defer ts
    EvalTS --> StageSameTS: ts == open_ts (or ts < deferred_min_ts) -> score from committed_state, stage
    EvalTS --> VerifySet: SEALING group -> exact set + payload check vs PG ledger
    VerifySet --> GenRebuild: Mismatch -> rebuild from PG
    VerifySet --> SealAndDrain: Match -> PG Txn 2 ACID seal + drain -> Phase 2 materialize :gen:{new} + PUBLISH_GENERATION
    StageSameTS --> ReleaseLock
    FreezeAndDefer --> ReleaseLock
    SealAndDrain --> ReleaseLock
    LateEvent --> ReleaseLock
    RejectDup --> ReleaseLock
    ReleaseLock --> [*]: Release account_lock
```

### C. Deferred Admission & Drain Flow
```mermaid
sequenceDiagram
    participant W as Worker (under PG FOR UPDATE)
    participant PG as PostgreSQL (behavioral_commit_groups / ledger)
    W->>PG: Txn 1: T1 is OPEN, B(T2 > T1) arrives
    PG-->>W: Freeze T1 -> SEALING (expected_member_count=COUNT), insert B as DEFERRED_ASSIGNMENT
    Note over PG: Concurrent C(T2) sees SEALING -> also DEFERRED_ASSIGNMENT
    W->>PG: Txn 2: Seal T1 -> COMMITTED (seq+1) & drain min(T2) DEFERRED -> new OPEN G2(T2)
    Note over W,PG: Queue-Bypass Guard (no OPEN/SEALING, committed=100, A(120) & B(130) DEFERRED, C(125) arrives)
    W->>PG: Txn 1 (FOR UPDATE): ts >= deferred_min_ts (125 >= 120) -> DRAIN_OLDEST_DEFERRED G2(120) OPEN {A}
    PG-->>W: Freeze G2(120) -> SEALING (count=1), insert C(125) as DEFERRED_ASSIGNMENT
```

### D. Generation Build & Atomic Publication Flow
```mermaid
flowchart LR
    A["ALLOCATED"] -->|"Bounded PG replay"| B["BUILDING"]
    B -->|"Scan batches + SHA-256 canonical_digest"| V["VERIFYING"]
    V -->|"Digest match + PG seq/gen unchanged"| R["READY"]
    V -->|"Mismatch or PG advanced"| X["RETIRED (Aborted)"]
    R -->|"PUBLISH_GENERATION Lua (lock_token + G_new + ptr)"| ACT["ACTIVE"]
    ACT -->|"Superseded by newer gen"| X
```

### E. Reader Pinning & Safe Cleanup Flow
```mermaid
flowchart LR
    Hot["M4 Hot Path"] -->|"Single Atomic Lua"| Read["READ_ACTIVE_FEATURES (no lease race)"]
    Multi["Multi-Step Reader"] -->|"ACQUIRE_READ_GEN Lua"| Pin["Pinned 5s Lease in readers:{gen}"]
    Pin -->|"RENEW_READ_GEN Lua"| Check{"Still ACTIVE or within grace?"}
    Check -- Yes --> Pin
    Check -- "No (rejected)" --> Abort["Abort & Retry ptr.active_gen"]
    Clean["CLEANUP_GENERATION Lua"] -->|"RETIRED + grace >= 10s + ZCARD==0 + cleanup_lock"| Del["Delete cleanup_lock:&lt;g&gt; + 10 gen:&lt;g&gt; keys (ptr/lock/seen untouched)"]
```
