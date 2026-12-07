# AegisFlow M3 — Production Data Readiness & Fraud Signal Validation

**Date:** December 3, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models` @ `6e235602d1dd84723cc378d2df8553255bfd52da`  
**Authoritative Contract:** `docs/adr/0006-m3-production-feature-identity-contract.md` (`mvp_prod_v2_core`, 23 ordered features)

---

## 1. Executive Summary
- **Production Telemetry Availability:** **NOT VERIFIED / BLOCKED.** No real production transaction dataset exists in the repository or local PostgreSQL (`transactions` row count = `2`).
- **Gateway/Metadata Signals (`card_network`, `card_type`, `region`, `email_domain`, `device_type`):** **UNAVAILABLE / EXTERNAL DEPENDENCY.** None of these 5 fields exist in `TransactionIn` (`services/ingestion/src/ingestion/schemas.py:57–70`), `services/ingest_gateway/src/` (empty M1 directory), or `PgStore` admission/persistence.
- **Device Identity (`device_id`):** **PARTIALLY AVAILABLE.** `TransactionIn.device_id` (`UUID | None = None`) is supported and persisted, but optional; actual upstream coverage across `card`/`transfer`/`wallet` channels is **UNKNOWN / NOT VERIFIED**.
- **30-Day Behavioural Aggregates (`B2`):** **DERIVABLE (Deferred by ADR-0006 §16).** PostgreSQL (`redis_generations.py:440–451`) and Redis `vel:30d` + `READ_ACTIVE_FEATURES_LUA` (`redis_reader.py:89–110`) **already materialize and read** the 30-day strictly-prior ZSET window, though `assemble_online_core_vector()` does not currently emit `B2` features.

---

## 2. Repository and Git State Verification
- **Status:** **VERIFIED**
- **Main Repo:** `feature/m3-fraud-models` @ `6e235602d1dd84723cc378d2df8553255bfd52da` (matches expected baseline).
- **Pre-existing Working Tree:** All pre-existing modified/untracked files (`ml/`, `params.yaml`, `artifacts/`, `reports/`, `docs/adr/0006-...`, etc.) remain preserved; zero Git mutations performed.
- **Frozen M2 Worktree (`/Users/hariprasathc/Projects/aegisflow-release-m2`):** Verified untouched at `release/m2` @ `db30d9fc8c457016bb64b39d13797453d8bb74a6`.

---

## 3. Actual Production Transaction Ingestion Architecture
- **Status:** **VERIFIED**
- **Upstream Gateway (`services/ingest_gateway/src/`):** Empty directory (no gateway adapter code exists).
- **Active Ingestion Endpoint:** `POST /api/v1/transactions` in [routes.py](file:///Users/hariprasathc/Projects/aegisflow/services/ingestion/src/ingestion/api/routes.py#L77-L301):
  1. Validates `TransactionIn` ([schemas.py](file:///Users/hariprasathc/Projects/aegisflow/services/ingestion/src/ingestion/schemas.py#L57-L113)).
  2. Persists atomically in PostgreSQL (`store.admit_event(t)` / `store.store(t)`).
  3. Updates Redis M2 online features under `account_lock` (`online_features.update(r, t.feature_input())`).
  4. Reads active Redis generation via `READ_ACTIVE_FEATURES` (`assemble_online_core_vector`) and invokes `transaction_scorer` `/api/v1/score`.
  5. Persists decision into `risk_assessments` (`store.save_risk_assessment`).

---

## 4. Transaction Field Inventory

| Source | Exact Fields | Used by M4 Scoring? |
|---|---|---|
| `TransactionIn` ([schemas.py](file:///Users/hariprasathc/Projects/aegisflow/services/ingestion/src/ingestion/schemas.py#L57-L70)) | `id`, `ts`, `account_id`, `counterparty_id`, `merchant_id`, `device_id`, `ip_id`, `amount`, `currency`, `channel` (`card`/`transfer`/`wallet`) | Yes (`ts`, `account_id`, `device_id`, `amount`, `channel` + `id` for dedup) |
| `transactions` table ([init_db.sql](file:///Users/hariprasathc/Projects/aegisflow/scripts/init_db.sql#L59-L77) + migrations) | `txn_id`, `external_ref`, `account_id`, `counterparty_id`, `channel`, `direction`, `amount`, `currency`, `merchant_mcc`, `country_code`, `device_id`, `ip_address`, `occurred_at`, `ingested_at`, `raw_payload`, `destination_account_id`, `merchant_id`, `ip_id` | `merchant_mcc`, `country_code`, `ip_address`, `direction` are M1-era columns never populated by `TransactionIn` |
| `customers` / `accounts` ([init_db.sql](file:///Users/hariprasathc/Projects/aegisflow/scripts/init_db.sql#L12-L38)) | `customers.country_code`, `customers.kyc_status`, `customers.risk_rating`, `customers.is_pep`, `accounts.account_type` (`current`/`savings`/`card`/`wallet`) | Not read during synchronous M4 scoring |

---

## 5. Candidate Feature Availability Matrix

| Candidate | IEEE-CIS Source | Availability Classification | Repository Evidence |
|---|---|---|---|
| Card network | `card4` | **UNAVAILABLE / EXTERNAL DEPENDENCY** | Absent from `TransactionIn`, `transactions`, `accounts`, `customers` |
| Card type | `card6` | **UNAVAILABLE / EXTERNAL DEPENDENCY** | `accounts.account_type` (`init_db.sql:31-32`) is account-level, not debit/credit card product; absent from `TransactionIn` |
| Region | `addr1` | **UNAVAILABLE / EXTERNAL DEPENDENCY** | `TransactionIn` has no region/country; `customers.country_code` is `CHAR(2)` country only and unused by `routes.py` |
| Email domain | `P_emaildomain` | **UNAVAILABLE / EXTERNAL DEPENDENCY** | Absent from `TransactionIn`, `customers`, `accounts`, `transactions` |
| Device type | `DeviceInfo` | **UNAVAILABLE / EXTERNAL DEPENDENCY** | Absent from `TransactionIn`/DB; raw `DeviceInfo` explicitly rejected as PII by ADR-0006 §14 (`L390`) |
| Device ID | `device_id` | **PARTIALLY AVAILABLE** | `TransactionIn.device_id: UUID \| None = None` (`schemas.py:65`), persisted in `transactions.device_id`; upstream coverage **UNKNOWN** |
| Prior txn count (30d) | Derived (`B2a`) | **DERIVABLE** | `vel:30d` ZSET (`2,592,000s`, `31d` TTL) already built (`redis_generations.py:440-451`) and read (`redis_reader.py:176-198`) |
| Prior amount sum (30d) | Derived (`B2b`) | **DERIVABLE** | `vel:30d` members store `<txn_id>:<amount_minor>` and are returned by `READ_ACTIVE_FEATURES_LUA` (`redis_reader.py:104-110`) |
| Prior amount mean (30d) | Derived (`B2c`) | **DERIVABLE** | `(prior_amount_sum_minor_30d / 100.0) / prior_txn_count_30d` if count > 0 else `NaN` |

---

## 6. Channel-Level Coverage Assessment
- **Status:** **NOT VERIFIED** (no representative production dataset exists).
- **Pipeline Observations:**
  - `TransactionIn.channel` enforces `Literal["card", "transfer", "wallet"]` (`schemas.py:69`), and `counterparty_id` is required only when `channel == "transfer"` (`schemas.py:89-96`).
  - `device_id` (`schemas.py:65`) is optional (`None` allowed) across all three channels; `redis_reader.py:245` maps `device_id=None` silently to `device_accounts_7d = 0.0` (cannot distinguish missing upstream telemetry from a device shared by `0` other accounts).
  - Neither `ieee_transactions.parquet` (`W` has `100%` missing `device_id`) nor `synthetic_transactions.parquet` (`1,363` AML typology rows with `0%` missing `device_id`) represents real production gateway telemetry.

---

## 7. Point-in-Time Safety Assessment
- **Status:** **VERIFIED** (for existing architecture and `B2` derivation).
- `TransactionIn` fields (`ts`, `amount`, `channel`, `device_id`) are authorization-time inputs; no post-authorization, settlement, or chargeback fields enter scoring.
- `READ_ACTIVE_FEATURES_LUA` ([redis_reader.py](file:///Users/hariprasathc/Projects/aegisflow/services/ingestion/src/ingestion/redis_reader.py#L97-L108)) enforces strict open bounds `(current_ts_us - win_us, current_ts_us)` on committed generations, preventing future-transaction, equal-timestamp, duplicate, and cross-account leakage.
- Candidate gateway fields (`card_network`, `card_type`, `region`, `email_domain`, coarse `device_type`) would be PIT-safe **only** if captured synchronously at authorization time and never backfilled post-settlement.

---

## 8. 30-Day Behavioural Feature Feasibility
- **Status:** **VERIFIED** (technically feasible within existing PG + Redis generation architecture; deferred by ADR-0006 §16).
- `redis_generations.py` (`L440–451`, `L643–692`) already queries PostgreSQL `occurred_at > committed_ts - 30d` and populates `gen:<id>:vel:30d` with `31d` TTL (`FEAT_TTL_S = 31 * 86_400`).
- `READ_ACTIVE_FEATURES_LUA` (`L89–110`) already reads `vel:30d` atomically. Computing `prior_txn_count_30d`, `prior_amount_sum_minor_30d`, and `prior_amount_mean_30d` requires only parsing the returned `vel_results[5]` members in `read_active_features()` (no new Redis keys or TTL changes).

---

## 9. Production-Like Dataset Availability
- **Status:** **BLOCKED**
- Local PostgreSQL `transactions` contains only `2` rows.
- `data/processed/ieee_transactions.parquet` (`590,540` rows) is the Kaggle IEEE-CIS benchmark (with `100%` missing `device_id`/`device_type` in Channel `W`).
- `data/processed/synthetic_transactions.parquet` (`1,363` rows) is a small synthetic AML typology dataset (`is_laundering`, `smurfing`/`layering`/`round_tripping`), not representative of production card/transfer/wallet fraud.

---

## 10. Offline Experiment Results
- **Status:** **NOT EXECUTED (NEW PRODUCTION DATA)** — No representative production-like dataset exists; substituting IEEE-CIS or synthetic AML data would violate §6.
- Prior controlled offline experiment on IEEE-CIS (`reports/m3_channel_w_feature_gap_investigation.md`) showed that even with `card_network`, `card_type`, `region`, `email_domain`, `device_type`, and `B2` 30d features, global `PR-AUC` reached `0.1574` (`Recall@1%FPR = 0.1069`), still failing the `0.60` / `0.50` gates due to IEEE-CIS Channel `W` missing `device_id`.

---

## 11. Architecture and ADR Compatibility
- **Adding `B2` (`30d` features):** Requires ADR-0006 §16 decision (`mvp_prod_v2_extended` 26-feature manifest), `prod_contract.py` + `redis_reader.py` update, training matrix update, and model retraining. **No** `TransactionIn`, PG schema, or Redis key-schema changes needed.
- **Adding Gateway Fields (`card_network`, `card_type`, `region`, `email_domain`, coarse `device_type`):** Requires `TransactionIn` expansion, PG `transactions` / `raw_payload` persistence, `prod_contract.py` + `registry_loader.py` + `scorer` updates, ADR-0006 amendment (including PII/privacy review for `email_domain`/`device_type`), new training dataset, and model retraining.

---

## 12. Confirmed Gaps and External Dependencies
1. **No representative production transaction dataset** (with real `channel`, `device_id`, and `is_fraud` labels).
2. **No upstream gateway adapter** (`services/ingest_gateway/src/` is empty) or populated gateway metadata (`card_network`, `card_type`, `region`, `email_domain`, `device_type`).
3. **Unknown production `device_id` coverage** across `card`, `transfer`, and `wallet` channels.

---

## 13. Recommendations
1. **Do not** amend `mvp_prod_v2_core` or retrain models until real/representative production transaction telemetry (or a confirmed upstream gateway payload contract) is available.
2. **Collect an anonymized production-like sample** across `card`, `transfer`, and `wallet` channels to measure actual `device_id` non-null rates and confirm which gateway fields upstream systems actually send at authorization time.
3. **Distinguish missing `device_id` (`None`) from `0` shared accounts** if upstream telemetry is partial, before training a production model.

---

## 14. Owner Decisions Required (`REQUIRES OWNER APPROVAL`)
1. **Production Telemetry / Dataset Source:** Provide or authorize a representative production-like transaction dataset (with channel & `device_id` coverage and fraud labels) for model validation.
2. **Upstream Gateway Contract:** Confirm whether upstream payment gateways can supply `card_network`, `card_type`, `region`, `email_domain`, and normalized `device_type` at authorization time, or whether AegisFlow must qualify solely on `TransactionIn`'s current 10 fields + `B2` 30-day behavioural aggregates.
3. **ADR-0006 §16 (`B2` 26-Feature Manifest):** Decide whether to authorize `mvp_prod_v2_extended` (`26` features) now that `vel:30d` is already materialized in Redis.

---

## 15. Final Acceptance Verdict
- **Verdict:** **BLOCKED — OWNER DECISIONS & PRODUCTION TELEMETRY REQUIRED**
- The production ingestion path, candidate feature availability, `B2` 30-day feasibility, and PIT safety have been verified from repository source and live DB inspection. Further model qualification and contract expansion cannot proceed safely without owner decisions on upstream gateway telemetry, representative production-like data, and ADR-0006 §16.
