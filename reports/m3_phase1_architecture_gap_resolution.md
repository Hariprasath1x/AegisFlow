# AegisFlow M3 — Phase 1: Architecture Gap Resolution Report

**Date:** December 4, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow` (`feature/m3-fraud-models`)  
**Frozen M2:** `/Users/hariprasathc/Projects/aegisflow-release-m2` (untouched, not accessed)  
**Scope:** Strictly read-only investigation of the 8 findings in the M3 Architecture Gap Register. No source, test, config, migration, or ADR files were modified.

---

## 1. Detailed Investigation of the 8 Gap Register Findings

### GAP-01 — API Admission Path: Phase 2 vs. Phase 3 Runtime Behavior
- **Relevant Source Files & Lines:**
  - `services/ingestion/src/ingestion/api/routes.py:128-134` (`ingest_transaction`)
  - `services/ingestion/src/ingestion/config.py:42` (`ENABLE_M3_ADMISSION`)
  - `services/ingestion/src/ingestion/persistence.py:434-520` (`PgStore.admit_event`)
  - `services/ingestion/src/ingestion/persistence.py:684-745` (`InMemoryStore.admit_event`)
- **Actual Observed Behavior:**
  - `POST /api/v1/transactions` (`routes.py:130-133`) branches on `if config.ENABLE_M3_ADMISSION and hasattr(store, "admit_event"): inserted = store.admit_event(t).inserted else: inserted = store.store(t)`.
  - `config.ENABLE_M3_ADMISSION` defaults to `"false"`.
  - Even when `ENABLE_M3_ADMISSION=true`, `PgStore.admit_event` (`persistence.py:434`) implements **Phase 2** admission only: it locks `account_behavioral_state FOR UPDATE`, inserts into `transactions` and `entity_edges`, increments `next_admission_seq`, and inserts into `behavioral_projection_ledger` without `behavioral_commit_groups` (`OPEN`/`SEALING`/`COMMITTED`/`DEFERRED_ASSIGNMENT`) or `ADMIT_EVENT` 14-case frontier rules.
  - Redis feature updates in `routes.py:218-220` still invoke `online_features.update(r, t.feature_input())` under `account_lock` rather than Phase 4/5 fenced generation staging/publication.
- **ADR Expectation:** ADR-0006 §9 and Appendix A depict `POST /api/v1/transactions` executing `ADMIT_EVENT` (14 cases) against `behavioral_commit_groups` and `behavioral_projection_ledger` with fenced Redis generation updates.
- **Classification:** **Deferred feature / future requirement** (Phase 3+ group lifecycle is implemented in `commit_groups.py`, while the REST route currently runs Phase 2 / legacy `store()`).
- **Recommended Next Action:** Wire `commit_groups.admit_with_group_lifecycle` (and Phase 4–6 fenced Redis lifecycle) behind an explicit feature flag or M4 cutover plan, or document in ADR-0006 §13 that the live REST path is still on Phase 2 `PgStore.admit_event`.
- **Owner Decision Required?** **No** (sequencing/wiring decision, or already covered by M3/M4 rollout boundary).

---

### GAP-02 — `admit_with_group_lifecycle` Unwired from Live Runtime
- **Relevant Source Files & Lines:**
  - `services/ingestion/src/ingestion/commit_groups.py:182-389` (`admit_with_group_lifecycle`), `L392-407` (`freeze_open_group`), `L410-435` (`drain_oldest_deferred`), `L438-574` (`seal_sealing_group_and_drain`)
  - `services/ingestion/src/ingestion/api/routes.py:128-230`
- **Actual Observed Behavior:**
  - `admit_with_group_lifecycle`, `freeze_open_group`, `drain_oldest_deferred`, and `seal_sealing_group_and_drain` are **not** imported or called anywhere in `services/ingestion/src/ingestion/api/` or `persistence.py`. They are exercised only by unit/integration tests (`test_m2_phase3_commit_groups.py`, `test_m2_phase4_redis_fencing.py`, `test_m2_phase5_generations.py`, `test_m2_phase6_lifecycle.py`, `test_m3_b2_activation.py`, `test_m3_b2_parity_and_device_audit.py`, `test_m3_phase8_m4_integration.py`, `test_m4_live_e2e.py`).
- **ADR Expectation:** ADR-0006 §9 & §10 describe `ADMIT_EVENT` and PG Txn 2 (`seal_sealing_group_and_drain`) as the active ingestion admission and sealing pipeline.
- **Classification:** **Deferred feature / future requirement** (implemented and unit/integration-tested in module form, awaiting API/worker orchestration wiring).
- **Recommended Next Action:** Explicitly document in ADR-0006 §9/§13 that `commit_groups.py` is implemented and tested standalone, while live `routes.py` wiring is pending M4 cutover.
- **Owner Decision Required?** **No**.

---

### GAP-03 — Generation Materialization & Publication vs. Documented `FLUSH_GROUP`
- **Relevant Source Files & Lines:**
  - `services/ingestion/src/ingestion/redis_generations.py:206-282` (`RESERVE_GENERATION_LUA`), `L284-415` (`PUBLISH_GENERATION_LUA`), `L642-782` (`build_and_verify_generation`), `L784-827` (`publish_generation`)
  - `docs/adr/0006-m3-production-feature-identity-contract.md:278` (`FLUSH_GROUP` row in §8.7)
- **Actual Observed Behavior:**
  - `FLUSH_GROUP` (`FLUSH_GROUP_LUA`) does **not** exist anywhere in `services/`, `ml/`, or `tests/` (`0` matches).
  - Instead, generation materialization is performed by Python `build_and_verify_generation` (`redis_generations.py:642-782`), which:
    1. Reads an authoritative PostgreSQL `REPEATABLE READ` snapshot (`_fetch_pg_generation_snapshot`).
    2. Reserves `<g_new>` atomically via `RESERVE_GENERATION_LUA` (`ALLOCATED` -> `BUILDING`).
    3. Materializes `feat`, `pending`/`pending_txns`, and `vel:1m..30d` in 500-item batches with TTLs (`31d` for `feat` and `vel:30d`, `8d` for `1m/1h/24h/7d`).
    4. Transitions `BUILDING -> VERIFYING -> READY` after `_verify_materialized_generation_in_redis`.
    5. Atomically swaps `ptr.active_gen` via `PUBLISH_GENERATION_LUA` (`new_meta = ACTIVE -> ptr.active_gen = <new> -> old_meta = RETIRED`).
- **ADR Expectation:** ADR-0006 §8.7 L278 documents an 11-key `FLUSH_GROUP` Lua script running in Phase 2 to flush a sealed group into `<g_new>` and prune ZSETs with `ZREMRANGEBYSCORE`.
- **Classification:** **ADR documentation drift** (design evolved from incremental `FLUSH_GROUP` Lua to PG-authoritative `build_and_verify_generation` + `PUBLISH_GENERATION_LUA`).
- **Recommended Next Action:** Update ADR-0006 §8.7 and §11 to replace `FLUSH_GROUP` with `RESERVE_GENERATION_LUA` + `build_and_verify_generation` + `PUBLISH_GENERATION_LUA`.
- **Owner Decision Required?** **No** (implementation already reflects the safer PG-authoritative generation model).

---

### GAP-04 — Pre-Flush Set & Canonical-Payload Verification
- **Relevant Source Files & Lines:**
  - `services/ingestion/src/ingestion/redis_generations.py:530-640` (`_verify_materialized_generation_in_redis`)
  - `docs/adr/0006-m3-production-feature-identity-contract.md:336, 342` (Scenarios 4 & 10)
- **Actual Observed Behavior:**
  - Because `FLUSH_GROUP` does not exist, there is **no** pre-flush comparison of existing Redis `gen:<g>:pending` / `gen:<g>:pending_txns` against PostgreSQL `SEALING` group sets or canonical payloads.
  - Instead, `_verify_materialized_generation_in_redis` (`redis_generations.py:530-640`) verifies the newly built `<g_new>` in Redis against PostgreSQL by checking `meta`/`feat` fields, `pending`/`pending_txns` exact key-set equality and count, `vel:*` counts, full SHA-256 `compute_canonical_digest` parity, empty `readers:<g>`, and unchanged PG `checkpoint_seq` & `fencing_generation`. On mismatch, `_mark_generation_retired` marks `<g_new>` `RETIRED`.
- **ADR Expectation:** ADR-0006 §10 Scenarios 4 & 10 specify a "Pre-flush check" on `{A,B}` vs `{A,C}` / corrupted canonical payload that aborts flush and triggers Section 8.5 rebuild.
- **Classification:** **ADR documentation drift** (the PG-authoritative `build_and_verify_generation` model supersedes pre-flush differential checking).
- **Recommended Next Action:** Reconcile ADR-0006 §10 Scenarios 4 & 10 to describe `_verify_materialized_generation_in_redis` / `compute_canonical_digest` verification and `<g_new>` retirement on mismatch.
- **Owner Decision Required?** **No**.

---

### GAP-05 — Case 14 Locking: PostgreSQL Serialization vs. Redis Account Lock
- **Relevant Source Files & Lines:**
  - `services/ingestion/src/ingestion/commit_groups.py:90-109` (`_lock_account_state`), `L182-389` (`admit_with_group_lifecycle`)
  - `services/ingestion/src/ingestion/redis_fencing.py:227-279` (`fenced_account_lock`)
  - `docs/adr/0006-m3-production-feature-identity-contract.md:322` (Case 14)
- **Actual Observed Behavior:**
  - `admit_with_group_lifecycle` acquires **only** PostgreSQL `SELECT ... FROM account_behavioral_state WHERE account_id = :account_id FOR UPDATE` (`commit_groups.py:100-108`). It does **not** acquire Redis `af:{acct:<id>}:lock` (`fenced_account_lock`).
  - Conversely, `recover_account_generation` (`redis_lifecycle.py:621`) acquires `fenced_account_lock` in Redis and reads PG under `REPEATABLE READ` without holding `FOR UPDATE` across the whole Redis build.
- **ADR Expectation:** ADR-0006 §9.1 Case 14 states: `"Redis rebuild in progress | Serialized by account_lock + PG FOR UPDATE | Evaluated post-rebuild"`.
- **Classification:** **ADR documentation drift** (or caller contract requirement if Case 14 assumes the API caller holds `account_lock` before calling `admit_with_group_lifecycle`).
- **Recommended Next Action:** Clarify in ADR-0006 §9.1 Case 14 that `admit_with_group_lifecycle` serializes PG admission via `PG FOR UPDATE` independently of Redis `account_lock`, while Redis rebuilds snapshot committed PG state via `REPEATABLE READ` and re-verify `checkpoint_seq` before `READY`.
- **Owner Decision Required?** **No**.

---

### GAP-06 — Implemented Redis Lua Scripts vs. ADR §8.7 Inventory & Actual `KEYS[]` Usage
- **Relevant Source Files & Lines:**
  - `services/ingestion/src/ingestion/redis_fencing.py:111-148` (`INSTALL_FENCE_LUA`), `L151-223` (`STAGE_PENDING_LUA`)
  - `services/ingestion/src/ingestion/redis_reader.py:35-111` (`READ_ACTIVE_FEATURES_LUA`)
  - `services/ingestion/src/ingestion/redis_generations.py:206-282` (`RESERVE_GENERATION_LUA`), `L284-415` (`PUBLISH_GENERATION_LUA`)
  - `services/ingestion/src/ingestion/redis_lifecycle.py:74-114` (`ACQUIRE_READ_GEN_LUA`), `L116-163` (`RENEW_READ_GEN_LUA`), `L165-181` (`RELEASE_READ_GEN_LUA`), `L188-266` (`CLEANUP_GENERATION_LUA`), `L268-342` (`RETIRE_ABANDONED_GENERATION_LUA`), `L344-378` (`CLEAR_DANGLING_ACTIVE_PTR_LUA`)
  - `services/ingestion/src/ingestion/locks.py:14-26` (`_RELEASE_LOCK_LUA`, `_RENEW_LOCK_LUA`)
  - `services/ingestion/src/ingestion/recovery.py:29-37` (`_RESET_FENCED_LUA`)
- **Actual Observed Behavior:**
  - **All 13 implemented Lua scripts** use explicit `KEYS[]` (zero dynamic key construction) and all multi-key account scripts share the `{acct:<canonical_account_id>}` hash-tag.
  - **Discrepancies against ADR §8.7 table:**
    1. `FLUSH_GROUP` (documented in ADR §8.7) does **not** exist.
    2. **6 implemented scripts are omitted from ADR §8.7:** `RESERVE_GENERATION_LUA` (12 keys), `RETIRE_ABANDONED_GENERATION_LUA` (4 keys), `CLEAR_DANGLING_ACTIVE_PTR_LUA` (3 keys), `_RELEASE_LOCK_LUA` (1 key), `_RENEW_LOCK_LUA` (1 key), `_RESET_FENCED_LUA` (`1 + len(target_keys)` keys).
    3. `RELEASE_READ_GEN_LUA` (`redis_lifecycle.py:165-181`): Python passes 3 keys (`ptr`, `meta`, `readers:<g>`), but Lua **only accesses `KEYS[3]`** (`readers_key`); `KEYS[1]` and `KEYS[2]` are ignored.
    4. `RENEW_READ_GEN_LUA` (`redis_lifecycle.py:116-163`): Python passes 3 keys (`ptr`, `meta`, `readers:<g>`), and Lua binds `local ptr_key = KEYS[1]`, **but never reads `ptr_key`**.
    5. `PUBLISH_GENERATION_LUA` (`redis_generations.py:284-415`): Reads `old_meta_key` (`KEYS[4]`) when `expected_prior_gen ~= ''`, whereas ADR §8.7 "Reads" column omits `gen:<old>:meta`.
- **ADR Expectation:** ADR-0006 §8.7 table claims to list every Lua operation and its exact `KEYS[]` accessed.
- **Classification:** **ADR documentation drift**.
- **Recommended Next Action:** Update ADR-0006 §8.7 table to match all 13 implemented Lua scripts, remove `FLUSH_GROUP`, and document exact `KEYS[]` usage.
- **Owner Decision Required?** **No**.

---

### GAP-07 — `ScoreRequest`, `validate_and_build_feature_df`, and `Calibrator.transform` Non-Finite Handling
- **Relevant Source Files & Lines:**
  - `services/transaction_scorer/src/schemas.py:16-51` (`validate_and_build_feature_df`), `L54-77` (`ScoreRequest.validate_feature_values`)
  - `ml/src/aegis_ml/models/calibration.py:38-51` (`_validate_scores`), `L76-82` (`Calibrator.transform`)
- **Actual Observed Behavior:**
  - `ScoreRequest.validate_feature_values` (`schemas.py:70-77`) and `validate_and_build_feature_df` (`schemas.py:38-49`) convert `None` -> `float("nan")` (supporting JSON `null` for missing-history features per `OWN-02`) and reject `+/-inf` via `math.isinf(float(val))`. Note: if `float("nan")` is passed directly in Python, `math.isinf` returns `False` so `NaN` passes through.
  - `Calibrator.transform()` (`calibration.py:76-82`) calls `_validate_scores(scores, "scores", allow_empty=True)` (`L49`), which checks `np.all(np.isfinite(arr))` and therefore rejects **both** `NaN` and `+/-inf` fail-closed.
- **ADR Expectation:** ADR-0006 §12 states: `"+/-inf and non-finite scores in ScoreRequest and Calibrator.transform() are rejected fail-closed"`.
- **Classification:** **ADR documentation drift** (minor wording precision: `ScoreRequest` rejects `+/-inf` in `features` while permitting `null`/`NaN` for missing-history features, whereas `Calibrator.transform()` rejects both `NaN` and `+/-inf` in model scores).
- **Recommended Next Action:** Refine ADR-0006 §12 wording to state that `ScoreRequest` rejects `+/-inf` in `features` (allowing `null` -> `NaN` for missing history), and `Calibrator.transform()` rejects all non-finite scores (`NaN` and `+/-inf`).
- **Owner Decision Required?** **No**.

---

### GAP-08 — `OWN-02` Fallback Behavior Across Training, Offline, and Online Paths
- **Relevant Source Files & Lines:**
  - `ml/src/aegis_ml/features/prod_contract.py:158-260` (`build_core_matrix`), `L262-279` (`build_extended_matrix`), `L281-358` (`compute_online_core_features`)
  - `ml/src/aegis_ml/features/stage_3_4_2_features.py:165-186` (`compute_stage_3_4_2_behavioral_features`)
  - `ml/src/aegis_ml/training/train_fraud.py:182` & `ml/src/aegis_ml/training/controlled_core_experiment.py:336` (`build_core_matrix` callers)
  - `services/ingestion/src/ingestion/redis_reader.py:315-386` (`assemble_online_core_vector`)
- **Actual Observed Behavior:**
  - **Training & Offline:** Both `train_fraud.py:182` and `controlled_core_experiment.py:336` call `build_core_matrix` (`prod_contract.py`), which computes Group 1 via `build_offline_features` (`amount_zscore=0.0`, `seconds_since_prev=-1.0`, `device_id=None -> 0.0`), `amount_to_prior_mean_ratio=NaN` via `compute_strictly_prior_entity_stats`, and `prior_velocity_ratio_1h_to_7d=0.0`, `prior_amount_std=NaN`, `amount_to_prior_max_ratio=NaN`, `prior_amount_mean_30d=NaN` via `compute_stage_3_4_2_behavioral_features` (`stage_3_4_2_features.py:166-185`).
  - **Online:** Both `assemble_online_core_vector` (`redis_reader.py:350-385`) and `compute_online_core_features` (`prod_contract.py:308-355`) produce identical fallbacks (`amount_zscore=0.0`, `seconds_since_prev=-1.0`, `device_id=None -> 0.0`, `prior_velocity_ratio_1h_to_7d=0.0`) and map `NaN` (`amount_to_prior_mean_ratio`, `amount_to_prior_max_ratio`, `prior_amount_std`, `prior_amount_mean_30d`) to JSON `null` (`None`) on the wire (`redis_reader.py:378-385`).
- **ADR Expectation:** ADR-0006 §12 (`OWN-02 APPROVED`) requires exact preservation of these fallbacks and `NaN`/`null` semantics across training, offline, and online paths.
- **Classification:** **Verified in code** *(live PG/Redis parity tests `test_m3_b2_activation.py` & `test_m3_b2_parity_and_device_audit.py` remain gated on running PG/Redis services)*.
- **Recommended Next Action:** Run the PG/Redis-gated B2 parity tests in an environment with live PostgreSQL and Redis to complete live integration evidence.
- **Owner Decision Required?** **No**.

---

## 2. Synthesis & Architectural Summary

1. **Current Runtime Architecture:**
   - `POST /api/v1/transactions` (`routes.py:113-270`) validates payloads with `TransactionIngestRequest` (`MAX_FUTURE_SKEW = 300s` -> HTTP `422`), persists via `PgStore.store()` or Phase 2 `PgStore.admit_event()` (`ENABLE_M3_ADMISSION`, default `false`), updates Redis via `online_features.update()` under `account_lock`, and (when `ENABLE_M4_SCORING=true`) reads `READ_ACTIVE_FEATURES_LUA` via `assemble_online_core_vector` and calls `transaction_scorer`.
2. **Proposed / Implemented Architecture Not Yet Wired:**
   - Phase 3–6 modules (`commit_groups.admit_with_group_lifecycle`, `seal_sealing_group_and_drain`, `redis_fencing.stage_pending_with_advisory_ack`, `redis_generations.build_and_verify_generation` + `publish_generation`, and `redis_lifecycle.recover_account_generation` + `cleanup_generation`) are implemented and unit/FakeRedis-tested, **but not yet wired into `routes.py`**.
3. **Confirmed Implementation Defects:**
   - **None** in the implemented code paths for `IMPL-01`, `IMPL-02`, `OWN-02`, or `commit_groups.py` logic. (Only unused `KEYS[]` parameters in `RELEASE_READ_GEN_LUA` / `RENEW_READ_GEN_LUA`, which are benign.)
4. **Documentation-Only Corrections Needed (ADR-0006):**
   - Replace `FLUSH_GROUP` with `RESERVE_GENERATION_LUA` + `build_and_verify_generation` + `PUBLISH_GENERATION_LUA` (§8.7, §10 Scenarios 4 & 10, §11).
   - Add the 6 omitted Lua scripts and note actual `KEYS[]` usage for `RELEASE_READ_GEN_LUA`, `RENEW_READ_GEN_LUA`, and `PUBLISH_GENERATION_LUA` (§8.7).
   - Clarify §9.1 Case 14 (`PG FOR UPDATE` vs `account_lock`) and §13 (`routes.py` still on Phase 2 `PgStore.admit_event`).
   - Refine §12 non-finite wording (`ScoreRequest` rejects `+/-inf` while allowing `null`/`NaN`; `Calibrator.transform()` rejects both `NaN` and `+/-inf`).
5. **Remaining Integration & Operational Verification:**
   - Live PostgreSQL + Redis execution of Phase 3–6, B2 parity, and M4 E2E tests.
   - Live Redis Cluster `CROSSSLOT` test (`UNV-01`).
   - `512mb allkeys-lru` memory/eviction, mid-script OOM, and `< 200 ms` p95 latency benchmarks (`UNV-02`).
   - `CONFIRMED-MED-01` reporting clarification (`controlled_core_experiment.py:582`).
