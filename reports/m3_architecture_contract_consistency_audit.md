# AegisFlow — Redis Lifecycle, Timestamp Protocol & Contract Consistency Audit

**Date:** December 4, 2026 *(Phase 2 Documentation Reconciliation)*  
**Repository:** `/Users/hariprasathc/Projects/aegisflow` (`feature/m3-fraud-models`)  
**Frozen M2:** `/Users/hariprasathc/Projects/aegisflow-release-m2` (`release/m2`, untouched)  
**Owner Decisions:** `reports/m3_owner_decisions.md` (`OWN-01`, `OWN-02`, `OWN-03` approved)

---

## 1. Reconciled Executive Verdicts

1. **Architecture Contract Approval:** **`RECONCILED`** — All three owner decisions (`OWN-01`, `OWN-02`, `OWN-03`) are approved in `reports/m3_owner_decisions.md`, and `docs/adr/0006-m3-production-feature-identity-contract.md` has been reconciled with the Phase 1 Gap Resolution (`reports/m3_phase1_architecture_gap_resolution.md`), including Approach A (`SPEC-01`), `MAX_FUTURE_SKEW = 300s` (`SPEC-02`), approved legacy fallbacks (`SPEC-03`), `lift_over_rules >= 0.30` (`OWN-03`), the 14 implemented `*_LUA` scripts (removing nonexistent `FLUSH_GROUP`), Phase 3 unwired runtime boundaries (`routes.py` on Phase 2 `PgStore.admit_event` / `online_features.update`), `ScoreRequest` vs. `Calibrator.transform` non-finite rules, `IMPL-01`, `IMPL-02`, `SPEC-05`, and `DOC-03`.
2. **Production Readiness Approval:** **`NOT READY`** — Code-level `IMPL-01`, `IMPL-02`, and `commit_groups.py` fixes are implemented and unit/FakeRedis-tested, **but**:
   - **Deferred Phase 3 API integration:** `commit_groups.admit_with_group_lifecycle` and fenced Redis generation updates are implemented in standalone modules and **not yet wired** into `routes.py` (`ENABLE_M3_ADMISSION` defaults to `false` -> `store.store()`, or `true` -> Phase 2 `PgStore.admit_event()`, while `routes.py:220` runs `online_features.update()`).
   - **Live PostgreSQL/Redis verification:** `13` (`IMPL-01`) / `17` (`IMPL-02` & regression) live-service tests skipped when local PG/Redis are not running.
   - **Redis Cluster verification (`UNV-01`):** Live Redis Cluster `CROSSSLOT` execution unverified (`CRC16` unit math only).
   - **Memory/eviction & mid-script failure verification (`UNV-02`):** `512mb allkeys-lru` capacity/eviction and mid-script OOM runtime behavior unverified.
   - **M4 p95 latency benchmark (`UNV-02`):** `< 200ms` p95 end-to-end latency under load unverified.
   - **`CONFIRMED-MED-01`:** **Resolved** — `controlled_core_experiment.py:563-582` now computes `recall_at_fpr(prepared.y_D, probs_d, max_fpr=0.01)`, records `frozen_threshold_recall`, `frozen_threshold_fpr`, and `recall_at_1pct_fpr` separately, and passes `metrics["recall_at_1pct_fpr"]` to `check_gate("recall_at_1pct_fpr", ...)` (`61 passed` across metrics, gates, controlled experiment, and report tests).
3. **Final Finding Counts (`14` total in Section 2):** **`9` Resolved** (`SPEC-01`, `SPEC-02 / OWN-01`, `SPEC-03 / OWN-02`, `OWN-03 (SPEC-04)`, `SPEC-05`, `DOC-03`, `IMPL-03`, `IMPL-05 / F2-COLD / ADMIT-G`, `CONFIRMED-MED-01`), **`2` Partially resolved** (`IMPL-01`, `IMPL-02`), **`1` Not reproducible / incorrect finding** (`IMPL-04`), **`2` Open** (`UNV-01`, `UNV-02`).

---

## 2. Reconciled Finding Status Matrix

| ID | Reconciled Status | Evidence & Test References | Remaining Open / Unverified Risk |
|---|---|---|---|
| **SPEC-01** | **Resolved** | `ADR-0006 §8.5` L256–257 updated to Approach A, matching `redis_generations.py:501-553` & `redis_reader.py:91-108`. | None |
| **SPEC-02 / OWN-01** | **Resolved** | `reports/m3_owner_decisions.md` (`MAX_FUTURE_SKEW = 300s`), `ADR-0006 §11`, implemented in `config.py:48` & `schemas.py:122-135`. | Live PG/Redis tests (`UNV-02`) |
| **SPEC-03 / OWN-02** | **Resolved** | `reports/m3_owner_decisions.md` & `ADR-0006 §12` preserve `amount_zscore=0.0`, `seconds_since_prev=-1.0`, `prior_velocity_ratio_1h_to_7d=0.0`, `device_id=None -> 0.0`, and `NaN`/`null` for `amount_to_prior_*_ratio`, `prior_amount_std`, `prior_amount_mean_30d`. | None |
| **OWN-03 (`SPEC-04`)** | **Resolved** | `reports/m3_owner_decisions.md` & `ADR-0006 §15` confirm `lift_over_rules >= 0.30` (`(model_recall - baseline_recall) / baseline_recall`); enforced in `gates.py:10` & `test_m3_metrics_gates.py:345-348`. | Historical `3.0` prose in older reports flagged non-authoritative |
| **SPEC-05** | **Resolved** | `ADR-0006 §13` updated to reflect `transaction_scorer` implemented & wired via `routes.py`. | None |
| **DOC-03** | **Resolved** | `ADR-0006 §11` distinguishes logical `8d`/`31d` TTLs from `512mb allkeys-lru` eviction. | Memory sizing (`UNV-02`) |
| **IMPL-01** | **Partially resolved (`CONFIRMED MEDIUM` residual OOM risk)** | `PUBLISH_GENERATION_LUA` (`redis_generations.py:284-415`) enforces `new_meta=ACTIVE -> ptr=new -> old_meta=RETIRED` (`L405-413`), `old_meta.generation_id` & `ACTIVE` validation, lost-response idempotency (`L371-389`), and reconciliation; `RETIRE_ABANDONED_GENERATION_LUA` (`redis_lifecycle.py:268-342`) handles stale-fence zero-reader `ACTIVE` retirement. Verified by `7 passed, 13 skipped` (`FakeRedis` + `lupa`) in `test_m2_phase5_generations.py` & `test_m2_phase6_lifecycle.py`. See Section 4 for Redis Lua OOM verification. | Live Redis integration (`13` skipped), Cluster `CROSSSLOT` (`UNV-01`), mid-script OOM reachability unverified |
| **IMPL-02** | **Partially resolved** | `TransactionIn` (`schemas.py:63-90`) enforces tz-awareness + UTC normalization without future-skew restriction (preserving `PgStore._fetch_transaction` & `recovery._fetch_api_transactions`); `TransactionIngestRequest` (`schemas.py:122-134`, wired at `routes.py:114`) enforces `MAX_FUTURE_SKEW = 300s` -> HTTP `422`. Verified: **`43 passed, 17 skipped, 0 failures`** (`Python 3.12.15`, `Pydantic 2.9.2`, `FastAPI 0.115.6`). | `17` live PG/Redis integration tests skipped |
| **IMPL-03** | **Resolved (Runtime Wired; Live Pending)** | `routes.py:29, 232-270` (`ENABLE_M4_SCORING`) wires `assemble_online_core_vector` / `READ_ACTIVE_FEATURES` to `transaction_scorer`; `test_m3_phase8_m4_integration.py` unit tests pass. *(Note: `routes.py:130-133` remains on `store.store()` / Phase 2 `PgStore.admit_event()` and `routes.py:220` uses `online_features.update()`; Phase 3 `commit_groups.admit_with_group_lifecycle` is implemented but not wired into current runtime.)* | Live service, Phase 3 API wiring, & p95 load test (`UNV-02`) |
| **IMPL-04** | **Not reproducible / incorrect finding** | `CLEANUP_GENERATION_LUA` (`redis_lifecycle.py:259-264`) deletes `cleanup_lock:<g>` + all 10 generation keys in one atomic `DEL` command. | None |
| **IMPL-05 / F2-COLD / ADMIT-G** | **Resolved (Standalone Module)** | `RENEW_READ_GEN_LUA` caps retired lifetime (`L151-155`), cold-start handled (`L375-376`), `ADMIT_EVENT` 14-case precedence implemented in `commit_groups.py:182-389` *(implemented but not wired into `routes.py`; ADR-0006 §8.7–§13 reconciled to remove `FLUSH_GROUP`, inventory all 14 `*_LUA` scripts, and document `PG FOR UPDATE` vs `account_lock` in Case 14)*. | Deferred Phase 3 API wiring & live PG integration |
| **CONFIRMED-MED-01** | **Resolved** | `controlled_core_experiment.py:563-582` passes `recall_at_fpr(prepared.y_D, probs_d, max_fpr=0.01)` to `check_gate("recall_at_1pct_fpr", ...)` and reports `frozen_threshold_recall`, `frozen_threshold_fpr`, and `recall_at_1pct_fpr` separately. Verified by `61 passed` (`test_m3_metrics.py`, `test_m3_metrics_gates.py`, `test_m3_controlled_core_experiment.py`, `test_m3_reports.py`). Historical `task6_xgb_core_n1200_seed42` artifacts remain untouched. | None |
| **UNV-01** | **Open** | `test_phase6_cluster_hash_slot_compatibility` (`test_m2_phase6_lifecycle.py:499`) tests `CRC16` math only. | Live Redis Cluster `CROSSSLOT` test |
| **UNV-02** | **Open** | `docker-compose.yml:65` (`--maxmemory 512mb --maxmemory-policy allkeys-lru`). | `512mb` memory/eviction & `< 200ms` p95 load benchmark |

---

## 3. Verification Evidence Recorded (No Production Readiness Claim)

- **`IMPL-01` Targeted Suite (`python -m pytest`):** `7 passed, 13 skipped` (`FakeRedis` + `lupa` Lua engine; `13` live PG/Redis tests skipped).
- **`IMPL-02` & Regression Suite (`.venv-m2/bin/python -m pytest`, Python `3.12.15`, Pydantic `2.9.2`, FastAPI `0.115.6`):** `43 passed, 17 skipped, 0 failures` across `test_ingestion_schemas.py`, `test_ingestion_api.py`, `test_ingestion_persistence.py`, `test_pending_feature_recovery.py`, and `test_m3_phase8_m4_integration.py` (`17` skipped because local PG/Redis services are not running).
- **Unverified Operational Boundaries:** Live Redis integration, Redis Cluster `CROSSSLOT`, mid-script OOM under `allkeys-lru` / `noeviction`, `512mb` memory capacity under `B2`, and `< 200ms` p95 end-to-end latency remain **unverified** and block production readiness.

---

## 4. `IMPL-01` Final Redis Lua OOM Evidence Verification

### 4.1 Authoritative Redis Scripting & Memory Semantics
- **Atomicity & No Rollback (`redis.io` Lua programmability):** Redis Lua scripts execute atomically (single-threaded isolation; no client command interleaving), **not** transactionally with rollback. If a script errors or hits OOM after earlier writes succeed, **earlier writes remain committed**.
- **Eviction Timing & `maxmemory` (`allkeys-lru`):** Redis evaluates `maxmemory` and runs its eviction loop (`allkeys-lru` approximated LRU) **before** executing `EVAL`/`EVALSHA`, **not** inside `redis.call()` during script execution (mid-script eviction would break AOF/replica determinism). Consequently, `allkeys-lru` **does not** guarantee that a write inside a running Lua script cannot fail with `OOM command not allowed when used memory > 'maxmemory'` if memory crosses `maxmemory` during script execution. Classic `EVAL` without `#!lua flags=allow-oom` (Redis 7.0+) does not bypass OOM checks.
- **Redis 7 `HSET` Encoding (`listpack` vs `hashtable`):** Small hashes use `listpack` (`hash-max-listpack-entries 512`, `hash-max-listpack-value 64` defaults) and convert one-way to `hashtable` when thresholds are exceeded.

### 4.2 Inspected Redis Configuration (Local Compose Only)
- `docker-compose.yml:63-76`: `redis:7-alpine`, Standalone Redis 7, `redis-server --appendonly yes --maxmemory 512mb --maxmemory-policy allkeys-lru` (reused by `docker-compose.m4.yml:39-45`). No `redis.conf` exists in the workspace; production Redis topology and memory settings are unverified.

### 4.3 `PUBLISH_GENERATION_LUA` (`redis_generations.py:284-415`) Write & Allocation Analysis
The current `IMPL-01` write order (`L405-413`) is: (1) `new_meta = ACTIVE`, (2) `ptr.active_gen = new_gen_id`, (3) `old_meta = RETIRED`.

| Write | Command (`redis_generations.py`) | Existing Key/Type | Fields Changed | Potential Allocation | OOM Relevance |
|---|---|---|---|---|---|
| **1 (`L406`)** | `HSET new_meta_key 'build_status' 'ACTIVE' 'activated_at' srv_now_ms` | `hash` (`ALLOCATED`->`READY`) | Replaces `build_status` (`READY`->`ACTIVE`, +1B); adds new field `activated_at` (~13B) | **Yes** (new field + value growth) | OOM aborts before any mutation (`ptr` & `old_meta` untouched) |
| **2 (`L410`)** | `HSET ptr_key 'active_gen' new_gen_id` | `hash` (`fencing_gen`, `owner_token`) | Cold start: adds `active_gen`; Replace: replaces `active_gen` | **Yes** on cold start or longer ID; minimal on same-len replace | OOM leaves `new_meta=ACTIVE` unreferenced; `ptr` & `old_meta` remain `ACTIVE` |
| **3 (`L412`)** | `HSET old_meta_key 'build_status' 'RETIRED' 'retired_at' srv_now_ms` | `hash` (`ACTIVE`) | Replaces `build_status` (`ACTIVE`->`RETIRED`, +1B); adds new field `retired_at` (~13B) | **Yes** (new field + value growth) | OOM leaves `ptr=new_gen` (`ACTIVE`) and `old_meta=ACTIVE` unreferenced |

### 4.4 Failure-State Reconstruction, Recovery Paths & Separate Failure Mechanisms
- **Pre-`IMPL-01` vs. Current `IMPL-01` Ordering:** Under the legacy pre-`IMPL-01` order (`new_meta -> old_meta -> ptr`), an OOM at Write 3 would leave `ptr` referencing a `RETIRED` `old_meta`, causing `READ_ACTIVE_FEATURES_LUA` (`GENERATION_NOT_ACTIVE`) reader outage. Under the **current `IMPL-01` order (`L405-413`: `new_meta -> ptr -> old_meta`)**, **no mid-script OOM boundary leaves `ptr` referencing a `RETIRED` generation**:
  - **OOM at Write 1 (`new_meta`):** No writes committed; retryable cleanly.
  - **Scenario A — OOM at Write 2 (`ptr`):** State is `new_meta=ACTIVE`, `old_meta=ACTIVE`, `ptr -> old_gen` (**zero reader outage**).
    - *Same-worker `publish_generation()` retry:* Skips idempotency (`cur_active == old_gen != new_gen`), passes `L398` (`new_status ~= 'READY' and new_status ~= 'ACTIVE'` accepts `ACTIVE`), switches `ptr -> new_gen`, and retires `old_meta -> RETIRED` (`{'ok', new_gen_id}`).
    - *Cross-worker `recover_account_generation(abandoned_gen_ids=[new_gen])`:* `RETIRE_ABANDONED_GENERATION_LUA` (`L316-328`) accepts `new_meta=ACTIVE` (`src_fence < G_new`, `ptr != new_gen`, `readers:<new_gen>` absent/`ZCARD==0`) and marks `new_meta=RETIRED`. However, if the caller does not pass `new_gen` in `abandoned_gen_ids` (default `()`), `recover_account_generation()` does not scan for unreferenced generations, so `new_gen` remains orphaned `ACTIVE` until TTL/eviction.
  - **Scenario B — OOM at Write 3 (`old_meta`):** State is `new_meta=ACTIVE`, `old_meta=ACTIVE`, `ptr -> new_gen` (**zero reader outage**).
    - *Same-worker `publish_generation()` retry:* Enters `cur_active == new_gen_id` (`L371`), accepts `old_status == 'ACTIVE'` (`L384-386`, does **not** require `RETIRED`), sets `old_meta = RETIRED`, and returns `{'ok', new_gen_id}`.
    - *Cross-worker `retire_abandoned_generation(old_gen)` / `cleanup_generation(old_gen)`:* `CLEANUP_GENERATION_LUA` (`L229-231`) rejects `old_meta=ACTIVE` (`GENERATION_NOT_RETIRED`). `RETIRE_ABANDONED_GENERATION_LUA` (`L316-328`) succeeds **only if `ZCARD(readers:<old_gen>) == 0`**; because `L325` checks `ZCARD` **without** pruning expired leases (`ZREMRANGEBYSCORE`), any un-released or expired pin in `readers:<old_gen>` causes `READERS_STILL_ACTIVE` rejection. If un-retirable or omitted from `abandoned_gen_ids`, `old_gen` can persist orphaned as `ACTIVE` until TTL (`8d`/`31d`) or `allkeys-lru` eviction (with zero reader outage).
- **OOM Reachability:** Theoretically supported by Redis scripting semantics (no mid-script eviction, no rollback), **unverified** in runtime under `512mb allkeys-lru` without experimentation.
- **READONLY / Failover (Separate):** A replica already in `READONLY` mode rejects Write 1 before any mutation; mid-script demotion is not claimed without evidence.
- **Lost Client Response (Separate):** On completed publication (`ptr -> new_gen`, `new_meta=ACTIVE`, `old_meta=RETIRED` or `expected_prior_gen == ''`), retrying `publish_generation()` hits `L371-383` and returns `{'ok', new_gen_id}` idempotently.

### 4.5 Final `IMPL-01` Classification & Reclassification Log
- **Reclassification:** Retain **`CONFIRMED MEDIUM`** (and **`Partially resolved`** in Section 2 pending live Redis integration & OOM reachability verification). Reader availability (`ptr` never references `RETIRED`), same-worker publication recoverability (Scenarios A & B), and lost-response idempotency (`L371-383`) are verified in code; the remaining lifecycle-consistency gap is that cross-worker `RETIRE_ABANDONED_GENERATION_LUA` (`L325`) checks `ZCARD` without pruning expired reader pins and `recover_account_generation` requires explicit `abandoned_gen_ids`.

---

## 5. `CONFIRMED-MED-01` Detailed Analysis & Audit Closure

### 5.1 Exact Metric Definitions & Code Paths
- **`evaluate_frozen_threshold` (`ml/src/aegis_ml/evaluation/metrics.py:271-315`):** Evaluates a pre-selected, frozen Stage C threshold (`threshold = 0.2033898305084746` in `artifacts/fraud/controlled_core_experiments/task6_xgb_core_n1200_seed42/threshold.json`) on Stage D without re-tuning. Realized Stage D FPR is not constrained to `<= 0.01`.
- **`metrics.recall_at_fpr` (`ml/src/aegis_ml/evaluation/metrics.py:72-104`):** Searches the ROC curve (`roc_curve(y_int, s_arr)`) for the maximum `tpr` satisfying `fpr <= max_fpr` (`0.01`).
- **Stage D Gate Call (`ml/src/aegis_ml/training/controlled_core_experiment.py:562-586`):** `L562` computes `frozen_res = evaluate_frozen_threshold(prepared.y_D, probs_d, self._frozen_threshold)` and `L582` passes `metrics["recall"]` directly to `check_gate("recall_at_1pct_fpr", metrics["recall"])` (`gates.py:9`, floor `>= 0.50`).

### 5.2 Saved Artifact Evidence (Stage D Not Rerun)
- `artifacts/fraud/controlled_core_experiments/task6_xgb_core_n1200_seed42/report.json:3-23` records `"recall": 0.0624` alongside `"fpr": 0.013855203367622871` (`1.39% > 1.0%`), and labels `"recall_at_1pct_fpr=0.0624 >= 0.5 -> FAIL"`.
- `reports/archive/m3/m3_fraud_signal_feature_quality_investigation.md:108` records both `0.0624` (frozen-threshold recall) and `0.0232` (`recall_at_fpr` at `FPR <= 1.0%`).

### 5.3 Impact, Classification & Audit Closure Summary
- **Impact:** Affects **both reporting semantics and general gate correctness**. Labeling frozen-threshold recall at `FPR = 1.39%` as `recall_at_1pct_fpr` is semantically inconsistent; while `task6_xgb_core_n1200_seed42` still fails `>= 0.50` under either metric (`0.0624` and `0.0232` both `< 0.50`), in general a model with `>= 0.50` recall at realized `FPR > 1%` could falsely pass `recall_at_1pct_fpr`.
- **Classification:** **`Resolved`** — `controlled_core_experiment.py:563-582` now separates `frozen_threshold_recall`, `frozen_threshold_fpr`, and `recall_at_1pct_fpr`, passing `recall_at_fpr(prepared.y_D, probs_d, max_fpr=0.01)` to `check_gate("recall_at_1pct_fpr", ...)`, verified by `61 passed` unit tests (`test_m3_metrics.py`, `test_m3_metrics_gates.py`, `test_m3_controlled_core_experiment.py`, `test_m3_reports.py`). Historical `task6_xgb_core_n1200_seed42` artifacts were not rerun or modified.
- **Whole-Report Closure:** All 14 findings across Sections 1–5 are internally consistent: `Architecture Contract Approval: RECONCILED` (`OWN-01`/`OWN-02`/`OWN-03` + `ADR-0006`), `Production Readiness Approval: NOT READY` (deferred Phase 3 `routes.py` wiring, `13`/`17` skipped live PG/Redis tests, `UNV-01`, and `UNV-02`).
