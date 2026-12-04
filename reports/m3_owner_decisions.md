# AegisFlow M3 — Owner Decision Record (`OWN-01`, `OWN-02`, `OWN-03`)

**Date:** December 4, 2026  
**Repository:** `/Users/hariprasathc/Projects/aegisflow`  
**Branch:** `feature/m3-fraud-models`  
**Frozen M2:** `/Users/hariprasathc/Projects/aegisflow-release-m2` (`release/m2`, untouched)  
**Purpose:** Formalize the three owner policy decisions resolving `OWN-01`, `OWN-02`, and `OWN-03` identified in the M3 architecture-contract consistency audit (`reports/m3_architecture_contract_consistency_audit.md`).

> [!IMPORTANT]
> This document records **approved owner policy decisions only**. Approval of these decisions does **not** mean the corresponding code, test, or ADR updates have been implemented.

---

## 1. Repository & Architecture Context

- **Authoritative Contracts:** `docs/adr/0006-m3-production-feature-identity-contract.md` (`mvp_prod_v2_core`, `23` ordered features; `mvp_prod_v2_extended`, `26` ordered features with B2 activated on 2026-12-04), `docs/adr/0005-m3-fraud-models.md`, `docs/model_card_fraud.md`, and `ml/src/aegis_ml/evaluation/gates.py`.
- **Audit Baseline:** `reports/m3_architecture_contract_consistency_audit.md` and the Phase 0 read-only preflight identified three open policy items (`OWN-01`, `OWN-02`, `OWN-03`) blocking architecture-contract approval.

---

## 2. Approved Owner Decisions

### `OWN-01` — Maximum Future Timestamp Skew (`MAX_FUTURE_SKEW`)

- **Decision ID:** `OWN-01`
- **Status:** **`APPROVED`**
- **Exact Decision:** **`MAX_FUTURE_SKEW = 5 minutes` (`300 seconds`).**
  - Transaction timestamps (`TransactionIn.ts`) must be timezone-aware; timezone-naive timestamps must be rejected (never silently interpreted).
  - Accepted timestamps must be normalized to UTC.
  - Timestamps up to `5 minutes` (`300s`) ahead of the ingestion server's current UTC time are permitted.
  - Timestamps more than `5 minutes` ahead of the ingestion server's current UTC time must be rejected with **HTTP `422`**.
- **Rationale:** Allows reasonable distributed client/gateway clock drift while preventing substantially future-dated transactions from entering the pipeline and poisoning `active_frontier_ts`.
- **Implementation Implications:**
  - `services/ingestion/src/ingestion/schemas.py` (`TransactionIn`, currently checking `tzinfo` only) must be updated in a separate implementation phase (`IMPL-02`) to normalize accepted timestamps to UTC and enforce `ts <= now_utc + 5 minutes` -> `422`.
  - `docs/adr/0006-m3-production-feature-identity-contract.md` (§11, `SPEC-02`) must be updated in a documentation phase to record `MAX_FUTURE_SKEW = 5 minutes (300s)`.
- **Verification Expectations:** Unit and API tests covering timezone-naive rejection (`422`), non-UTC offset normalization to UTC, boundary acceptance at `<= 5 minutes` skew, and rejection (`422`) at `> 5 minutes` skew.

---

### `OWN-02` — Missing-Value Fallback Semantics

- **Decision ID:** `OWN-02`
- **Status:** **`APPROVED`**
- **Exact Decision:** **Preserve all three existing legacy fallbacks** in `mvp_prod_v2_core` and `mvp_prod_v2_extended`:

| Feature | Approved Fallback | Semantic Meaning |
|---|---:|---|
| `amount_zscore` | `0.0` | Insufficient prior history (`w_count < 2`) or zero variance (`variance <= 0`): neutral zero standard-score fallback |
| `seconds_since_prev` | `-1.0` | No prior transaction (`last_ts` absent): sentinel indicating first-seen entity with no inter-transaction interval |
| `prior_velocity_ratio_1h_to_7d` | `0.0` | Empty 7-day denominator (`prior_txn_count_7d == 0`): zero short-to-medium velocity ratio fallback |

  - Preserve these defaults consistently across training, offline evaluation, and online inference (`ml/src/aegis_ml/features/`, `services/ingestion/src/ingestion/redis_reader.py`).
  - Preserve the separately approved device-feature defaults (`device_id=None -> 0.0` for `device_accounts_7d` and `distinct_devices_24h`).
  - Preserve `NaN` (internal) / `null` (JSON wire) for `amount_to_prior_mean_ratio`, `amount_to_prior_max_ratio`, `prior_amount_std`, and `prior_amount_mean_30d` (B2).
  - Do not silently change any feature semantics.
- **Rationale:** Preserves established model-input behavior and avoids unintended training/inference inconsistencies.
- **Implementation Implications:**
  - No runtime feature-logic changes are required where these fallbacks already match across offline and online paths; parity must be verified and preserved.
  - `docs/adr/0006-m3-production-feature-identity-contract.md` (§12, §14, `SPEC-03`) must be updated in a documentation phase to scope the `NaN`/`null` rule to `B2`/`B3`/`B4`/`F03` and explicitly document these approved fallbacks.
- **Verification Expectations:** Retain and expand parity tests verifying identical fallback values (`0.0`, `-1.0`, `0.0`, and `device_id=None -> 0.0`) across offline matrix generation, online `READ_ACTIVE_FEATURES` assembly, and `transaction_scorer` inputs.

---

### `OWN-03` — `lift_over_rules` Promotion Threshold

- **Decision ID:** `OWN-03`
- **Status:** **`APPROVED`**
- **Exact Decision:** **`lift_over_rules >= 0.30` (`30%` relative improvement over rules baseline).**
  - Retain `0.30` (`lift_over(baseline_recall, model_recall) = (model_recall - baseline_recall) / baseline_recall >= 0.30`) as the canonical promotion gate threshold.
  - Treat historical references to `Lift >= 3.0` as inconsistent with this decision.
  - Do not change or weaken existing promotion gates (`Recall @ 1% FPR >= 0.50`, `PR-AUC >= 0.60`, `lift_over_rules >= 0.30`, `ECE <= 0.05`, `typology_detection >= 0.80` @ `min_share=0.30`, `challenger` margin `>= 0.02`).
- **Rationale:** The existing implementation (`ml/src/aegis_ml/evaluation/gates.py:10`), unit tests (`tests/m3/unit/test_m3_metrics_gates.py:345-348`), model card (`docs/model_card_fraud.md:54`), and architecture documentation (`docs/adr/0005-m3-fraud-models.md:23`, `docs/adr/0006-m3-production-feature-identity-contract.md:45, 410`) consistently enforce `0.30`. No verified approval for changing the threshold to `3.0` was established.
- **Implementation Implications:**
  - No code or gate changes are required in `ml/src/aegis_ml/evaluation/gates.py`.
  - Documentation and investigation records containing `Lift >= 3.0` (`reports/m3_fraud_model_investigation.md`, `reports/m3_core_vs_extended_fraud_benchmark.md`, `reports/m3_evaluation_integrity_temporal_validation_audit.md`, `reports/m3_controlled_core_experiment_implementation_readiness_audit.md`, and `reports/m3_task6_xgboost_controlled_experiment.md` note) should be reconciled or cross-referenced in a later documentation task.
- **Verification Expectations:** Retain existing `test_m3_metrics_gates.py` assertions (`0.3000 -> pass`, `0.2999 -> FAIL`).

---

## 3. Consolidated Decision Table

| Decision ID | Topic | Status | Approved Value / Policy | Code Change Required? | ADR / Doc Update Required? |
|---|---|---|---|---|---|
| **`OWN-01`** | `MAX_FUTURE_SKEW` | **`APPROVED`** | `5 minutes` (`300s`), UTC-normalized, tz-naive & `> 5m` -> HTTP `422` | **Yes** (`IMPL-02`, pending) | **Yes** (`ADR-0006 §11`, pending) |
| **`OWN-02`** | Legacy missing-value fallbacks | **`APPROVED`** | Preserve `amount_zscore=0.0`, `seconds_since_prev=-1.0`, `prior_velocity_ratio_1h_to_7d=0.0`, `device_id=None -> 0.0` | **No** *(verify parity)* | **Yes** (`ADR-0006 §12/§14`, pending) |
| **`OWN-03`** | `lift_over_rules` gate | **`APPROVED`** | `>= 0.30` (`30%` relative improvement); `3.0` references non-authoritative | **No** | **Yes** (reconcile `3.0` docs, pending) |

---

## 4. Implementation and verification still pending

1. **Completed at Code + Unit-Test Level (pending live PG/Redis integration):**
   - **`IMPL-02` (`OWN-01`):** `MAX_FUTURE_SKEW = 300` (`config.py:48`), UTC normalization on `TransactionIn`, external `TransactionIngestRequest` `422` enforcement (`schemas.py`, `routes.py`), and historical reconstruction preservation (`43 passed, 17 skipped`, Python `3.12.15`, Pydantic `2.9.2`, FastAPI `0.115.6`).
   - **`IMPL-01`:** Safe publication ordering (`new_meta = ACTIVE -> ptr = <new> -> old_meta = RETIRED`), `old_meta` identity/status validation, lost-response idempotency, reconciliation, and stale-fence zero-reader abandoned `ACTIVE` retirement (`7 passed, 13 skipped` on `FakeRedis` + `lupa`).
   - **Documentation Reconciliation:** `ADR-0006` and `reports/m3_architecture_contract_consistency_audit.md` reconciled with `OWN-01`, `OWN-02`, `OWN-03`, `IMPL-01`, and `IMPL-02`.
2. **Still Pending:**
   - Live PostgreSQL + Redis integration execution for the `17` skipped tests.
   - `UNV-01` / `UNV-02`: Live Redis Cluster `CROSSSLOT` verification, `512mb allkeys-lru` memory/eviction & mid-script OOM testing, and `< 200ms` p95 latency benchmark.
   - `CONFIRMED-MED-01`: Reporting clarification between frozen-threshold recall and retrospective `recall_at_fpr`.

---

## 5. Change control

These approved decisions (`OWN-01`, `OWN-02`, `OWN-03`) are binding policy baselines for M3 remediation. They **must not be altered implicitly** during code, test, or documentation implementation work. Any future change to `MAX_FUTURE_SKEW`, missing-value fallback semantics, or promotion gate thresholds requires an explicit new owner decision record and versioned contract update.
