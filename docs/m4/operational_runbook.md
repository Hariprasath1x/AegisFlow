# AegisFlow M4 Operational Runbook

## 1. Service Health & Readiness Semantics
- **`GET /health`**: Lightweight process liveness probe (`200 {"status": "ok"}`). Does not check downstream dependencies.
- **`GET /ready` (`ingestion`)**: Verifies PostgreSQL (`store().ping()`) and Redis (`redis_client().ping()`). Returns `503` if either is unreachable.
- **`GET /ready` (`transaction_scorer`)**: Verifies `aegisflow-fraud@champion` is loaded with valid `columns.json`, `frequency_encoding.json` (`frequency_encoding_sha256`), `manifest_sha256`, and `calibrator` from the same MLflow `run_id`. Returns `503` fail-closed if absent or invalid.
- **`GET /metrics`**: Prometheus exposition on both `ingestion` (`af_transactions_total`, `af_online_feature_seconds`, `af_scorer_request_seconds`, `af_scorer_errors_total`) and `transaction_scorer` (`af_scorer_inference_seconds`, `af_scorer_decisions_total`, `af_scorer_errors_total`, `af_scorer_ready`).

## 2. Incomplete Scoring (`SCORING PENDING`) Recovery
- When `POST /api/v1/transactions` returns HTTP `503` after committing the `transactions` row (e.g., scorer timeout or unavailability), the transaction remains in `SCORING PENDING` (present in `transactions`, absent in `risk_assessments`).
- Safe client retry with the identical `TransactionIn` payload and `id` passes `compare_canonical_fields`, detects `get_risk_decision() is None`, recomputes/reads active Redis features idempotently, invokes `transaction_scorer`, persists into `risk_assessments`, and returns HTTP `200` (`duplicate=True`).

## 3. MLflow Champion Promotion & Rollback
- Compare current champion and challenger without mutating aliases:
  ```bash
  PYTHONPATH=ml/src:. .venv-m2/bin/python scripts/champion.py --compare
  ```
- Promote qualifying challenger (re-validates all M3 gates; never bypasses gates):
  ```bash
  PYTHONPATH=ml/src:. .venv-m2/bin/python scripts/champion.py --promote --actor <operator>
  ```
- Roll back to `previous_champion`:
  ```bash
  PYTHONPATH=ml/src:. .venv-m2/bin/python scripts/champion.py --rollback --actor <operator>
  ```
- Restart or reload `transaction_scorer` after alias change so `load_model_bundle` picks up the new version.

## 4. Redis Active Generation Recovery
- If `READ_ACTIVE_FEATURES` fails closed (`MISSING_ACTIVE_GEN` or `MISSING_FEAT_KEY`), rebuild the account's active generation from PostgreSQL authoritative state (`behavioral_commit_groups` / `account_behavioral_state`) via `build_and_verify_generation` + `publish_generation` under `fenced_account_lock`.
