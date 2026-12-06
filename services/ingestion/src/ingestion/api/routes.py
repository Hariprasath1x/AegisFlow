"""FastAPI routes for AegisFlow transaction ingestion, health, and observability."""

from __future__ import annotations

import secrets
import time
from typing import Any
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from loguru import logger
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Histogram,
    generate_latest,
)
import httpx
import redis

from ingestion import config, deps, online_features
from ingestion.locks import account_lock
from ingestion.persistence import (
    CurrencyMismatchError,
    DuplicateTransactionConflictError,
    UnknownEntity,
    DuplicateExternalRefError,
    LegacyReconstructionError,
)
from ingestion.redis_reader import ActiveGenerationError, assemble_online_core_vector
from ingestion.schemas import (
    TransactionIn,
    TransactionIngestRequest,
    TransactionOut,
    compare_canonical_fields,
)

router = APIRouter()

# ============================================================================
# Prometheus Metrics (Idempotent Registry Registration)
# ============================================================================

try:
    TRANSACTIONS_TOTAL = Counter(
        "af_transactions_total",
        "Total incoming transactions processed by ingestion endpoint",
        ["result"],
    )
except ValueError:
    TRANSACTIONS_TOTAL = REGISTRY._names_to_collectors["af_transactions_total"]

try:
    ONLINE_FEATURE_SECONDS = Histogram(
        "af_online_feature_seconds",
        "Latency of online feature computation via Redis Lua in seconds",
    )
except ValueError:
    ONLINE_FEATURE_SECONDS = REGISTRY._names_to_collectors["af_online_feature_seconds"]

try:
    SCORER_REQUEST_SECONDS = Histogram(
        "af_scorer_request_seconds",
        "Latency of synchronous M4 transaction_scorer REST call in seconds",
    )
except ValueError:
    SCORER_REQUEST_SECONDS = REGISTRY._names_to_collectors["af_scorer_request_seconds"]

try:
    SCORER_ERRORS_TOTAL = Counter(
        "af_scorer_errors_total",
        "Total M4 scoring or persistence failures by reason",
        ["reason"],
    )
except ValueError:
    SCORER_ERRORS_TOTAL = REGISTRY._names_to_collectors["af_scorer_errors_total"]


def _post_scorer(client: Any, url: str, payload: dict[str, Any], headers: dict[str, str]) -> Any:
    if not headers:
        return client.post(url, json=payload)
    try:
        return client.post(url, json=payload, headers=headers)
    except TypeError:
        return client.post(url, json=payload)


# ============================================================================
# Security / Authentication Dependency
# ============================================================================


def verify_service_key(
    x_service_key: str | None = Header(None, alias="X-Service-Key"),
) -> None:
    """Validate X-Service-Key header using constant-time string comparison."""
    if not x_service_key or not secrets.compare_digest(x_service_key, config.SERVICE_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Service-Key header",
        )


# ============================================================================
# Ingestion Endpoint
# ============================================================================


@router.post(
    "/api/v1/transactions",
    dependencies=[Depends(verify_service_key)],
    response_model=TransactionOut,
)
def ingest_transaction(
    t: TransactionIngestRequest,
    response: Response,
    request: Request,
) -> TransactionOut:
    """Ingest a transaction following the exact lifecycle:

    1. Validate payload (Pydantic).
    2. Commit transaction row and entity edges atomically in PostgreSQL.
    3. Execute Redis Lua online feature calculation.
    4. Return HTTP 201 (new) or 200 (duplicate), or HTTP 503 if Redis fails.
    """
    # 1. Validation is performed automatically by FastAPI before handler execution

    # 2. Persist in database
    store = deps.store()
    try:
        if config.ENABLE_M3_ADMISSION and hasattr(store, "admit_event"):
            inserted = store.admit_event(t).inserted
        else:
            inserted = store.store(t)
    except CurrencyMismatchError as exc:
        TRANSACTIONS_TOTAL.labels(result="currency_mismatch").inc()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Currency mismatch: account requires {exc.expected}, received {exc.got}.",
        )
    except UnknownEntity:
        TRANSACTIONS_TOTAL.labels(result="unknown_entity").inc()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Unknown entity reference: transaction references a non-existent account or counterparty.",
        )
    except DuplicateTransactionConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=exc.detail,
        )
    except DuplicateExternalRefError as exc:
        logger.warning(
            "External reference conflict for transaction {}: exception={}, error_code={}",
            t.id,
            type(exc).__name__,
            exc.error_code,
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Transaction external reference already exists with a different transaction ID",
        )

    # If duplicate ID, retrieve existing transaction and verify payload integrity
    if not inserted:
        try:
            existing = store.get(t.id)
        except LegacyReconstructionError as exc:
            logger.warning(
                "Legacy reconstruction failure for transaction {}: field={}, exception={}, error_code={}",
                t.id,
                exc.field,
                type(exc).__name__,
                exc.error_code,
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "Transaction ID already exists but was recorded with a legacy schema "
                    f"incompatible with the current API version (field: {exc.field}). "
                    "Manual review required."
                ),
            )

        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Transaction conflict detected but record could not be retrieved",
            )
        if not compare_canonical_fields(existing, t):
            # Conflicting payload with existing transaction ID: reject with 409
            # Do NOT update Redis, do NOT modify store, do NOT increment created/duplicate
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Transaction ID already exists with conflicting payload",
            )

    # 2.5 Durable idempotent scoring lookup for duplicate retries (never re-score or mutate Redis)
    if config.ENABLE_M4_SCORING and not inserted and hasattr(store, "get_risk_decision"):
        try:
            persisted_decision = store.get_risk_decision(t.id, account_id=t.account_id)
        except DuplicateTransactionConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=exc.detail)
        except Exception as exc:
            logger.error(f"Failed to read persisted risk decision for transaction {t.id}: {exc}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Failed to verify persisted scoring decision.",
            )
        if persisted_decision is not None:
            TRANSACTIONS_TOTAL.labels(result="duplicate").inc()
            response.status_code = status.HTTP_200_OK
            return TransactionOut(id=t.id, decision=persisted_decision, duplicate=True)

    # 3. Update online feature state in Redis under short-lived fenced per-account lock
    r = deps.redis_client()
    try:
        t0 = time.perf_counter()
        with account_lock(r, t.account_id, ttl_ms=1_000, wait_timeout_s=2.0) as lease:
            with online_features.fenced_by(lease.key, lease.token):
                m2_feats = online_features.update(r, t.feature_input())
        ONLINE_FEATURE_SECONDS.observe(time.perf_counter() - t0)
    except (redis.RedisError, Exception) as exc:
        logger.error(f"Redis feature update failed for transaction {t.id}: {exc}")
        TRANSACTIONS_TOTAL.labels(result="features_pending").inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Transaction stored; online features pending. Please retry.",
        )

    # 4. Synchronous M4 REST scoring (when enabled)
    decision: str | None = None
    if config.ENABLE_M4_SCORING:
        if not config.SCORER_URL:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="M4 scoring enabled but SCORER_URL is not configured.",
            )
        try:
            wire_feats, _snap = assemble_online_core_vector(
                r,
                t,
                m2_feats=m2_feats,
                is_duplicate=not inserted,
                feature_schema_version=config.FEATURE_SCHEMA_VERSION,
            )
        except ActiveGenerationError as exc:
            logger.error(f"Active generation read failed for transaction {t.id}: {exc}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Active behavioural state unavailable ({exc.code}).",
            )

        score_req_payload = {
            "transaction_id": str(t.id),
            "account_id": str(t.account_id),
            "ts": t.ts.isoformat(),
            "amount": str(t.amount),
            "currency": t.currency,
            "channel": t.channel,
            "features": wire_feats,
        }
        scorer_headers: dict[str, str] = {}
        req_id = request.headers.get("X-Request-ID") or response.headers.get("X-Request-ID")
        if req_id:
            scorer_headers["X-Request-ID"] = req_id
        if config.SCORER_SERVICE_KEY:
            scorer_headers["X-Service-Key"] = config.SCORER_SERVICE_KEY

        s_t0 = time.perf_counter()
        try:
            scorer_resp = _post_scorer(
                deps.scorer_client(),
                f"{config.SCORER_URL.rstrip('/')}/api/v1/score",
                score_req_payload,
                scorer_headers,
            )
        except httpx.TimeoutException as exc:
            SCORER_ERRORS_TOTAL.labels(reason="timeout").inc()
            logger.error(f"Scorer timeout for transaction {t.id}: {exc}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Transaction scorer timed out.",
            )
        except httpx.HTTPError as exc:
            SCORER_ERRORS_TOTAL.labels(reason="http_error").inc()
            logger.error(f"Scorer unavailable for transaction {t.id}: {exc}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Transaction scorer unavailable.",
            )
        finally:
            SCORER_REQUEST_SECONDS.observe(time.perf_counter() - s_t0)

        if scorer_resp.status_code != status.HTTP_200_OK:
            SCORER_ERRORS_TOTAL.labels(reason="bad_status").inc()
            logger.error(f"Scorer returned HTTP {scorer_resp.status_code} for transaction {t.id}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Transaction scorer rejected request (HTTP {scorer_resp.status_code}).",
            )

        try:
            body = scorer_resp.json()
            resp_tid = str(body.get("transaction_id", ""))
            resp_decision = body.get("decision")
            if resp_tid != str(t.id) or resp_decision not in {"APPROVE", "REVIEW", "DECLINE"}:
                raise ValueError(f"Invalid scorer payload: {body!r}")
            decision = str(resp_decision)
            champion_score = float(body["champion_score"])
            rule_hits_count = len(body.get("rule_hits") or [])
            rule_forced_decline = bool(body.get("rule_forced_decline", False))
            scorer_version = str(body.get("champion_version", "unknown"))
        except Exception as exc:
            SCORER_ERRORS_TOTAL.labels(reason="invalid_payload").inc()
            logger.error(f"Invalid scorer response for transaction {t.id}: {exc}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Invalid response from transaction scorer.",
            )

        if hasattr(store, "save_risk_assessment"):
            try:
                decision = store.save_risk_assessment(
                    txn_id=t.id,
                    account_id=t.account_id,
                    decision=decision,
                    champion_score=champion_score,
                    rule_hits_count=rule_hits_count,
                    rule_forced_decline=rule_forced_decline,
                    scorer_version=scorer_version,
                )
            except DuplicateTransactionConflictError as exc:
                SCORER_ERRORS_TOTAL.labels(reason="ownership_conflict").inc()
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=exc.detail)
            except Exception as exc:
                SCORER_ERRORS_TOTAL.labels(reason="persistence_error").inc()
                logger.error(f"Failed to persist risk assessment for transaction {t.id}: {exc}")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Scoring completed but durable persistence failed; please retry.",
                )

    # 5. Return appropriate response
    if inserted:
        TRANSACTIONS_TOTAL.labels(result="created").inc()
        response.status_code = status.HTTP_201_CREATED
        return TransactionOut(id=t.id, decision=decision, duplicate=False)
    else:
        TRANSACTIONS_TOTAL.labels(result="duplicate").inc()
        response.status_code = status.HTTP_200_OK
        return TransactionOut(id=t.id, decision=decision, duplicate=True)


# ============================================================================
# Observability & Health Endpoints
# ============================================================================


@router.get("/health")
def health() -> dict[str, str]:
    """Lightweight liveness probe."""
    return {"status": "ok"}


@router.get("/ready")
def readiness(response: Response) -> dict[str, Any]:
    """Independent readiness probe verifying PostgreSQL and Redis reachability."""
    pg_ok = False
    try:
        pg_ok = bool(deps.store().ping())
    except Exception:
        pg_ok = False

    redis_ok = False
    try:
        redis_ok = bool(deps.redis_client().ping())
    except Exception:
        redis_ok = False

    if not (pg_ok and redis_ok):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "not_ready",
            "postgres": "ok" if pg_ok else "unavailable",
            "redis": "ok" if redis_ok else "unavailable",
        }

    return {"status": "ready"}


@router.get("/metrics")
def metrics() -> Response:
    """Prometheus exposition metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
