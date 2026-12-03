"""FastAPI application for AegisFlow M4 synchronous transaction scoring."""

from __future__ import annotations

import contextvars
import json
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Gauge, Histogram, generate_latest

from .decision import evaluate_decision
from .registry_loader import LoadedModelBundle, RegistryLoadError, load_model_bundle
from .schemas import ScoreRequest, ScoreResponse

_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("scorer_request_id", default="")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        rid = _request_id_var.get("")
        if rid:
            payload["request_id"] = rid
        return json.dumps(payload)


def _get_scorer_logger() -> logging.Logger:
    log = logging.getLogger("aegis.transaction_scorer")
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


logger = _get_scorer_logger()

try:
    SCORER_INFERENCE_SECONDS = Histogram(
        "af_scorer_inference_seconds",
        "Latency of transaction_scorer /api/v1/score inference in seconds",
    )
except ValueError:
    SCORER_INFERENCE_SECONDS = REGISTRY._names_to_collectors["af_scorer_inference_seconds"]

try:
    SCORER_DECISIONS_TOTAL = Counter(
        "af_scorer_decisions_total",
        "Total scoring decisions produced by transaction_scorer",
        ["decision"],
    )
except ValueError:
    SCORER_DECISIONS_TOTAL = REGISTRY._names_to_collectors["af_scorer_decisions_total"]

try:
    SCORER_ERRORS_TOTAL = Counter(
        "af_scorer_errors_total",
        "Total errors in transaction_scorer by reason",
        ["reason"],
    )
except ValueError:
    SCORER_ERRORS_TOTAL = REGISTRY._names_to_collectors["af_scorer_errors_total"]

try:
    SCORER_READY_GAUGE = Gauge(
        "af_scorer_ready",
        "Whether transaction_scorer has loaded a valid champion model (1=ready, 0=not_ready)",
    )
except ValueError:
    SCORER_READY_GAUGE = REGISTRY._names_to_collectors["af_scorer_ready"]


def verify_scorer_key(
    x_service_key: str | None = Header(None, alias="X-Service-Key"),
) -> None:
    """Enforce X-Service-Key on /api/v1/score when SCORER_SERVICE_KEY is configured."""
    expected = os.getenv("SCORER_SERVICE_KEY", "")
    if not expected:
        return
    if not x_service_key or not secrets.compare_digest(x_service_key, expected):
        SCORER_ERRORS_TOTAL.labels(reason="unauthorized").inc()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Service-Key header",
        )


@dataclass
class ScorerState:
    ready: bool = False
    champion: LoadedModelBundle | None = None
    challenger: LoadedModelBundle | None = None
    startup_error: str | None = None
    challenger_error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def create_app(
    *,
    loader_fn: Callable[[], tuple[LoadedModelBundle, LoadedModelBundle | None]] | None = None,
) -> FastAPI:
    """Create FastAPI transaction_scorer app with fail-closed startup validation."""
    state = ScorerState()

    def _default_loader() -> tuple[LoadedModelBundle, LoadedModelBundle | None]:
        from mlflow.tracking import MlflowClient

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri:
            import mlflow

            mlflow.set_tracking_uri(tracking_uri)
        model_name = os.getenv("SCORER_MODEL_NAME", "aegisflow-fraud")
        client = MlflowClient()
        champ = load_model_bundle(client, "champion", model_name=model_name)
        chal: LoadedModelBundle | None = None
        try:
            chal = load_model_bundle(client, "challenger", model_name=model_name)
        except RegistryLoadError as exc:
            if exc.code == "ALIAS_NOT_FOUND":
                state.challenger_error = str(exc)
            else:
                raise
        return champ, chal

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            champ, chal = (loader_fn or _default_loader)()
            state.champion = champ
            state.challenger = chal
            state.ready = True
            state.startup_error = None
            SCORER_READY_GAUGE.set(1)
            logger.info(
                "Scorer startup ready: champion_version=%s challenger_version=%s",
                champ.version,
                chal.version if chal else None,
            )
        except Exception as exc:
            state.champion = None
            state.challenger = None
            state.ready = False
            state.startup_error = str(exc)
            SCORER_READY_GAUGE.set(0)
            logger.error("Scorer startup failed closed: %s", exc)
        yield

    app = FastAPI(title="AegisFlow Transaction Scorer", lifespan=lifespan)
    app.state.scorer = state

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = _request_id_var.set(rid)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            _request_id_var.reset(token)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready(response: Response) -> dict[str, Any]:
        if not state.ready or state.champion is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return {
                "status": "not_ready",
                "error": state.startup_error or "Champion model not loaded",
            }
        out: dict[str, Any] = {
            "status": "ready",
            "champion_version": state.champion.version,
            "challenger_version": state.challenger.version if state.challenger else None,
            "feature_schema_version": state.champion.feature_schema_version,
            "manifest_sha256": state.champion.manifest_sha256,
        }
        if state.challenger is None and state.challenger_error:
            out["challenger_error"] = state.challenger_error
        return out

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post(
        "/api/v1/score",
        dependencies=[Depends(verify_scorer_key)],
        response_model=ScoreResponse,
    )
    def score(req: ScoreRequest) -> ScoreResponse:
        if not state.ready or state.champion is None:
            SCORER_ERRORS_TOTAL.labels(reason="not_ready").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Scorer not ready: {state.startup_error or 'champion model unavailable'}",
            )
        t0 = time.perf_counter()
        try:
            resp = evaluate_decision(req, champion=state.champion, challenger=state.challenger)
            SCORER_DECISIONS_TOTAL.labels(decision=resp.decision).inc()
            logger.info(
                "Scored txn=%s decision=%s champion_version=%s",
                req.transaction_id,
                resp.decision,
                resp.champion_version,
            )
            return resp
        except ValueError as exc:
            SCORER_ERRORS_TOTAL.labels(reason="validation_error").inc()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        finally:
            SCORER_INFERENCE_SECONDS.observe(time.perf_counter() - t0)

    return app


app = create_app()
