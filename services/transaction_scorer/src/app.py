"""FastAPI application for AegisFlow M4 synchronous transaction scoring."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Response, status

from .decision import evaluate_decision
from .registry_loader import LoadedModelBundle, RegistryLoadError, load_model_bundle
from .schemas import ScoreRequest, ScoreResponse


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
        except Exception as exc:
            state.champion = None
            state.challenger = None
            state.ready = False
            state.startup_error = str(exc)
        yield

    app = FastAPI(title="AegisFlow Transaction Scorer", lifespan=lifespan)
    app.state.scorer = state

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
        return {
            "status": "ready",
            "champion_version": state.champion.version,
            "challenger_version": state.challenger.version if state.challenger else None,
            "feature_schema_version": state.champion.feature_schema_version,
            "manifest_sha256": state.champion.manifest_sha256,
        }

    @app.post("/api/v1/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        if not state.ready or state.champion is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Scorer not ready: {state.startup_error or 'champion model unavailable'}",
            )
        try:
            return evaluate_decision(req, champion=state.champion, challenger=state.challenger)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

    return app


app = create_app()
