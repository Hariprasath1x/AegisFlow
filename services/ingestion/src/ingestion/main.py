"""Main FastAPI application entry point for AegisFlow transaction ingestion."""

from __future__ import annotations

import contextvars
import json
import sys
import uuid
from fastapi import FastAPI, Request
from loguru import logger

from ingestion.api.routes import router

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")


def _json_formatter(record: dict) -> str:
    """Format log records as structured JSON."""
    log_data = {
        "timestamp": record["time"].isoformat(),
        "level": record["level"].name,
        "message": record["message"],
        "module": record["module"],
        "line": record["line"],
    }
    rid = request_id_var.get("")
    if rid:
        log_data["request_id"] = rid
    if record.get("extra"):
        log_data["extra"] = record["extra"]
    return json.dumps(log_data) + "\n"


# Configure Loguru structured JSON logging to stdout
logger.remove()
logger.add(sys.stdout, format=_json_formatter, level="INFO")

# Initialize FastAPI application
app = FastAPI(
    title="AegisFlow ingestion",
    version="0.2.0",
)


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    token = request_id_var.set(rid)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        request_id_var.reset(token)


# Include API routes
app.include_router(router)
