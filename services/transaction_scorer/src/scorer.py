"""Entrypoint for AegisFlow M4 transaction_scorer service."""

from __future__ import annotations

import os
import uvicorn

from .app import app


def main() -> None:
    host = os.getenv("SCORER_HOST", "0.0.0.0")
    port = int(os.getenv("SCORER_PORT", "8001"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
