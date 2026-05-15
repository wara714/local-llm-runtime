"""FastAPI application factory.

Usage
-----
    uvicorn local_llm_runtime.api.app:create_app --factory --host 0.0.0.0 --port 8000

Or via the convenience CLI:

    python -m local_llm_runtime.api.server --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from local_llm_runtime.api.routes import router

logger = logging.getLogger(__name__)


def create_app(
    *,
    title: str = "Local LLM Runtime — OpenAI Responses API Compatible",
    version: str = "0.1.0",
) -> FastAPI:
    """Build and return the FastAPI application."""
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] → IN  | func=create_app | file=api/app.py:24 | args=(title={title!r}, version={version!r})", flush=True)  # あとで消す
    # === あとで消す: ここまで ===

    app = FastAPI(
        title=title,
        version=version,
        description=(
            "A local LLM inference runtime that exposes an HTTP API compatible "
            "with the OpenAI Responses API. Backed by Hugging Face Transformers "
            "with a custom decoding loop."
        ),
    )

    # CORS — allow everything for local development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount the v1 router
    app.include_router(router)
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] ← OUT | func=create_app | file=api/app.py:24 | return=<FastAPI app>", flush=True)  # あとで消す
    # === あとで消す: ここまで ===

    # Health check
    @app.get("/health")
    async def health() -> dict[str, str]:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=health | file=api/app.py:55 | args=()", flush=True)  # あとで消す
        result = {"status": "ok"}
        print(f"[DEBUG-TRACE] ← OUT | func=health | file=api/app.py:55 | return={result}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return result

    return app
