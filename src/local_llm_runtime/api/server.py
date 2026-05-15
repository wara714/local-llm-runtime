"""Convenience CLI to start the FastAPI server.

Usage
-----
    python -m local_llm_runtime.api.server
    python -m local_llm_runtime.api.server --model Qwen/Qwen2.5-0.5B-Instruct --port 8000
    python -m local_llm_runtime.api.server --host 0.0.0.0 --port 8080 --reload
"""

from __future__ import annotations

import argparse
import logging
import sys


def main() -> None:
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] → IN  | func=main | file=api/server.py:17 | args=(sys.argv={sys.argv})", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    parser = argparse.ArgumentParser(
        description="Start the Local LLM Runtime HTTP API server"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Hugging Face model name to preload (default: lazy load on first request)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error"],
        help="Log level (default: info)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Optionally preload the model before starting the server
    if args.model:
        from local_llm_runtime.api.dependencies import get_runtime

        runtime = get_runtime()
        logging.info("Preloading model: %s", args.model)
        runtime.load_model(args.model)
        logging.info("Model preloaded successfully")

    import uvicorn

    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE]   ↔   | func=main | file=api/server.py:17 | starting uvicorn on {args.host}:{args.port}", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    uvicorn.run(
        "local_llm_runtime.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
