"""Local LLM Runtime — A local inference engine with OpenAI-compatible API."""

from __future__ import annotations

import os

# Auto-enable debug tracing by default for study/learning purposes.
# This instruments all modules/functions with IN/OUT logging.
#
# Tracing is ON by default. To disable:
#   export LLM_DEBUG_TRACE=0
#
# See local_llm_runtime.debug_logger for full documentation.

if os.environ.get("LLM_DEBUG_TRACE", "1") not in ("0", "false", "False", ""):
    from local_llm_runtime.debug_logger import enable_full_tracing
    enable_full_tracing()
