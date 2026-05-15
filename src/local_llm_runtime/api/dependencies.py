"""Dependency injection for the FastAPI application.

Manages model lifecycle (lazy loading) and provides shared state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from local_llm_runtime.inference.decoder import Decoder
from local_llm_runtime.responses_mock.state_store import InMemoryStateStore
from local_llm_runtime.responses_mock.tool_dispatcher import ToolDispatcher

logger = logging.getLogger(__name__)


@dataclass
class RuntimeState:
    """Holds the loaded model, tokenizer, decoder, and shared state."""

    model_name: str | None = None
    model_adapter: Any = None
    tokenizer_adapter: Any = None
    decoder: Decoder | None = None
    state_store: InMemoryStateStore = field(default_factory=InMemoryStateStore)
    tool_dispatcher: ToolDispatcher = field(default_factory=ToolDispatcher)
    _loading: bool = False

    @property
    def is_loaded(self) -> bool:
        return self.decoder is not None

    def load_model(self, model_name: str) -> None:
        """Load (or reload) the model and tokenizer."""
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=RuntimeState.load_model | file=api/dependencies.py:35 | args=(model_name={model_name!r})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        if self.model_name == model_name and self.is_loaded:
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] ← OUT | func=RuntimeState.load_model | file=api/dependencies.py:35 | return=already loaded, skipping", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            return

        logger.info("Loading model: %s", model_name)
        # Lazy import to avoid heavy torch import at module level
        from local_llm_runtime.model.hf_model_adapter import HFModelAdapter
        from local_llm_runtime.model.tokenizer_adapter import TokenizerAdapter

        self.tokenizer_adapter = TokenizerAdapter(model_name)
        self.model_adapter = HFModelAdapter(model_name)
        self.decoder = Decoder(
            model_adapter=self.model_adapter,
            tokenizer_adapter=self.tokenizer_adapter,
        )
        self.model_name = model_name
        logger.info("Model loaded: %s", model_name)
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=RuntimeState.load_model | file=api/dependencies.py:35 | return=model loaded: {model_name!r}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===

    def ensure_loaded(self, model_name: str | None = None) -> None:
        """Ensure a model is loaded. Uses default if none specified."""
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=RuntimeState.ensure_loaded | file=api/dependencies.py:54 | args=(model_name={model_name!r}, is_loaded={self.is_loaded})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        target = model_name or self.model_name or "Qwen/Qwen2.5-0.5B-Instruct"
        if not self.is_loaded or self.model_name != target:
            self.load_model(target)
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=RuntimeState.ensure_loaded | file=api/dependencies.py:54 | return=model ready: {self.model_name!r}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===


# Singleton runtime state
_runtime: RuntimeState | None = None


def get_runtime() -> RuntimeState:
    """Get or create the global runtime state."""
    global _runtime
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] → IN  | func=get_runtime | file=api/dependencies.py:65 | args=(existing={_runtime is not None})", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    if _runtime is None:
        _runtime = RuntimeState()
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] ← OUT | func=get_runtime | file=api/dependencies.py:65 | return=RuntimeState(model={_runtime.model_name!r}, loaded={_runtime.is_loaded})", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    return _runtime


def reset_runtime() -> None:
    """Reset the global runtime state (useful for testing)."""
    global _runtime
    _runtime = None
