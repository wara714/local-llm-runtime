"""Debug logger for tracing function IN/OUT across all modules.

Usage
-----
1. Manual decorator usage:

    from local_llm_runtime.debug_logger import trace

    @trace
    def my_function(x, y):
        return x + y

2. Auto-instrument all modules at startup:

    from local_llm_runtime.debug_logger import enable_full_tracing
    enable_full_tracing()  # patches all functions/methods in local_llm_runtime

3. Environment variable control:

    export LLM_DEBUG_TRACE=1        # Enable tracing
    export LLM_DEBUG_TRACE_LEVEL=DEBUG  # Set log level (DEBUG, INFO, etc.)
    export LLM_DEBUG_TRACE_MAX_LEN=200  # Max repr length for args/return values

Notes
-----
- When LLM_DEBUG_TRACE is not set or "0", the decorator is a no-op (zero overhead).
- Large objects (tensors, long strings) are truncated in the log output.
- Async functions are fully supported.
"""

from __future__ import annotations

import asyncio
import functools
import importlib
import inspect
import logging
import os
import pkgutil
import sys
import time
import types
from typing import Any, Callable, TypeVar

# ---------------------------------------------------------------------------
# Configuration via environment variables
# ---------------------------------------------------------------------------

TRACE_ENABLED = os.environ.get("LLM_DEBUG_TRACE", "1") not in ("0", "false", "False", "")
TRACE_LOG_LEVEL = getattr(logging, os.environ.get("LLM_DEBUG_TRACE_LEVEL", "DEBUG").upper(), logging.DEBUG)
TRACE_MAX_REPR_LEN = int(os.environ.get("LLM_DEBUG_TRACE_MAX_LEN", "200"))

# Project root for computing relative paths
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Logger setup
# ---------------------------------------------------------------------------

_trace_logger = logging.getLogger("local_llm_runtime.trace")

# Ensure the trace logger has at least a StreamHandler so output is visible
if not _trace_logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [TRACE] %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    _trace_logger.addHandler(_handler)
    _trace_logger.setLevel(TRACE_LOG_LEVEL)
    _trace_logger.propagate = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_repr(obj: Any, max_len: int = TRACE_MAX_REPR_LEN) -> str:
    """Return a truncated repr of an object, safe for logging."""
    try:
        r = repr(obj)
    except Exception:
        r = f"<{type(obj).__name__}: repr failed>"
    if len(r) > max_len:
        return r[: max_len - 3] + "..."
    return r


def _format_args(args: tuple, kwargs: dict) -> str:
    """Format function arguments for logging."""
    parts = [_safe_repr(a) for a in args]
    parts += [f"{k}={_safe_repr(v)}" for k, v in kwargs.items()]
    return ", ".join(parts)


def _get_source_location(func: Callable) -> str:
    """Get the relative file path and line number of a function."""
    try:
        source_file = inspect.getfile(func)
        source_line = inspect.getsourcelines(func)[1]
        # Make path relative to project root
        rel_path = os.path.relpath(source_file, _PROJECT_ROOT)
        return f"{rel_path}:{source_line}"
    except (TypeError, OSError):
        return "?:?"


# ---------------------------------------------------------------------------
# Core trace decorator
# ---------------------------------------------------------------------------

F = TypeVar("F", bound=Callable[..., Any])


def trace(func: F) -> F:
    """Decorator that logs function IN (arguments) and OUT (return value).

    Supports both sync and async functions.
    If TRACE_ENABLED is False, returns the function unchanged (no overhead).
    """
    if not TRACE_ENABLED:
        return func

    qualname = func.__qualname__
    module = getattr(func, "__module__", "?")
    location = _get_source_location(func)
    full_name = f"{qualname}"
    header = f"[{location}] {full_name}"

    if asyncio.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            call_args = _format_args(args, kwargs)
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] → IN  | func={qualname} | file={location} | args=({call_args})", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            _trace_logger.log(TRACE_LOG_LEVEL, "→ IN  %s(%s)", header, call_args)
            t0 = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                elapsed = (time.perf_counter() - t0) * 1000
                # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
                print(f"[DEBUG-TRACE] ← OUT | func={qualname} | file={location} | return={_safe_repr(result)} | {elapsed:.1f}ms", flush=True)  # あとで消す
                # === あとで消す: ここまで ===
                _trace_logger.log(
                    TRACE_LOG_LEVEL,
                    "← OUT %s → %s  [%.1fms]",
                    header,
                    _safe_repr(result),
                    elapsed,
                )
                return result
            except Exception as exc:
                elapsed = (time.perf_counter() - t0) * 1000
                # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
                print(f"[DEBUG-TRACE] ✗ EXC | func={qualname} | file={location} | exception={type(exc).__name__}: {_safe_repr(str(exc))} | {elapsed:.1f}ms", flush=True)  # あとで消す
                # === あとで消す: ここまで ===
                _trace_logger.log(
                    TRACE_LOG_LEVEL,
                    "✗ EXC %s raised %s: %s  [%.1fms]",
                    header,
                    type(exc).__name__,
                    _safe_repr(str(exc)),
                    elapsed,
                )
                raise

        return async_wrapper  # type: ignore[return-value]

    else:

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            call_args = _format_args(args, kwargs)
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] → IN  | func={qualname} | file={location} | args=({call_args})", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            _trace_logger.log(TRACE_LOG_LEVEL, "→ IN  %s(%s)", header, call_args)
            t0 = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                elapsed = (time.perf_counter() - t0) * 1000
                # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
                print(f"[DEBUG-TRACE] ← OUT | func={qualname} | file={location} | return={_safe_repr(result)} | {elapsed:.1f}ms", flush=True)  # あとで消す
                # === あとで消す: ここまで ===
                _trace_logger.log(
                    TRACE_LOG_LEVEL,
                    "← OUT %s → %s  [%.1fms]",
                    header,
                    _safe_repr(result),
                    elapsed,
                )
                return result
            except Exception as exc:
                elapsed = (time.perf_counter() - t0) * 1000
                # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
                print(f"[DEBUG-TRACE] ✗ EXC | func={qualname} | file={location} | exception={type(exc).__name__}: {_safe_repr(str(exc))} | {elapsed:.1f}ms", flush=True)  # あとで消す
                # === あとで消す: ここまで ===
                _trace_logger.log(
                    TRACE_LOG_LEVEL,
                    "✗ EXC %s raised %s: %s  [%.1fms]",
                    header,
                    type(exc).__name__,
                    _safe_repr(str(exc)),
                    elapsed,
                )
                raise

        return sync_wrapper  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Auto-instrumentation: patch all functions/methods in a module
# ---------------------------------------------------------------------------

_INSTRUMENTED_MODULES: set[str] = set()

# Functions/methods to skip (dunder methods that shouldn't be traced)
_SKIP_NAMES = frozenset({
    "__init_subclass__",
    "__subclasshook__",
    "__class_getitem__",
    "__repr__",
    "__str__",
    "__hash__",
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "__del__",
    "__sizeof__",
    "__reduce__",
    "__reduce_ex__",
    "__getattr__",
    "__setattr__",
    "__delattr__",
    "__getattribute__",
    "__set_name__",
})


def _should_instrument(name: str, obj: Any) -> bool:
    """Determine if a name/object pair should be instrumented."""
    if name in _SKIP_NAMES:
        return False
    if not callable(obj):
        return False
    if isinstance(obj, type):
        return False  # We handle classes separately
    if getattr(obj, "_trace_instrumented", False):
        return False
    return True


def instrument_module(module: types.ModuleType) -> None:
    """Patch all top-level functions and class methods in a module with tracing."""
    module_name = module.__name__
    if module_name in _INSTRUMENTED_MODULES:
        return
    _INSTRUMENTED_MODULES.add(module_name)
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] instrument_module | module={module_name}", flush=True)  # あとで消す
    # === あとで消す: ここまで ===

    for attr_name in dir(module):
        if attr_name.startswith("__") and attr_name.endswith("__") and attr_name in _SKIP_NAMES:
            continue

        try:
            obj = getattr(module, attr_name)
        except (AttributeError, ImportError):
            continue

        # Instrument top-level functions defined in this module
        if inspect.isfunction(obj) and getattr(obj, "__module__", None) == module_name:
            if _should_instrument(attr_name, obj):
                wrapped = trace(obj)
                wrapped._trace_instrumented = True  # type: ignore[attr-defined]
                setattr(module, attr_name, wrapped)

        # Instrument class methods
        elif inspect.isclass(obj) and getattr(obj, "__module__", None) == module_name:
            _instrument_class(obj)


def _instrument_class(cls: type) -> None:
    """Patch all methods of a class with tracing."""
    for attr_name in list(vars(cls)):
        if attr_name in _SKIP_NAMES:
            continue

        obj = vars(cls)[attr_name]

        if isinstance(obj, staticmethod):
            inner = obj.__func__
            if _should_instrument(attr_name, inner):
                wrapped = trace(inner)
                wrapped._trace_instrumented = True  # type: ignore[attr-defined]
                setattr(cls, attr_name, staticmethod(wrapped))

        elif isinstance(obj, classmethod):
            inner = obj.__func__
            if _should_instrument(attr_name, inner):
                wrapped = trace(inner)
                wrapped._trace_instrumented = True  # type: ignore[attr-defined]
                setattr(cls, attr_name, classmethod(wrapped))

        elif inspect.isfunction(obj):
            if _should_instrument(attr_name, obj):
                wrapped = trace(obj)
                wrapped._trace_instrumented = True  # type: ignore[attr-defined]
                setattr(cls, attr_name, wrapped)


# ---------------------------------------------------------------------------
# Enable full tracing across the entire package
# ---------------------------------------------------------------------------

_full_tracing_enabled = False


def enable_full_tracing() -> None:
    """Import and instrument ALL modules in the local_llm_runtime package.

    Call this at application startup to enable comprehensive IN/OUT tracing
    for every function and method in the project.

    Example::

        from local_llm_runtime.debug_logger import enable_full_tracing
        enable_full_tracing()
    """
    global _full_tracing_enabled
    if _full_tracing_enabled:
        return
    _full_tracing_enabled = True

    if not TRACE_ENABLED:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print("[DEBUG-TRACE] enable_full_tracing | Tracing is disabled (LLM_DEBUG_TRACE=0)", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        _trace_logger.info("Tracing is disabled (LLM_DEBUG_TRACE=0)")
        return

    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print("[DEBUG-TRACE] enable_full_tracing | ENABLING FULL DEBUG TRACING for local_llm_runtime", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    _trace_logger.info("=" * 60)
    _trace_logger.info("ENABLING FULL DEBUG TRACING for local_llm_runtime")
    _trace_logger.info("=" * 60)

    import local_llm_runtime

    package_path = local_llm_runtime.__path__
    package_name = local_llm_runtime.__name__

    # Walk all submodules
    for importer, modname, ispkg in pkgutil.walk_packages(
        path=package_path,
        prefix=package_name + ".",
    ):
        # Skip this module itself to avoid recursion issues
        if modname == __name__:
            continue

        try:
            mod = importlib.import_module(modname)
            instrument_module(mod)
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] enable_full_tracing | Instrumented: {modname}", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            _trace_logger.debug("Instrumented: %s", modname)
        except Exception as e:
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] enable_full_tracing | Could not instrument {modname}: {e}", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            _trace_logger.warning("Could not instrument %s: %s", modname, e)

    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] enable_full_tracing | Full tracing enabled for {len(_INSTRUMENTED_MODULES)} modules", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    _trace_logger.info("Full tracing enabled for %d modules", len(_INSTRUMENTED_MODULES))


# ---------------------------------------------------------------------------
# Convenience: instrument specific modules by name
# ---------------------------------------------------------------------------

def instrument_modules(*module_names: str) -> None:
    """Instrument specific modules by their fully-qualified names.

    Example::

        from local_llm_runtime.debug_logger import instrument_modules
        instrument_modules(
            "local_llm_runtime.inference.decoder",
            "local_llm_runtime.inference.sampler",
        )
    """
    for name in module_names:
        try:
            mod = importlib.import_module(name)
            instrument_module(mod)
        except Exception as e:
            _trace_logger.warning("Could not instrument %s: %s", name, e)
