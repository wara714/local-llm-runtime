"""FastAPI routes — OpenAI Responses API compatible endpoints.

Endpoints
---------
POST   /v1/responses              Create a response (sync or streaming)
GET    /v1/responses/{id}         Retrieve a stored response
DELETE /v1/responses/{id}         Delete a stored response
GET    /v1/models                 List available models
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from local_llm_runtime.api.dependencies import RuntimeState, get_runtime
from local_llm_runtime.api.schemas import (
    CreateResponseRequest,
    CreateResponseResponse,
    DeleteResponseResponse,
    GetResponseResponse,
    ModelListResponse,
    ModelObject,
    OutputContent,
    OutputFunctionCall,
    OutputMessage,
    OutputReasoningSummary,
    Reasoning,
    ReasoningSummaryContent,
    ResponseUsage,
    TextFormat,
)
from local_llm_runtime.inference.generation_config import GenerationConfig
from local_llm_runtime.responses_mock.reasoning import ReasoningPolicy
from local_llm_runtime.structured.json_parser import JsonExtractor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_generation_config(req: CreateResponseRequest) -> GenerationConfig:
    """Map the OpenAI-style request fields to our internal GenerationConfig."""
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] → IN  | func=_build_generation_config | file=api/routes.py:52 | args=(req.model={req.model!r}, req.temperature={req.temperature}, req.max_output_tokens={req.max_output_tokens})", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    kwargs: dict[str, Any] = {}
    if req.max_output_tokens is not None:
        kwargs["max_new_tokens"] = req.max_output_tokens
    if req.temperature is not None:
        kwargs["temperature"] = req.temperature
        if req.temperature > 0:
            kwargs["do_sample"] = True
    if req.top_p is not None:
        kwargs["top_p"] = req.top_p
    if req.top_k is not None:
        kwargs["top_k"] = req.top_k
    if req.stop is not None:
        kwargs["stop"] = req.stop
    if req.seed is not None:
        kwargs["seed"] = req.seed
    result = GenerationConfig(**kwargs)
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] ← OUT | func=_build_generation_config | file=api/routes.py:52 | return={result!r}", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    return result


def _flatten_input(req: CreateResponseRequest) -> str:
    """Convert the ``input`` field (string or message list) to a single prompt string."""
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] → IN  | func=_flatten_input | file=api/routes.py:72 | args=(req.input={req.input!r:.200})", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    parts: list[str] = []
    if req.instructions:
        parts.append(req.instructions)

    if isinstance(req.input, str):
        parts.append(req.input)
    else:
        for msg in req.input:
            if msg.role == "system" or msg.role == "developer":
                parts.insert(0, msg.content)
            else:
                parts.append(msg.content)
    result = "\n".join(parts)
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] ← OUT | func=_flatten_input | file=api/routes.py:72 | return={result!r:.200}", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    return result


def _build_prompt_with_context(
    prompt: str,
    *,
    text_format: TextFormat | None,
    previous_response_id: str | None,
    runtime: RuntimeState,
) -> str:
    """Optionally prepend previous response context and append schema instructions."""
    parts: list[str] = []
    if previous_response_id:
        prev = runtime.state_store.get(previous_response_id)
        if prev is not None:
            parts.append(f"Previous response:\n{prev.output_text}\n")
    parts.append(prompt)
    if text_format and text_format.type == "json_schema" and text_format.json_schema:
        parts.append("\nReturn only valid JSON for this schema:")
        parts.append(json.dumps(text_format.json_schema, indent=2))
    elif text_format and text_format.type == "json_object":
        parts.append("\nReturn only valid JSON.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# POST /v1/responses
# ---------------------------------------------------------------------------

@router.post("/responses", response_model=CreateResponseResponse)
async def create_response(
    req: CreateResponseRequest,
    runtime: RuntimeState = Depends(get_runtime),
) -> CreateResponseResponse | Any:
    """Create a model response (non-streaming)."""
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] → IN  | func=create_response | file=api/routes.py:115 | args=(req.model={req.model!r}, req.input={str(req.input)[:100]!r}, req.stream={req.stream})", flush=True)  # あとで消す
    # === あとで消す: ここまで ===

    # Streaming is handled separately
    if req.stream:
        return await _create_response_stream(req, runtime)

    try:
        # Ensure model is loaded
        model_name = req.model if req.model != "local" else None
        runtime.ensure_loaded(model_name)

        config = _build_generation_config(req)
        prompt = _flatten_input(req)
        prompt = _build_prompt_with_context(
            prompt,
            text_format=req.text,
            previous_response_id=req.previous_response_id,
            runtime=runtime,
        )

        # Determine reasoning policy
        effort = "low"
        if req.reasoning:
            effort = req.reasoning.effort
        policy = ReasoningPolicy(effort=effort)

        assert runtime.decoder is not None
        result = runtime.decoder.generate(prompt, config=config)
        generated_text = result.text

        # Structured output validation + retry
        if req.text and req.text.type in ("json_schema", "json_object"):
            extractor = JsonExtractor()
            validation = extractor.parse(generated_text)
            retries = 0
            while not validation.ok and retries < policy.max_validation_retries:
                retry_prompt = (
                    f"Your previous output was invalid JSON.\n"
                    f"Fix only the JSON. Do not explain.\n\n"
                    f"Original task:\n{prompt}\n\n"
                    f"Invalid output:\n{generated_text}\n\n"
                    f"Error:\n{validation.error or 'unknown'}"
                )
                result = runtime.decoder.generate(retry_prompt, config=config)
                generated_text = result.text
                validation = extractor.parse(generated_text)
                retries += 1

        # Build output items
        output_items = []

        # Add reasoning summary if requested
        if req.reasoning and req.reasoning.summary:
            output_items.append(
                OutputReasoningSummary(
                    summary=[
                        ReasoningSummaryContent(
                            text=f"Generated with reasoning effort: {req.reasoning.effort}"
                        )
                    ]
                )
            )

        # Main message output
        output_items.append(
            OutputMessage(
                content=[OutputContent(text=generated_text)]
            )
        )

        # Build usage
        usage = ResponseUsage(
            input_tokens=len(result.prompt_token_ids),
            output_tokens=len(result.generated_token_ids),
            total_tokens=len(result.prompt_token_ids) + len(result.generated_token_ids),
        )

        response = CreateResponseResponse(
            model=runtime.model_name or "local",
            output=output_items,
            usage=usage,
            temperature=req.temperature,
            top_p=req.top_p,
            max_output_tokens=req.max_output_tokens,
            previous_response_id=req.previous_response_id,
            reasoning=req.reasoning,
            text=req.text,
            metadata=req.metadata or {},
            output_text=generated_text,
        )

        # Store response for later retrieval
        if req.store:
            from local_llm_runtime.responses_mock.response_models import (
                LocalResponse,
                ResponseOutputItem,
            )

            local_resp = LocalResponse(
                id=response.id,
                previous_response_id=req.previous_response_id,
                output_text=generated_text,
                output=[ResponseOutputItem(type="message", content=generated_text)],
            )
            runtime.state_store.put(local_resp)

        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=create_response | file=api/routes.py:115 | return=(id={response.id}, output_text={generated_text[:100]!r})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return response

    except Exception as e:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ✗ EXC | func=create_response | file=api/routes.py:115 | exception={type(e).__name__}: {str(e)[:200]}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        logger.exception("Error creating response")
        return CreateResponseResponse(
            status="failed",
            error={"type": "server_error", "message": str(e)},
        )


# ---------------------------------------------------------------------------
# POST /v1/responses  (streaming via SSE)
# ---------------------------------------------------------------------------

async def _create_response_stream(
    req: CreateResponseRequest,
    runtime: RuntimeState,
) -> Any:
    """Stream response tokens via Server-Sent Events."""
    from sse_starlette.sse import EventSourceResponse

    model_name = req.model if req.model != "local" else None
    runtime.ensure_loaded(model_name)
    config = _build_generation_config(req)
    prompt = _flatten_input(req)
    prompt = _build_prompt_with_context(
        prompt,
        text_format=req.text,
        previous_response_id=req.previous_response_id,
        runtime=runtime,
    )

    response_id = f"resp_{uuid4().hex[:12]}"
    msg_id = f"msg_{uuid4().hex[:12]}"

    async def event_generator():
        # response.created
        yield {
            "event": "response.created",
            "data": json.dumps({
                "type": "response.created",
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": runtime.model_name or "local",
                    "output": [],
                },
            }),
        }

        # response.in_progress
        yield {
            "event": "response.in_progress",
            "data": json.dumps({
                "type": "response.in_progress",
                "response": {"id": response_id, "status": "in_progress"},
            }),
        }

        # output_item.added
        yield {
            "event": "response.output_item.added",
            "data": json.dumps({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": msg_id,
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            }),
        }

        # content_part.added
        yield {
            "event": "response.content_part.added",
            "data": json.dumps({
                "type": "response.content_part.added",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": ""},
            }),
        }

        # Generate tokens and stream deltas
        collected_tokens: list[str] = []
        full_text = ""

        assert runtime.decoder is not None
        assert runtime.tokenizer_adapter is not None

        # We use the decoder's stream_callback to collect tokens
        # But since decoder.generate is synchronous, we run it and
        # stream the result token by token
        result = runtime.decoder.generate(
            prompt,
            config=config,
            stream_callback=lambda token_text: collected_tokens.append(token_text),
        )

        # Emit deltas for each collected token
        for token_text in collected_tokens:
            full_text += token_text
            yield {
                "event": "response.output_text.delta",
                "data": json.dumps({
                    "type": "response.output_text.delta",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": token_text,
                }),
            }

        full_text = result.text

        # output_text.done
        yield {
            "event": "response.output_text.done",
            "data": json.dumps({
                "type": "response.output_text.done",
                "output_index": 0,
                "content_index": 0,
                "text": full_text,
            }),
        }

        # content_part.done
        yield {
            "event": "response.content_part.done",
            "data": json.dumps({
                "type": "response.content_part.done",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": full_text},
            }),
        }

        # output_item.done
        yield {
            "event": "response.output_item.done",
            "data": json.dumps({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": msg_id,
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": full_text}],
                },
            }),
        }

        # response.completed
        usage = {
            "input_tokens": len(result.prompt_token_ids),
            "output_tokens": len(result.generated_token_ids),
            "total_tokens": len(result.prompt_token_ids) + len(result.generated_token_ids),
        }
        yield {
            "event": "response.completed",
            "data": json.dumps({
                "type": "response.completed",
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "completed",
                    "model": runtime.model_name or "local",
                    "output": [
                        {
                            "type": "message",
                            "id": msg_id,
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": full_text}],
                        }
                    ],
                    "usage": usage,
                },
            }),
        }

        # Store for later retrieval
        if req.store:
            from local_llm_runtime.responses_mock.response_models import (
                LocalResponse,
                ResponseOutputItem,
            )

            local_resp = LocalResponse(
                id=response_id,
                previous_response_id=req.previous_response_id,
                output_text=full_text,
                output=[ResponseOutputItem(type="message", content=full_text)],
            )
            runtime.state_store.put(local_resp)

    return EventSourceResponse(event_generator())


# ---------------------------------------------------------------------------
# GET /v1/responses/{response_id}
# ---------------------------------------------------------------------------

@router.get("/responses/{response_id}", response_model=GetResponseResponse)
async def get_response(
    response_id: str,
    runtime: RuntimeState = Depends(get_runtime),
) -> GetResponseResponse:
    """Retrieve a previously stored response."""
    stored = runtime.state_store.get(response_id)
    if stored is None:
        raise HTTPException(status_code=404, detail=f"Response {response_id} not found")

    return GetResponseResponse(
        id=stored.id,
        model=runtime.model_name or "local",
        output=[
            OutputMessage(
                content=[OutputContent(text=stored.output_text or "")]
            )
        ],
        output_text=stored.output_text,
        previous_response_id=stored.previous_response_id,
    )


# ---------------------------------------------------------------------------
# DELETE /v1/responses/{response_id}
# ---------------------------------------------------------------------------

@router.delete("/responses/{response_id}", response_model=DeleteResponseResponse)
async def delete_response(
    response_id: str,
    runtime: RuntimeState = Depends(get_runtime),
) -> DeleteResponseResponse:
    """Delete a stored response."""
    stored = runtime.state_store.get(response_id)
    if stored is None:
        raise HTTPException(status_code=404, detail=f"Response {response_id} not found")

    # Remove from store
    runtime.state_store.responses.pop(response_id, None)
    return DeleteResponseResponse(id=response_id, deleted=True)


# ---------------------------------------------------------------------------
# GET /v1/models
# ---------------------------------------------------------------------------

@router.get("/models", response_model=ModelListResponse)
async def list_models(
    runtime: RuntimeState = Depends(get_runtime),
) -> ModelListResponse:
    """List available models."""
    models = []
    if runtime.model_name:
        models.append(
            ModelObject(id=runtime.model_name, owned_by="local")
        )
    # Always include the default
    default = "Qwen/Qwen2.5-0.5B-Instruct"
    if not runtime.model_name or runtime.model_name != default:
        models.append(ModelObject(id=default, owned_by="local"))
    return ModelListResponse(data=models)
