"""OpenAI Responses API compatible request / response schemas.

These models mirror the OpenAI Responses API surface as closely as practical
while mapping to the local inference engine underneath.

Reference: https://platform.openai.com/docs/api-reference/responses
"""

from __future__ import annotations

import time
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared / nested models
# ---------------------------------------------------------------------------

class TextFormat(BaseModel):
    """``text.format`` in the OpenAI request body."""

    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: dict[str, Any] | None = None
    name: str | None = None
    description: str | None = None
    strict: bool | None = None


class Reasoning(BaseModel):
    """``reasoning`` block in the OpenAI request body."""

    effort: Literal["low", "medium", "high"] = "medium"
    summary: Literal["auto", "concise", "detailed"] | None = None


class ToolFunction(BaseModel):
    """Function definition inside a tool."""

    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class Tool(BaseModel):
    """Tool definition (only ``function`` type for now)."""

    type: Literal["function"] = "function"
    function: ToolFunction | None = None
    name: str | None = None


class InputMessage(BaseModel):
    """A single message in the ``input`` array."""

    role: Literal["system", "user", "assistant", "developer"] = "user"
    content: str


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class CreateResponseRequest(BaseModel):
    """POST /v1/responses  request body.

    Follows the OpenAI Responses API shape.  Fields that are not yet
    supported by the local runtime are accepted but silently ignored so
    that existing OpenAI SDK code can be pointed at this server with
    minimal changes.
    """

    model: str = "local"
    input: str | list[InputMessage]
    instructions: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    stop: list[str] | None = None
    seed: int | None = None
    stream: bool = False
    text: TextFormat | None = None
    reasoning: Reasoning | None = None
    tools: list[Tool] | None = None
    tool_choice: str | None = None
    previous_response_id: str | None = None
    store: bool = True
    metadata: dict[str, str] | None = None
    truncation: str | None = None


# ---------------------------------------------------------------------------
# Response – output items
# ---------------------------------------------------------------------------

class OutputContent(BaseModel):
    """A single content piece inside an output message."""

    type: Literal["output_text"] = "output_text"
    text: str = ""
    annotations: list[Any] = Field(default_factory=list)


class OutputMessage(BaseModel):
    """``message`` output item."""

    type: Literal["message"] = "message"
    id: str = Field(default_factory=lambda: f"msg_{uuid4().hex[:12]}")
    status: Literal["completed", "incomplete"] = "completed"
    role: Literal["assistant"] = "assistant"
    content: list[OutputContent] = Field(default_factory=list)


class FunctionCallArguments(BaseModel):
    """Arguments for a function_call output item."""

    name: str
    arguments: str  # JSON-encoded string
    call_id: str = Field(default_factory=lambda: f"call_{uuid4().hex[:12]}")


class OutputFunctionCall(BaseModel):
    """``function_call`` output item."""

    type: Literal["function_call"] = "function_call"
    id: str = Field(default_factory=lambda: f"fc_{uuid4().hex[:12]}")
    status: Literal["completed", "incomplete"] = "completed"
    name: str = ""
    arguments: str = ""
    call_id: str = Field(default_factory=lambda: f"call_{uuid4().hex[:12]}")


class ReasoningSummaryContent(BaseModel):
    type: Literal["summary_text"] = "summary_text"
    text: str = ""


class OutputReasoningSummary(BaseModel):
    """``reasoning`` output item (summary only)."""

    type: Literal["reasoning"] = "reasoning"
    id: str = Field(default_factory=lambda: f"rs_{uuid4().hex[:12]}")
    summary: list[ReasoningSummaryContent] = Field(default_factory=list)


OutputItem = OutputMessage | OutputFunctionCall | OutputReasoningSummary


# ---------------------------------------------------------------------------
# Response – usage
# ---------------------------------------------------------------------------

class ResponseUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


# ---------------------------------------------------------------------------
# Response – top-level
# ---------------------------------------------------------------------------

class CreateResponseResponse(BaseModel):
    """POST /v1/responses  response body."""

    id: str = Field(default_factory=lambda: f"resp_{uuid4().hex[:12]}")
    object: Literal["response"] = "response"
    created_at: int = Field(default_factory=lambda: int(time.time()))
    model: str = "local"
    status: Literal["completed", "incomplete", "failed"] = "completed"
    output: list[OutputItem] = Field(default_factory=list)
    usage: ResponseUsage = Field(default_factory=ResponseUsage)
    metadata: dict[str, str] = Field(default_factory=dict)
    temperature: float | None = None
    top_p: float | None = None
    max_output_tokens: int | None = None
    previous_response_id: str | None = None
    reasoning: Reasoning | None = None
    text: TextFormat | None = None
    # convenience field (not in official API but useful)
    output_text: str | None = None
    error: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# GET /v1/responses/{response_id}
# ---------------------------------------------------------------------------

class GetResponseResponse(CreateResponseResponse):
    """Identical shape — just re-used for the GET endpoint."""

    pass


# ---------------------------------------------------------------------------
# DELETE /v1/responses/{response_id}
# ---------------------------------------------------------------------------

class DeleteResponseResponse(BaseModel):
    id: str
    object: Literal["response"] = "response"
    deleted: bool = True


# ---------------------------------------------------------------------------
# Streaming event models
# ---------------------------------------------------------------------------

class StreamEvent(BaseModel):
    """A single Server-Sent Event payload."""

    type: str
    data: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Models list (GET /v1/models)
# ---------------------------------------------------------------------------

class ModelObject(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "local"


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelObject] = Field(default_factory=list)
