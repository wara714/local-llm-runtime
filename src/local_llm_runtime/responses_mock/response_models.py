from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class ResponseOutputItem(BaseModel):
    type: Literal[
        "message",
        "reasoning_summary",
        "tool_call",
        "tool_call_output",
        "structured_output",
        "error",
    ]
    content: Any


class ResponseUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None


class LocalResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"local_resp_{uuid4().hex[:12]}")
    previous_response_id: str | None = None
    output_text: str | None = None
    output_parsed: Any | None = None
    output: list[ResponseOutputItem] = Field(default_factory=list)
    usage: ResponseUsage | None = None
