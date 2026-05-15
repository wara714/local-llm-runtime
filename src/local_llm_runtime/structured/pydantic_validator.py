from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from local_llm_runtime.structured.json_parser import JsonExtractor

T = TypeVar("T", bound=BaseModel)


@dataclass
class StructuredValidationResult:
    ok: bool
    value: BaseModel | None = None
    raw_json: dict[str, Any] | None = None
    error: str | None = None
    extracted_text: str | None = None


class StructuredOutputParser:
    def __init__(self) -> None:
        self.extractor = JsonExtractor()

    def parse(self, text: str, schema_model: type[T]) -> StructuredValidationResult:
        parsed = self.extractor.parse(text)
        if not parsed.ok:
            return StructuredValidationResult(ok=False, error=parsed.error, extracted_text=parsed.extracted_text)

        try:
            value = schema_model.model_validate(parsed.value)
            return StructuredValidationResult(
                ok=True,
                value=value,
                raw_json=parsed.value,
                extracted_text=parsed.extracted_text,
            )
        except ValidationError as e:
            return StructuredValidationResult(
                ok=False,
                raw_json=parsed.value,
                error=str(e),
                extracted_text=parsed.extracted_text,
            )
