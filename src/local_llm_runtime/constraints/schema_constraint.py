from __future__ import annotations

from pydantic import BaseModel


class SchemaConstraint(BaseModel):
    """Placeholder for future schema-aware constrained decoding."""

    schema_name: str
    required_keys: list[str] = []
    enum_values: dict[str, list[str]] = {}
