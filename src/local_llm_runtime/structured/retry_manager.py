from __future__ import annotations

from pydantic import BaseModel


class RetryPromptBuilder:
    def build_validation_retry_prompt(
        self,
        *,
        original_prompt: str,
        invalid_output: str,
        error: str,
        schema_model: type[BaseModel],
    ) -> str:
        schema = schema_model.model_json_schema()
        return f"""
Your previous output was invalid for the required JSON schema.
Fix only the JSON. Do not explain.

Original task:
{original_prompt}

Invalid output:
{invalid_output}

Validation error:
{error}

Required JSON schema:
{schema}
""".strip()
