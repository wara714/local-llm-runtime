from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from local_llm_runtime.inference.decoder import Decoder
from local_llm_runtime.inference.generation_config import GenerationConfig
from local_llm_runtime.responses_mock.reasoning import ReasoningPolicy
from local_llm_runtime.responses_mock.response_models import LocalResponse, ResponseOutputItem
from local_llm_runtime.responses_mock.state_store import InMemoryStateStore
from local_llm_runtime.responses_mock.tool_dispatcher import ToolDispatcher
from local_llm_runtime.structured.pydantic_validator import StructuredOutputParser
from local_llm_runtime.structured.retry_manager import RetryPromptBuilder


class LocalResponsesClient:
    """Small local mock of OpenAI Responses API.

    This is intentionally minimal. It focuses on the control surface:
    input, generation config, structured output, reasoning effort, and state.
    """

    def __init__(
        self,
        model_adapter,
        tokenizer_adapter,
        tool_dispatcher: ToolDispatcher | None = None,
        state_store: InMemoryStateStore | None = None,
    ) -> None:
        self.decoder = Decoder(model_adapter=model_adapter, tokenizer_adapter=tokenizer_adapter)
        self.tool_dispatcher = tool_dispatcher or ToolDispatcher()
        self.state_store = state_store or InMemoryStateStore()
        self.structured_parser = StructuredOutputParser()
        self.retry_builder = RetryPromptBuilder()

    def create(
        self,
        *,
        model: str,
        input: str,
        text_format: type[BaseModel] | None = None,
        tools: list[Any] | None = None,
        reasoning: dict[str, Any] | None = None,
        generation_config: GenerationConfig | None = None,
        previous_response_id: str | None = None,
    ) -> LocalResponse:
        del model, tools  # model is already loaded in the adapter. Tools are registered separately.
        policy = ReasoningPolicy(effort=(reasoning or {}).get("effort", "low"))
        config = generation_config or GenerationConfig(max_new_tokens=256, temperature=0.0)

        prompt = self._build_prompt(input=input, text_format=text_format, previous_response_id=previous_response_id)
        result = self.decoder.generate(prompt, config=config)
        output_items = [ResponseOutputItem(type="message", content=result.text)]

        output_parsed = None
        if text_format is not None:
            validation = self.structured_parser.parse(result.text, text_format)
            retries = 0
            while not validation.ok and retries < policy.max_validation_retries:
                retry_prompt = self.retry_builder.build_validation_retry_prompt(
                    original_prompt=input,
                    invalid_output=result.text,
                    error=validation.error or "unknown validation error",
                    schema_model=text_format,
                )
                result = self.decoder.generate(retry_prompt, config=config)
                validation = self.structured_parser.parse(result.text, text_format)
                retries += 1

            if validation.ok:
                output_parsed = validation.value
                output_items.append(ResponseOutputItem(type="structured_output", content=validation.raw_json))
            else:
                output_items.append(ResponseOutputItem(type="error", content=validation.error))

        response = LocalResponse(
            previous_response_id=previous_response_id,
            output_text=result.text,
            output_parsed=output_parsed,
            output=output_items,
        )
        self.state_store.put(response)
        return response

    def _build_prompt(
        self,
        *,
        input: str,
        text_format: type[BaseModel] | None,
        previous_response_id: str | None,
    ) -> str:
        parts = []
        if previous_response_id:
            previous = self.state_store.get(previous_response_id)
            if previous is not None:
                parts.append(f"Previous response:\n{previous.output_text}\n")
        parts.append(input)
        if text_format is not None:
            parts.append("\nReturn only valid JSON for this schema:")
            parts.append(str(text_format.model_json_schema()))
        return "\n".join(parts)
