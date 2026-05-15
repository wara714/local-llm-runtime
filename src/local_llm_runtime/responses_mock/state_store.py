from __future__ import annotations

from dataclasses import dataclass, field

from local_llm_runtime.responses_mock.response_models import LocalResponse


@dataclass
class InMemoryStateStore:
    responses: dict[str, LocalResponse] = field(default_factory=dict)

    def put(self, response: LocalResponse) -> None:
        self.responses[response.id] = response

    def get(self, response_id: str) -> LocalResponse | None:
        return self.responses.get(response_id)
