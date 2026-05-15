from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StopChecker:
    stop_strings: list[str] = field(default_factory=list)
    eos_token_id: int | None = None

    def should_stop(self, generated_text: str, last_token_id: int | None = None) -> bool:
        if self.eos_token_id is not None and last_token_id == self.eos_token_id:
            return True
        return any(stop in generated_text for stop in self.stop_strings)
