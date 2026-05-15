from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ReasoningEffort = Literal["low", "medium", "high", "xhigh"]


@dataclass
class ReasoningPolicy:
    effort: ReasoningEffort = "low"

    @property
    def max_validation_retries(self) -> int:
        match self.effort:
            case "low":
                return 0
            case "medium":
                return 1
            case "high":
                return 2
            case "xhigh":
                return 3
        return 0

    @property
    def candidate_count(self) -> int:
        return 3 if self.effort == "xhigh" else 1
