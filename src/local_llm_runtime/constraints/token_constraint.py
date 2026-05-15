from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TokenConstraint:
    banned_token_ids: set[int] = field(default_factory=set)

    def ban(self, token_id: int) -> None:
        self.banned_token_ids.add(token_id)
