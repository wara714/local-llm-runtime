from __future__ import annotations

from dataclasses import dataclass


@dataclass
class JsonConstraintState:
    """Very small JSON state tracker.

    This is not a full grammar decoder. It is a lightweight helper for later
    constrained decoding experiments.
    """

    text: str = ""

    def update(self, token_text: str) -> None:
        self.text += token_text

    @property
    def brace_balance(self) -> int:
        balance = 0
        in_string = False
        escape = False
        for ch in self.text:
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                balance += 1
            elif ch == "}":
                balance -= 1
        return balance

    def looks_complete(self) -> bool:
        stripped = self.text.strip()
        return stripped.startswith("{") and stripped.endswith("}") and self.brace_balance == 0
