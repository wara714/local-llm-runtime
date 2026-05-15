from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class JsonParseResult:
    ok: bool
    value: Any | None = None
    error: str | None = None
    extracted_text: str | None = None


class JsonExtractor:
    """Extracts the first plausible JSON object from model text."""

    def extract_object_text(self, text: str) -> str | None:
        start = text.find("{")
        if start == -1:
            return None

        balance = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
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
                if balance == 0:
                    return text[start : i + 1]
        return None

    def parse(self, text: str) -> JsonParseResult:
        object_text = self.extract_object_text(text)
        if object_text is None:
            return JsonParseResult(ok=False, error="No JSON object found", extracted_text=None)
        try:
            return JsonParseResult(ok=True, value=json.loads(object_text), extracted_text=object_text)
        except json.JSONDecodeError as e:
            return JsonParseResult(ok=False, error=str(e), extracted_text=object_text)
