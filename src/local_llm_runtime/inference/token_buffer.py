from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TokenBuffer:
    prompt_token_ids: list[int] = field(default_factory=list)
    generated_token_ids: list[int] = field(default_factory=list)

    def append(self, token_id: int) -> None:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE]   ↔   | func=TokenBuffer.append | file=inference/token_buffer.py:11 | args=(token_id={token_id}, buffer_len={len(self.generated_token_ids)})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        self.generated_token_ids.append(token_id)

    @property
    def all_token_ids(self) -> list[int]:
        return [*self.prompt_token_ids, *self.generated_token_ids]

    def __len__(self) -> int:
        return len(self.generated_token_ids)
