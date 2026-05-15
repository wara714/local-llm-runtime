from __future__ import annotations

from typing import Any

import torch
from transformers import AutoTokenizer


class TokenizerAdapter:
    """Thin wrapper around a Hugging Face tokenizer."""

    def __init__(self, model_name: str, tokenizer: Any | None = None) -> None:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=TokenizerAdapter.__init__ | file=model/tokenizer_adapter.py:12 | args=(model_name={model_name!r})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        self.model_name = model_name
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=TokenizerAdapter.__init__ | file=model/tokenizer_adapter.py:12 | return=vocab_size={len(self.tokenizer)}, eos_token_id={self.tokenizer.eos_token_id}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===

    def encode(self, text: str, return_tensors: str = "pt") -> torch.Tensor:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=TokenizerAdapter.encode | file=model/tokenizer_adapter.py:18 | args=(text={text[:80]!r}...)", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        encoded = self.tokenizer(text, return_tensors=return_tensors)
        result = encoded["input_ids"]
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=TokenizerAdapter.encode | file=model/tokenizer_adapter.py:18 | return=shape={result.shape}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return result

    def attention_mask(self, text: str, return_tensors: str = "pt") -> torch.Tensor:
        encoded = self.tokenizer(text, return_tensors=return_tensors)
        return encoded["attention_mask"]

    def decode(self, token_ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
            if token_ids and isinstance(token_ids[0], list):
                token_ids = token_ids[0]
        result = self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE]   ↔   | func=TokenizerAdapter.decode | file=model/tokenizer_adapter.py:26 | tokens_count={len(token_ids)} | return={result[:80]!r}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return result

    def token_to_text(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id], skip_special_tokens=False)

    @property
    def eos_token_id(self) -> int | None:
        return self.tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> int | None:
        return self.tokenizer.pad_token_id

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)
