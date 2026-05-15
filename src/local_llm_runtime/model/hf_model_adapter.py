from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM


class HFModelAdapter:
    """Hugging Face causal LM adapter.

    This class intentionally exposes `forward` and `next_token_logits` instead of
    using `model.generate()`, because the project goal is to implement the
    inference runtime ourselves.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        torch_dtype: str | torch.dtype | None = None,
    ) -> None:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=HFModelAdapter.__init__ | file=model/hf_model_adapter.py:17 | args=(model_name={model_name!r}, device={device!r})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        self.model_name = model_name
        self.device_name = device
        # Default to float16 for faster inference and lower memory usage
        if torch_dtype is None:
            torch_dtype = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device if device == "auto" else None,
            trust_remote_code=True,
        )
        if device != "auto":
            self.model.to(device)
        self.model.eval()
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=HFModelAdapter.__init__ | file=model/hf_model_adapter.py:17 | return=model loaded on device={self.device}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===

    @property
    def device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any | None = None,
        use_cache: bool = False,
    ):
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

    @torch.no_grad()
    def next_token_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Any | None]:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=HFModelAdapter.next_token_logits | file=model/hf_model_adapter.py:64 | args=(input_ids.shape={input_ids.shape}, use_cache={use_cache}, has_past_kv={past_key_values is not None})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = outputs.logits[:, -1, :]
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=HFModelAdapter.next_token_logits | file=model/hf_model_adapter.py:64 | return=(logits.shape={logits.shape})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return logits, getattr(outputs, "past_key_values", None)

    def top_tokens(self, logits: torch.Tensor, tokenizer, k: int = 10) -> list[tuple[int, str, float]]:
        values, indices = torch.topk(logits[0].detach().cpu(), k=k)
        return [
            (int(idx), tokenizer.token_to_text(int(idx)), float(value))
            for idx, value in zip(indices, values, strict=True)
        ]
