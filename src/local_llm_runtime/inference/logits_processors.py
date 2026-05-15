from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch


@dataclass
class LogitsProcessorContext:
    generated_token_ids: list[int] = field(default_factory=list)
    step: int = 0
    eos_token_id: int | None = None


class LogitsProcessor(Protocol):
    def __call__(self, logits: torch.Tensor, context: LogitsProcessorContext) -> torch.Tensor:
        ...


@dataclass
class TemperatureProcessor:
    temperature: float

    def __call__(self, logits: torch.Tensor, context: LogitsProcessorContext) -> torch.Tensor:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=TemperatureProcessor.__call__ | file=inference/logits_processors.py:25 | args=(temperature={self.temperature}, logits.shape={logits.shape})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        if self.temperature <= 0:
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] ← OUT | func=TemperatureProcessor.__call__ | file=inference/logits_processors.py:25 | return=logits unchanged (temp<=0)", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            return logits
        result = logits / self.temperature
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=TemperatureProcessor.__call__ | file=inference/logits_processors.py:25 | return=logits scaled by temperature={self.temperature}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return result


@dataclass
class TopKProcessor:
    k: int

    def __call__(self, logits: torch.Tensor, context: LogitsProcessorContext) -> torch.Tensor:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=TopKProcessor.__call__ | file=inference/logits_processors.py:35 | args=(k={self.k}, logits.shape={logits.shape})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        if self.k <= 0 or self.k >= logits.shape[-1]:
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] ← OUT | func=TopKProcessor.__call__ | file=inference/logits_processors.py:35 | return=logits unchanged (k out of range)", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            return logits
        values, _ = torch.topk(logits, self.k, dim=-1)
        threshold = values[..., -1, None]
        result = torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=TopKProcessor.__call__ | file=inference/logits_processors.py:35 | return=logits filtered top_k={self.k}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return result


@dataclass
class TopPProcessor:
    p: float

    def __call__(self, logits: torch.Tensor, context: LogitsProcessorContext) -> torch.Tensor:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=TopPProcessor.__call__ | file=inference/logits_processors.py:47 | args=(p={self.p}, logits.shape={logits.shape})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        if self.p >= 1.0:
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] ← OUT | func=TopPProcessor.__call__ | file=inference/logits_processors.py:47 | return=logits unchanged (p>=1.0)", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            return logits
        if self.p <= 0.0:
            raise ValueError("top_p must be > 0")

        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_indices_to_remove = cumulative_probs > self.p
        # Keep the first token above threshold as well, so the distribution is not empty.
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = torch.zeros_like(logits, dtype=torch.bool)
        indices_to_remove.scatter_(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
        result = torch.where(indices_to_remove, torch.full_like(logits, float("-inf")), logits)
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=TopPProcessor.__call__ | file=inference/logits_processors.py:47 | return=logits filtered top_p={self.p}", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return result


@dataclass
class RepetitionPenaltyProcessor:
    penalty: float

    def __call__(self, logits: torch.Tensor, context: LogitsProcessorContext) -> torch.Tensor:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=RepetitionPenaltyProcessor.__call__ | file=inference/logits_processors.py:71 | args=(penalty={self.penalty}, unique_tokens={len(set(context.generated_token_ids))})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        if self.penalty is None or self.penalty == 1.0:
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] ← OUT | func=RepetitionPenaltyProcessor.__call__ | file=inference/logits_processors.py:71 | return=logits unchanged (penalty=1.0 or None)", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            return logits
        if self.penalty <= 0:
            raise ValueError("repetition penalty must be positive")

        processed = logits.clone()
        for token_id in set(context.generated_token_ids):
            token_logits = processed[:, token_id]
            processed[:, token_id] = torch.where(
                token_logits < 0,
                token_logits * self.penalty,
                token_logits / self.penalty,
            )
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=RepetitionPenaltyProcessor.__call__ | file=inference/logits_processors.py:71 | return=logits penalized (penalty={self.penalty})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return processed


@dataclass
class BannedTokenProcessor:
    banned_token_ids: set[int]

    def __call__(self, logits: torch.Tensor, context: LogitsProcessorContext) -> torch.Tensor:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=BannedTokenProcessor.__call__ | file=inference/logits_processors.py:92 | args=(banned_count={len(self.banned_token_ids)})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        if not self.banned_token_ids:
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] ← OUT | func=BannedTokenProcessor.__call__ | file=inference/logits_processors.py:92 | return=logits unchanged (no banned tokens)", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            return logits
        processed = logits.clone()
        for token_id in self.banned_token_ids:
            processed[:, token_id] = float("-inf")
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=BannedTokenProcessor.__call__ | file=inference/logits_processors.py:92 | return=logits with {len(self.banned_token_ids)} tokens banned", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return processed


@dataclass
class MinLengthProcessor:
    min_new_tokens: int

    def __call__(self, logits: torch.Tensor, context: LogitsProcessorContext) -> torch.Tensor:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=MinLengthProcessor.__call__ | file=inference/logits_processors.py:105 | args=(min_new_tokens={self.min_new_tokens}, step={context.step}, eos_token_id={context.eos_token_id})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        if context.eos_token_id is None:
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] ← OUT | func=MinLengthProcessor.__call__ | file=inference/logits_processors.py:105 | return=logits unchanged (no eos_token_id)", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            return logits
        if context.step >= self.min_new_tokens:
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] ← OUT | func=MinLengthProcessor.__call__ | file=inference/logits_processors.py:105 | return=logits unchanged (step >= min_new_tokens)", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            return logits
        processed = logits.clone()
        processed[:, context.eos_token_id] = float("-inf")
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=MinLengthProcessor.__call__ | file=inference/logits_processors.py:105 | return=logits with eos suppressed (step={context.step} < min={self.min_new_tokens})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return processed


def build_default_processors(config) -> list[LogitsProcessor]:
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] → IN  | func=build_default_processors | file=inference/logits_processors.py:115 | args=(temperature={config.temperature}, top_k={config.top_k}, top_p={config.top_p}, repetition_penalty={config.repetition_penalty}, min_new_tokens={config.min_new_tokens})", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    processors: list[LogitsProcessor] = []
    if config.min_new_tokens:
        processors.append(MinLengthProcessor(config.min_new_tokens))
    if config.temperature and config.temperature > 0:
        processors.append(TemperatureProcessor(config.temperature))
    if config.top_k is not None:
        processors.append(TopKProcessor(config.top_k))
    if config.top_p is not None:
        processors.append(TopPProcessor(config.top_p))
    if config.repetition_penalty is not None:
        processors.append(RepetitionPenaltyProcessor(config.repetition_penalty))
    # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
    print(f"[DEBUG-TRACE] ← OUT | func=build_default_processors | file=inference/logits_processors.py:115 | return=processors_count={len(processors)}, types={[type(p).__name__ for p in processors]}", flush=True)  # あとで消す
    # === あとで消す: ここまで ===
    return processors
