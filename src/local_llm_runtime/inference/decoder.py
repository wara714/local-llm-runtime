from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from local_llm_runtime.inference.generation_config import GenerationConfig
from local_llm_runtime.inference.logits_processors import (
    LogitsProcessor,
    LogitsProcessorContext,
    build_default_processors,
)
from local_llm_runtime.inference.sampler import Sampler
from local_llm_runtime.inference.stop_checker import StopChecker
from local_llm_runtime.inference.token_buffer import TokenBuffer


@dataclass
class DecodeResult:
    text: str
    generated_token_ids: list[int]
    prompt_token_ids: list[int]


class Decoder:
    """Custom token-by-token decoder.

    This class intentionally does not call Hugging Face `model.generate()`.
    """

    def __init__(self, model_adapter, tokenizer_adapter) -> None:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=Decoder.__init__ | file=inference/decoder.py:32 | args=(model_adapter={type(model_adapter).__name__}, tokenizer_adapter={type(tokenizer_adapter).__name__})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        self.model_adapter = model_adapter
        self.tokenizer_adapter = tokenizer_adapter
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=Decoder.__init__ | file=inference/decoder.py:32 | return=None", flush=True)  # あとで消す
        # === あとで消す: ここまで ===

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        processors: list[LogitsProcessor] | None = None,
        stream_callback: Callable[[str], None] | None = None,
    ) -> DecodeResult:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=Decoder.generate | file=inference/decoder.py:36 | args=(prompt={prompt[:100]!r}, config={config!r}, stream_callback={'set' if stream_callback else 'None'})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        config = config or GenerationConfig()
        eos_token_id = config.eos_token_id
        if eos_token_id is None:
            eos_token_id = self.tokenizer_adapter.eos_token_id

        if config.seed is not None:
            torch.manual_seed(config.seed)

        input_ids = self.tokenizer_adapter.encode(prompt)
        prompt_token_ids = input_ids[0].detach().cpu().tolist()
        buffer = TokenBuffer(prompt_token_ids=prompt_token_ids)
        sampler = Sampler(do_sample=config.do_sample, seed=config.seed)
        stop_checker = StopChecker(stop_strings=config.stop, eos_token_id=eos_token_id)
        processors = processors if processors is not None else build_default_processors(config)

        # Use KV cache for much faster generation (avoid recomputing all tokens each step)
        past_key_values = None

        for step in range(config.max_new_tokens):
            logits, past_key_values = self.model_adapter.next_token_logits(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            context = LogitsProcessorContext(
                generated_token_ids=buffer.generated_token_ids,
                step=step,
                eos_token_id=eos_token_id,
            )
            for processor in processors:
                logits = processor(logits, context)

            next_token = sampler.sample(logits)
            next_token_id = int(next_token[0, 0].detach().cpu())
            buffer.append(next_token_id)

            # With KV cache, only feed the new token (not the full sequence)
            input_ids = torch.tensor([[next_token_id]], dtype=torch.long, device=self.model_adapter.device)
            generated_text = self.tokenizer_adapter.decode(buffer.generated_token_ids)
            if stream_callback is not None:
                stream_callback(self.tokenizer_adapter.token_to_text(next_token_id))

            if stop_checker.should_stop(generated_text, last_token_id=next_token_id):
                break

        result = DecodeResult(
            text=self.tokenizer_adapter.decode(buffer.generated_token_ids),
            generated_token_ids=buffer.generated_token_ids,
            prompt_token_ids=buffer.prompt_token_ids,
        )
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=Decoder.generate | file=inference/decoder.py:36 | return=(text={result.text[:100]!r}, prompt_tokens={len(result.prompt_token_ids)}, gen_tokens={len(result.generated_token_ids)})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return result
