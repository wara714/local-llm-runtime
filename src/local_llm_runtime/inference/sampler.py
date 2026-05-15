from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Sampler:
    do_sample: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=Sampler.__post_init__ | file=inference/sampler.py:13 | args=(do_sample={self.do_sample}, seed={self.seed})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        self.generator = None
        if self.seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(self.seed)
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=Sampler.__post_init__ | file=inference/sampler.py:13 | return=None", flush=True)  # あとで消す
        # === あとで消す: ここまで ===

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] → IN  | func=Sampler.sample | file=inference/sampler.py:19 | args=(logits.shape={logits.shape}, do_sample={self.do_sample})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        if not self.do_sample:
            result = torch.argmax(logits, dim=-1, keepdim=True)
            # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
            print(f"[DEBUG-TRACE] ← OUT | func=Sampler.sample | file=inference/sampler.py:19 | return=(greedy, token_id={int(result[0,0])})", flush=True)  # あとで消す
            # === あとで消す: ここまで ===
            return result

        probs = torch.softmax(logits, dim=-1)
        if self.generator is not None:
            self.generator = self.generator.to(probs.device) if hasattr(self.generator, "to") else self.generator
            result = torch.multinomial(probs, num_samples=1, generator=self.generator)
        else:
            result = torch.multinomial(probs, num_samples=1)
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE] ← OUT | func=Sampler.sample | file=inference/sampler.py:19 | return=(sampled, token_id={int(result[0,0])})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return result
