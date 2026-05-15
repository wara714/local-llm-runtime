from typing import Literal

from pydantic import BaseModel, Field, model_validator


class GenerationConfig(BaseModel):
    max_new_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_k: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    repetition_penalty: float | None = Field(default=None, gt=0.0)
    do_sample: bool = False
    stop: list[str] = Field(default_factory=list)
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    seed: int | None = None
    decoding_strategy: Literal["greedy", "sample"] = "greedy"
    min_new_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def normalize_sampling(self):
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE]   ↔   | func=GenerationConfig.normalize_sampling | file=inference/generation_config.py:20 | args=(temperature={self.temperature}, do_sample={self.do_sample}, decoding_strategy={self.decoding_strategy})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        if self.temperature == 0:
            self.do_sample = False
            self.decoding_strategy = "greedy"
        elif self.do_sample:
            self.decoding_strategy = "sample"
        # === あとで消す: print文デバッグ (loggerが機能しないため一時的に使用) ===
        print(f"[DEBUG-TRACE]   ↔   | func=GenerationConfig.normalize_sampling | file=inference/generation_config.py:20 | return=(do_sample={self.do_sample}, decoding_strategy={self.decoding_strategy})", flush=True)  # あとで消す
        # === あとで消す: ここまで ===
        return self
