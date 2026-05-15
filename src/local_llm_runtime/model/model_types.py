from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class NextTokenLogits:
    logits: torch.Tensor
    past_key_values: Any | None = None
