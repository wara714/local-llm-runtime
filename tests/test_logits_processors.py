import torch

from local_llm_runtime.inference.logits_processors import (
    BannedTokenProcessor,
    LogitsProcessorContext,
    RepetitionPenaltyProcessor,
    TemperatureProcessor,
    TopKProcessor,
    TopPProcessor,
)


def test_temperature_processor_divides_logits():
    logits = torch.tensor([[2.0, 4.0]])
    out = TemperatureProcessor(temperature=2.0)(logits, LogitsProcessorContext())
    assert torch.allclose(out, torch.tensor([[1.0, 2.0]]))


def test_top_k_processor_masks_non_top_k():
    logits = torch.tensor([[1.0, 3.0, 2.0]])
    out = TopKProcessor(k=2)(logits, LogitsProcessorContext())
    assert torch.isneginf(out[0, 0])
    assert out[0, 1] == 3.0
    assert out[0, 2] == 2.0


def test_top_p_processor_keeps_at_least_one_token():
    logits = torch.tensor([[10.0, 1.0, 0.0]])
    out = TopPProcessor(p=0.1)(logits, LogitsProcessorContext())
    assert not torch.isneginf(out[0, 0])
    assert torch.isneginf(out[0, 1])
    assert torch.isneginf(out[0, 2])


def test_repetition_penalty_penalizes_seen_token():
    logits = torch.tensor([[2.0, 4.0]])
    out = RepetitionPenaltyProcessor(penalty=2.0)(
        logits, LogitsProcessorContext(generated_token_ids=[1])
    )
    assert out[0, 1] == 2.0


def test_banned_token_processor_masks_token():
    logits = torch.tensor([[1.0, 2.0]])
    out = BannedTokenProcessor({1})(logits, LogitsProcessorContext())
    assert torch.isneginf(out[0, 1])
