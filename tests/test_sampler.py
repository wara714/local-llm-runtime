import torch

from local_llm_runtime.inference.sampler import Sampler


def test_greedy_sampler_returns_argmax():
    logits = torch.tensor([[1.0, 3.0, 2.0]])
    next_token = Sampler(do_sample=False).sample(logits)
    assert int(next_token[0, 0]) == 1


def test_sampling_returns_valid_shape():
    logits = torch.tensor([[1.0, 3.0, 2.0]])
    next_token = Sampler(do_sample=True, seed=1).sample(logits)
    assert next_token.shape == (1, 1)
