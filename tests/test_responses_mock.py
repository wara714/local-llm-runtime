import torch
from pydantic import BaseModel

from local_llm_runtime.inference.generation_config import GenerationConfig
from local_llm_runtime.responses_mock.client import LocalResponsesClient


class TinySchema(BaseModel):
    a: int


class DummyTokenizer:
    eos_token_id = 0

    def encode(self, text):
        return torch.tensor([[1]])

    def decode(self, token_ids, skip_special_tokens=True):
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        mapping = {2: '{"a": 1}', 0: ""}
        return "".join(mapping.get(int(t), "") for t in token_ids)

    def token_to_text(self, token_id):
        return self.decode([token_id], skip_special_tokens=False)


class DummyModel:
    device = torch.device("cpu")

    def next_token_logits(self, input_ids, use_cache=False):
        logits = torch.full((1, 3), -100.0)
        if input_ids.shape[-1] == 1:
            logits[0, 2] = 10.0
        else:
            logits[0, 0] = 10.0
        return logits, None


def test_local_responses_client_structured_output():
    client = LocalResponsesClient(model_adapter=DummyModel(), tokenizer_adapter=DummyTokenizer())
    response = client.create(
        model="dummy",
        input="return json",
        text_format=TinySchema,
        generation_config=GenerationConfig(max_new_tokens=2, temperature=0),
    )
    assert response.output_parsed.a == 1
