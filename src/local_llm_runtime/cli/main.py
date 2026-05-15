from __future__ import annotations

import typer
from rich import print

from local_llm_runtime.inference.decoder import Decoder
from local_llm_runtime.inference.generation_config import GenerationConfig
from local_llm_runtime.model.hf_model_adapter import HFModelAdapter
from local_llm_runtime.model.tokenizer_adapter import TokenizerAdapter

app = typer.Typer(help="Local LLM runtime experiments")


@app.command()
def inspect_logits(
    prompt: str = typer.Option(...),
    model_name: str = typer.Option("Qwen/Qwen2.5-0.5B-Instruct"),
    top_k: int = typer.Option(10),
) -> None:
    tokenizer = TokenizerAdapter(model_name)
    model = HFModelAdapter(model_name)
    input_ids = tokenizer.encode(prompt)
    logits, _ = model.next_token_logits(input_ids=input_ids)
    for token_id, text, logit in model.top_tokens(logits, tokenizer, k=top_k):
        print({"token_id": token_id, "text": text, "logit": logit})


@app.command()
def generate(
    prompt: str = typer.Option(...),
    model_name: str = typer.Option("Qwen/Qwen2.5-0.5B-Instruct"),
    max_new_tokens: int = typer.Option(50),
    temperature: float = typer.Option(0.0),
    top_k: int | None = typer.Option(None),
    top_p: float | None = typer.Option(None),
    do_sample: bool = typer.Option(False),
) -> None:
    tokenizer = TokenizerAdapter(model_name)
    model = HFModelAdapter(model_name)
    decoder = Decoder(model_adapter=model, tokenizer_adapter=tokenizer)
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        do_sample=do_sample,
    )
    result = decoder.generate(prompt, config=config)
    print(result.text)


if __name__ == "__main__":
    app()
