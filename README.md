ocal-llm-runtime

既存のローカルLLMをコアモデルとして使い、`model.generate()` を使わずに `model.forward()` から `logits` を取得し、temperature / top-k / top-p / repetition penalty / greedy sampling などの推論ランタイムを自作するための実験プロジェクトです。

このリポジトリの目的は、本番品質のLLM基盤を作ることではなく、OpenAI Responses API + reasoning model + structured outputs + tool calling の外側構造を、ローカルLLM上で分解して理解することです。

## 現在の実装範囲

実装済み:

- Hugging Face Transformersモデルアダプタ
- Tokenizerアダプタ
- `model.forward()` から next-token logits を取得
- 自作decoder loop
- greedy decoding
- multinomial sampling
- temperature processor
- top-k processor
- top-p processor
- repetition penalty processor
- banned token processor
- min length processor
- stop checker
- token buffer
- Pydantic structured output parser
- Local Responses API風の最小client
- tool call dispatcher
- **FastAPI HTTP API (OpenAI Responses API互換)**
- CLI
- pytest

## 推奨環境

- Python 3.11+
- WSL2 Ubuntu / Linux
- GPUがない場合は小型モデルを使う

軽量モデル例:

```bash
Qwen/Qwen2.5-0.5B-Instruct
HuggingFaceTB/SmolLM2-135M-Instruct
microsoft/Phi-3-mini-4k-instruct  # CPUだと重い可能性あり
```

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

PyTorchは環境によりCUDA版の入れ方が変わるため、必要に応じて公式手順で入れてください。

CPUでまず動作確認するなら、通常のpip installでも動くことがあります。

## テスト

```bash
pytest
```

## HTTP API サーバー (OpenAI Responses API互換)

FastAPIベースのHTTP APIサーバーを提供しています。OpenAI Responses APIと互換性のあるインターフェースで、curl、OpenAI Python SDK、その他のHTTPクライアントからローカルLLMを利用できます。

### サーバー起動

```bash
# 基本起動（モデルは初回リクエスト時にlazy load）
python -m local_llm_runtime.api --port 8000

# モデルをプリロードして起動
python -m local_llm_runtime.api --model Qwen/Qwen2.5-0.5B-Instruct --port 8000

# uvicornを直接使う場合
uvicorn local_llm_runtime.api.app:create_app --factory --host 0.0.0.0 --port 8000
```

### エンドポイント

| Method | Path | 説明 |
|--------|------|------|
| POST | `/v1/responses` | レスポンス生成（同期 or SSEストリーミング） |
| GET | `/v1/responses/{id}` | 保存済みレスポンスの取得 |
| DELETE | `/v1/responses/{id}` | 保存済みレスポンスの削除 |
| GET | `/v1/models` | 利用可能モデル一覧 |
| GET | `/health` | ヘルスチェック |

### API使用例

#### 基本リクエスト

```bash
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "input": "Hello, world!"
  }'
```

#### メッセージ配列形式

```bash
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "input": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Say hello"}
    ]
  }'
```

#### パラメータ指定

```bash
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "input": "Write a haiku",
    "temperature": 0.7,
    "max_output_tokens": 100,
    "top_p": 0.9
  }'
```

#### SSEストリーミング

```bash
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "input": "Tell me a story",
    "stream": true
  }'
```

#### JSON出力指定

```bash
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "input": "Return a JSON object with name and age",
    "text": {"type": "json_object"}
  }'
```

#### reasoning effort指定

```bash
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "input": "Solve this step by step",
    "reasoning": {"effort": "high", "summary": "auto"}
  }'
```

#### レスポンスの取得・削除

```bash
# レスポンスの取得
curl http://localhost:8000/v1/responses/{response_id}

# レスポンスの削除
curl -X DELETE http://localhost:8000/v1/responses/{response_id}
```

#### モデル一覧

```bash
curl http://localhost:8000/v1/models
```

### OpenAI Python SDKとの互換性

OpenAI Python SDKの `base_url` を変更するだけで利用可能です:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",  # ローカルなのでAPIキー不要
)

response = client.responses.create(
    model="local",
    input="Hello, world!",
)
print(response.output_text)
```

### Swagger UI

サーバー起動後、ブラウザで以下にアクセスするとSwagger UIでAPIを試せます:

```
http://localhost:8000/docs
```

## CLI例

### logits確認

```bash
python -m local_llm_runtime.cli.main inspect-logits \
  --model-name Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "DataStage expression Trim(name) means"
```

### 自作decoderで生成

```bash
python -m local_llm_runtime.cli.main generate \
  --model-name Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "Write JSON with key hello" \
  --max-new-tokens 50 \
  --temperature 0
```

## 設計思想

### LLM本体と推論ランタイムを分離する

```text
Tokenizer
  ↓
Existing LLM model.forward()
  ↓
logits
  ↓
Custom logits processors
  ↓
Custom sampler
  ↓
Custom decoder loop
```

### Clineの役割

Clineには、環境依存の修正、pytest修正、型エラー修正、小さな機能追加を任せる想定です。最初から全体設計を変更させないでください。

詳しくは `CLINE_INSTRUCTIONS.md` を参照してください。
