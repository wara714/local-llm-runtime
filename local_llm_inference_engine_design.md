# ローカルLLM推論ランタイム自作プロジェクト 設計書

## 0. この設計書の目的

本プロジェクトの目的は、既存のローカルLLMをコアモデルとして利用しつつ、`temperature` 以降の推論ランタイム、構造化出力制御、Responses API風の外側制御、DataStage XML → IR → PySpark変換の土台を自作することである。

今回の主目的は、いきなり高精度なDataStage変換AIを作ることではなく、LLMアプリケーションの内部構造を部品単位で理解し、自分で制御できる形にすることである。

---

## 1. 基本方針

### 1.1 やること

- 既存のローカルLLMを使う
  - 例: Qwen系、Phi系、Llama系など
- Hugging Face Transformersでモデルを読み込む
- `model.forward()` から `logits` を取得する
- `logits` 以降の処理を自作する
  - temperature
  - top-k
  - top-p
  - repetition penalty
  - greedy decoding
  - multinomial sampling
  - stop sequence
  - max tokens
  - JSON制約
  - Pydantic validation
  - retry
  - tool calling風制御
- OpenAI Responses API風の実行レイヤーを自作する
- DataStage XML → IR → PySpark generator の土台を作る

### 1.2 やらないこと

- Transformer本体を自作しない
- Attentionを自作しない
- tokenizerを自作しない
- LLMをゼロから事前学習しない
- 最初から本物のDataStage全仕様を網羅しない
- 最初からFabricへ自動デプロイしない
- 最初からproduction品質にしない

### 1.3 今回の思想

```text
モデルの脳は借りる。
ただし、脳が出した候補をどう選び、どう制御し、どう検証し、どう外部ツールと接続するかは自作する。
```

---

## 2. 全体アーキテクチャ

```text
User / CLI / HTTP Client (curl, OpenAI SDK, etc.)
  ↓
FastAPI HTTP API Layer (OpenAI Responses API互換)
  ├─ POST /v1/responses       (生成リクエスト、同期 or SSEストリーミング)
  ├─ GET  /v1/responses/{id}  (レスポンス取得)
  ├─ DELETE /v1/responses/{id} (レスポンス削除)
  └─ GET  /v1/models          (モデル一覧)
  ↓
Prompt Builder
  ↓
Tokenizer
  ↓
Existing Local LLM
  ↓
model.forward()
  ↓
logits
  ↓
Custom Inference Engine
  ├─ Logits Processor
  │   ├─ temperature
  │   ├─ top-k
  │   ├─ top-p
  │   ├─ repetition penalty
  │   ├─ banned tokens
  │   └─ JSON constraint
  │
  ├─ Sampler
  │   ├─ greedy
  │   └─ multinomial sampling
  │
  ├─ Token Buffer
  ├─ Stop Checker
  └─ Detokenizer
  ↓
Raw Text / JSON Candidate
  ↓
Structured Output Layer
  ├─ JSON parser
  ├─ Pydantic validator
  └─ retry manager
  ↓
Responses API Mock
  ├─ response object
  ├─ previous_response_id
  ├─ reasoning_effort
  ├─ hidden scratchpad
  ├─ tool call dispatcher
  └─ final output
  ↓
DataStage Conversion Layer
  ├─ XML parser
  ├─ Raw IR
  ├─ Validated IR
  ├─ PySpark generator
  └─ validation report
```

---

## 3. 技術スタック

### 3.1 言語・実行環境

- Python 3.11以上
- WSL2 Ubuntu または Linux
- GPUがあればCUDA利用
- GPUがなければ小型モデルでCPU実験

### 3.2 主要ライブラリ

```text
transformers
accelerate
torch
pydantic
fastapi
uvicorn
sse-starlette
pytest
typer
rich
lxml
networkx
black
ruff
mypy
```

### 3.3 任意ライブラリ

```text
bitsandbytes
sentencepiece
protobuf
jsonschema
```

---

## 4. ディレクトリ構成

```text
local-llm-runtime/
  README.md
  pyproject.toml
  .env.example
  .gitignore

  src/
    local_llm_runtime/
      __init__.py

      config/
        __init__.py
        settings.py

      model/
        __init__.py
        hf_model_adapter.py
        tokenizer_adapter.py
        model_types.py

      inference/
        __init__.py
        decoder.py
        sampler.py
        logits_processors.py
        stop_checker.py
        token_buffer.py
        generation_config.py

      constraints/
        __init__.py
        json_constraint.py
        schema_constraint.py
        token_constraint.py

      structured/
        __init__.py
        json_parser.py
        pydantic_validator.py
        retry_manager.py

      responses_mock/
        __init__.py
        client.py
        response_models.py
        reasoning.py
        tool_dispatcher.py
        state_store.py

      datastage/
        __init__.py
        xml_parser.py
        graph_builder.py
        ir_models.py
        expression_models.py
        sample_xml.py

      pyspark_gen/
        __init__.py
        generator.py
        code_formatter.py
        templates.py

      validation/
        __init__.py
        ir_validation.py
        code_validation.py
        report.py

      cli/
        __init__.py
        main.py

      api/
        __init__.py
        __main__.py
        app.py
        dependencies.py
        routes.py
        schemas.py
        server.py

  tests/
    test_sampler.py
    test_logits_processors.py
    test_decoder.py
    test_json_parser.py
    test_pydantic_validator.py
    test_responses_mock.py
    test_datastage_xml_parser.py
    test_ir_models.py
    test_pyspark_generator.py
```

---

## 5. 実装フェーズ

## Phase 1: Hugging Faceモデルからlogitsを取得する

### 目的

既存モデルを読み込み、`generate()` を使わず、`model.forward()` から自分で `logits` を取得できるようにする。

### 完了条件

- 任意のpromptをtokenizeできる
- model.forwardを呼べる
- 最後のtoken位置のlogitsを取得できる
- logitsのshapeを表示できる
- top 10 token候補を表示できる

### 実装対象

```text
src/local_llm_runtime/model/hf_model_adapter.py
src/local_llm_runtime/model/tokenizer_adapter.py
```

### 想定インターフェース

```python
class HFModelAdapter:
    def __init__(self, model_name: str, device: str = "auto") -> None:
        ...

    def forward(self, input_ids, attention_mask=None, past_key_values=None):
        ...

    def next_token_logits(self, input_ids, attention_mask=None, past_key_values=None):
        ...
```

```python
class TokenizerAdapter:
    def encode(self, text: str):
        ...

    def decode(self, token_ids: list[int]) -> str:
        ...

    def token_to_text(self, token_id: int) -> str:
        ...
```

### CLI例

```bash
python -m local_llm_runtime.cli.main inspect-logits \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "DataStage expression Trim(name) means"
```

---

## Phase 2: 自作decoding loopを作る

### 目的

Hugging Faceの `model.generate()` を使わず、自前で1 tokenずつ生成する。

### 完了条件

- max_tokens分だけtokenを生成できる
- greedy decodingができる
- 生成途中のtokenを逐次表示できる
- stop tokenで停止できる

### 実装対象

```text
src/local_llm_runtime/inference/decoder.py
src/local_llm_runtime/inference/token_buffer.py
src/local_llm_runtime/inference/stop_checker.py
```

### 基本ループ

```python
for step in range(config.max_new_tokens):
    logits = model.next_token_logits(input_ids)
    next_token_id = sampler.sample(logits)
    token_buffer.append(next_token_id)

    if stop_checker.should_stop(token_buffer):
        break
```

### 注意点

最初はKV cacheを使わなくてよい。正しく動いてから高速化する。

---

## Phase 3: Samplerを実装する

### 目的

`logits` から次tokenを選ぶ処理を自作する。

### 実装対象

```text
src/local_llm_runtime/inference/sampler.py
src/local_llm_runtime/inference/generation_config.py
```

### 対応するsampling方式

#### 3.1 Greedy

最もlogitが高いtokenを選ぶ。

```python
next_token = torch.argmax(logits, dim=-1)
```

#### 3.2 Multinomial sampling

softmax後の確率分布からサンプリングする。

```python
probs = torch.softmax(logits, dim=-1)
next_token = torch.multinomial(probs, num_samples=1)
```

---

## Phase 4: Logits Processorを実装する

### 目的

sampling前にlogitsを加工する仕組みを作る。

### 実装対象

```text
src/local_llm_runtime/inference/logits_processors.py
```

### 共通インターフェース

```python
class LogitsProcessor:
    def __call__(self, logits, context):
        raise NotImplementedError
```

### 実装するprocessor

#### 4.1 TemperatureProcessor

```text
logits = logits / temperature
```

- temperatureが低いほど確率分布が尖る
- temperatureが高いほど確率分布が平坦になる
- temperature=0はgreedyとして扱う

#### 4.2 TopKProcessor

上位k個以外のlogitsを `-inf` にする。

#### 4.3 TopPProcessor

確率上位から累積確率pに達するまでのtokenだけを残す。

#### 4.4 RepetitionPenaltyProcessor

既に出たtokenのlogitを下げる。

#### 4.5 BannedTokenProcessor

禁止tokenを出せないようにする。

#### 4.6 MinLengthProcessor

一定長まではEOSを禁止する。

---

## Phase 5: JSON制約付きdecodingを作る

### 目的

生成後にJSON validationするだけでなく、生成中に明らかに不正なtokenを抑制する。

### 実装対象

```text
src/local_llm_runtime/constraints/json_constraint.py
src/local_llm_runtime/constraints/token_constraint.py
```

### 最初に対応する制約

- `{` で始める
- 文字列キーを出す
- `:` を出す
- 値を出す
- `,` または `}` を出す
- 括弧の対応を取る
- JSON文字列中かどうかを状態管理する

### 最初は完全なJSON grammar decoderでなくてよい

初期版は以下でよい。

```text
生成後にJSON parse
失敗したらretry
ただし、明らかにJSONを壊すstop tokenや不要な前置きは抑制
```

### 将来的な発展

- schema-aware constrained decoding
- enum値のtoken制約
- key順序制約
- 必須key制約

---

## Phase 6: PydanticによるStructured Outputを作る

### 目的

OpenAI Structured Outputs相当の仕組みを、ローカルで再現する。

### 実装対象

```text
src/local_llm_runtime/structured/json_parser.py
src/local_llm_runtime/structured/pydantic_validator.py
src/local_llm_runtime/structured/retry_manager.py
```

### 処理フロー

```text
raw_text
  ↓
JSON extract
  ↓
json.loads
  ↓
Pydantic model_validate
  ↓
成功: parsed object
失敗: validation error
  ↓
retry promptを作成
```

### インターフェース案

```python
class StructuredOutputParser:
    def parse(self, text: str, schema_model: type[BaseModel]):
        ...
```

### Retry時にLLMへ渡す情報

- 元の出力
- validation error
- 期待するschema
- 修正指示

例:

```text
Your previous output was invalid JSON for the required schema.
Fix only the JSON. Do not explain.

Validation error:
{error}

Required schema:
{schema}
```

---

## Phase 7: Responses API風モックを作る

### 目的

OpenAI Responses APIの外側構造をローカルで再現する。

### 実装対象

```text
src/local_llm_runtime/responses_mock/client.py
src/local_llm_runtime/responses_mock/response_models.py
src/local_llm_runtime/responses_mock/reasoning.py
src/local_llm_runtime/responses_mock/tool_dispatcher.py
src/local_llm_runtime/responses_mock/state_store.py
```

### 目標インターフェース

```python
client = LocalResponsesClient(model_adapter=model, tokenizer=tokenizer)

response = client.create(
    model="local-qwen",
    input="Convert this DataStage XML to IR",
    text_format=StageIR,
    tools=[parse_datastage_xml, generate_pyspark],
    reasoning={"effort": "medium"},
)
```

### Response object例

```python
class LocalResponse(BaseModel):
    id: str
    previous_response_id: str | None = None
    output_text: str | None = None
    output_parsed: BaseModel | None = None
    output: list[ResponseOutputItem]
    usage: ResponseUsage | None = None
```

### Output item種類

```text
message
reasoning_summary
tool_call
tool_call_output
structured_output
error
```

---

## Phase 8: reasoning_effortを外側ループで再現する

### 目的

OpenAIのreasoning modelそのものは再現できないが、外側の制御として近い振る舞いを実装する。

### effort定義

```text
low:
  1回生成して終わり

medium:
  生成 → Pydantic validation → 失敗時1回retry

high:
  生成 → validation → self-review → retry → risk report

xhigh:
  複数候補生成 → validation → ranking → best選択 → risk report
```

### 実装対象

```text
src/local_llm_runtime/responses_mock/reasoning.py
```

### 注意

ここでのreasoningはモデル内部のhidden reasoningではなく、外側のorchestratorによる探索・検証・再試行である。

---

## Phase 9: Tool Calling風制御を作る

### 目的

LLMが外部関数を呼ぶような流れを再現する。

### 実装対象

```text
src/local_llm_runtime/responses_mock/tool_dispatcher.py
```

### tool定義例

```python
def parse_datastage_xml(xml_text: str) -> dict:
    ...
```

```python
def generate_pyspark(ir: dict) -> str:
    ...
```

### tool call形式

ローカルでは、まずJSONでtool callを出させる。

```json
{
  "tool_call": {
    "name": "parse_datastage_xml",
    "arguments": {
      "xml_text": "..."
    }
  }
}
```

### tool call処理フロー

```text
LLM出力
  ↓
JSON parse
  ↓
tool_callがあるか判定
  ↓
tool_dispatcherで関数実行
  ↓
tool resultを次promptに入れる
  ↓
LLM再呼び出し
```

---

## Phase 10: DataStage XML Parserを作る

### 目的

LLMにXML構文解析を任せず、Pythonで確実にparseする。

### 実装対象

```text
src/local_llm_runtime/datastage/xml_parser.py
src/local_llm_runtime/datastage/graph_builder.py
src/local_llm_runtime/datastage/ir_models.py
```

### 最初に扱うDataStage風XML

本物のDataStage XMLは複雑なので、初期実装では簡略版XMLから始める。

```xml
<Job name="sample_job">
  <Stage id="s1" name="ReadCustomer" type="source">
    <Property name="format">csv</Property>
    <Property name="path">Files/customer.csv</Property>
  </Stage>

  <Stage id="s2" name="TransformCustomer" type="transformer">
    <Derivation target="full_name">
      Trim(first_name) : ' ' : Trim(last_name)
    </Derivation>
    <Derivation target="adult_flag">
      age >= 20
    </Derivation>
  </Stage>

  <Stage id="s3" name="WriteCustomer" type="sink">
    <Property name="format">delta</Property>
    <Property name="table">customer_output</Property>
  </Stage>

  <Link from="s1" to="s2" />
  <Link from="s2" to="s3" />
</Job>
```

---

## Phase 11: IR定義

### 目的

LLM、XML parser、PySpark generatorの間で共通に使う中間表現を定義する。

### 実装対象

```text
src/local_llm_runtime/datastage/ir_models.py
```

### IR例

```python
from pydantic import BaseModel, Field
from typing import Literal

class IRLink(BaseModel):
    source_stage_id: str
    target_stage_id: str

class IRExpression(BaseModel):
    target_column: str
    source_expression: str
    pyspark_expression: str | None = None
    confidence: float | None = None
    risk: Literal["low", "medium", "high"] | None = None

class IRStage(BaseModel):
    id: str
    name: str
    stage_type: Literal[
        "source",
        "transformer",
        "filter",
        "join",
        "lookup",
        "aggregate",
        "sort",
        "sink",
        "unknown",
    ]
    properties: dict[str, str] = Field(default_factory=dict)
    expressions: list[IRExpression] = Field(default_factory=list)

class DataStageJobIR(BaseModel):
    job_name: str
    stages: list[IRStage]
    links: list[IRLink]
```

---

## Phase 12: DataStage式 → PySpark式変換

### 目的

Transformer式の変換だけをまずLLMに任せる。

### 変換例

```text
DataStage:
Trim(first_name) : ' ' : Trim(last_name)

PySpark:
F.concat(F.trim(F.col("first_name")), F.lit(" "), F.trim(F.col("last_name")))
```

### LLMに渡すprompt例

```text
You are a DataStage expression to PySpark expression converter.
Return only JSON.

Input expression:
{expression}

Required JSON schema:
{
  "target_column": "string",
  "source_expression": "string",
  "pyspark_expression": "string",
  "confidence": "number between 0 and 1",
  "risk": "low | medium | high"
}
```

### 重要ルール

- LLMにジョブ全体を直接変換させない
- まず1式ずつ変換する
- Pydantic validationを必須にする
- confidenceとriskを必須にする

---

## Phase 13: PySpark Generatorを作る

### 目的

Validated IRからPySparkコードを決定的に生成する。

### 実装対象

```text
src/local_llm_runtime/pyspark_gen/generator.py
src/local_llm_runtime/pyspark_gen/templates.py
src/local_llm_runtime/pyspark_gen/code_formatter.py
```

### 方針

LLMにPySparkコード全体を書かせない。PySparkコードはIRからルールベースで生成する。

### 生成例

```python
from pyspark.sql import functions as F

# Source: ReadCustomer
df_s1 = spark.read.option("header", True).csv("Files/customer.csv")

# Transformer: TransformCustomer
df_s2 = (
    df_s1
    .withColumn("full_name", F.concat(F.trim(F.col("first_name")), F.lit(" "), F.trim(F.col("last_name"))))
    .withColumn("adult_flag", F.col("age") >= F.lit(20))
)

# Sink: WriteCustomer
df_s2.write.mode("overwrite").format("delta").saveAsTable("customer_output")
```

---

## Phase 14: Validation Layer

### 目的

生成結果の正しさをLLM任せにしない。

### 実装対象

```text
src/local_llm_runtime/validation/ir_validation.py
src/local_llm_runtime/validation/code_validation.py
src/local_llm_runtime/validation/report.py
```

### 最初に行う検証

- IRのPydantic validation
- stage idの重複チェック
- linkの参照先stage存在チェック
- source stageが存在するか
- sink stageが存在するか
- transformer expressionにpyspark_expressionがあるか
- high risk expressionが存在するか

### 将来的な検証

- PySpark構文チェック
- unit test実行
- sample dataで結果比較
- row count比較
- null count比較
- join後件数比較
- lineage比較

---

## Phase 15: CLIを作る

### 目的

Clineや人間が動作確認しやすいようにCLIを用意する。

### 実装対象

```text
src/local_llm_runtime/cli/main.py
```

### コマンド案

```bash
# logits確認
python -m local_llm_runtime.cli.main inspect-logits --prompt "hello"

# 自作decoderで生成
python -m local_llm_runtime.cli.main generate --prompt "hello" --max-new-tokens 50

# DataStage XMLをIRに変換
python -m local_llm_runtime.cli.main xml-to-ir path/to/your_job.xml

# DataStage式をPySpark式に変換
python -m local_llm_runtime.cli.main expr-to-pyspark "Trim(name)"

# XMLからPySparkコードを生成
python -m local_llm_runtime.cli.main xml-to-pyspark path/to/your_job.xml
```

---

## Phase 16: FastAPI HTTP APIを作る

### 目的

OpenAI Responses APIと互換性のあるHTTP APIを提供し、外部クライアント（curl、OpenAI Python SDK、その他HTTPクライアント）からローカルLLMを利用できるようにする。

### 実装対象

```text
src/local_llm_runtime/api/__init__.py
src/local_llm_runtime/api/__main__.py
src/local_llm_runtime/api/app.py
src/local_llm_runtime/api/dependencies.py
src/local_llm_runtime/api/routes.py
src/local_llm_runtime/api/schemas.py
src/local_llm_runtime/api/server.py
```

### エンドポイント

| Method | Path | 説明 |
|--------|------|------|
| POST | `/v1/responses` | レスポンス生成（同期 or SSEストリーミング） |
| GET | `/v1/responses/{id}` | 保存済みレスポンスの取得 |
| DELETE | `/v1/responses/{id}` | 保存済みレスポンスの削除 |
| GET | `/v1/models` | 利用可能モデル一覧 |
| GET | `/health` | ヘルスチェック |

### OpenAI Responses APIとの互換性

以下のフィールドをサポートする:

- `model` — 使用するモデル名
- `input` — 文字列またはメッセージ配列
- `instructions` — システムプロンプト
- `temperature`, `top_p`, `top_k` — サンプリングパラメータ
- `max_output_tokens` — 最大生成トークン数
- `stop` — 停止シーケンス
- `stream` — SSEストリーミング有効化
- `text.format` — `text`, `json_object`, `json_schema`
- `reasoning.effort` — `low`, `medium`, `high`
- `tools` — ツール定義（将来対応）
- `previous_response_id` — 会話継続
- `store` — レスポンス保存
- `metadata` — メタデータ

### ストリーミングイベント

SSEストリーミング時は以下のイベントを送信する:

```text
response.created
response.in_progress
response.output_item.added
response.content_part.added
response.output_text.delta    (トークンごと)
response.output_text.done
response.content_part.done
response.output_item.done
response.completed
```

### サーバー起動方法

```bash
# 基本起動
python -m local_llm_runtime.api --port 8000

# モデルプリロード付き
python -m local_llm_runtime.api --model Qwen/Qwen2.5-0.5B-Instruct --port 8000

# uvicorn直接
uvicorn local_llm_runtime.api.app:create_app --factory --host 0.0.0.0 --port 8000
```

### 使用例

```bash
# 基本リクエスト
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "local", "input": "Hello, world!"}'

# ストリーミング
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "local", "input": "Hello", "stream": true}'

# JSON出力指定
curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "local", "input": "Return JSON", "text": {"type": "json_object"}}'
```

---

## 6. GenerationConfig設計

```python
from pydantic import BaseModel
from typing import Literal

class GenerationConfig(BaseModel):
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float | None = None
    do_sample: bool = False
    stop: list[str] = []
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    seed: int | None = None
    decoding_strategy: Literal["greedy", "sample"] = "greedy"
```

---

## 7. LocalResponsesClient設計

```python
class LocalResponsesClient:
    def __init__(
        self,
        model_adapter,
        tokenizer_adapter,
        tool_dispatcher=None,
        state_store=None,
    ):
        ...

    def create(
        self,
        *,
        model: str,
        input: str,
        text_format=None,
        tools: list | None = None,
        reasoning: dict | None = None,
        generation_config: GenerationConfig | None = None,
        previous_response_id: str | None = None,
    ) -> LocalResponse:
        ...
```

---

## 8. Clineへの実装指示順序

Clineには以下の順序で依頼する。

### Task 1

プロジェクトのPythonパッケージ構成、`pyproject.toml`、README、pytest設定を作る。

### Task 2

HFModelAdapterとTokenizerAdapterを実装し、promptからlogitsを取得してtop 10 tokenを表示するCLIを作る。

### Task 3

Greedy decodingだけの自作Decoderを実装する。

### Task 4

TemperatureProcessor、TopKProcessor、TopPProcessor、RepetitionPenaltyProcessorを実装し、unit testを作る。

### Task 5

Samplerを実装し、greedyとsamplingを切り替えられるようにする。

### Task 6

StopCheckerとTokenBufferを実装する。

### Task 7

StructuredOutputParserを実装し、JSON抽出、Pydantic validation、失敗時retry prompt生成を作る。

### Task 8

LocalResponsesClientの最小版を実装する。

### Task 9

reasoning_effort low / medium / high の外側ループを実装する。

### Task 10

ToolDispatcherを実装し、tool_call風JSONを検出してPython関数を呼べるようにする。

### Task 11

簡略版DataStage XML Parserを実装する。

### Task 12

DataStageJobIR、IRStage、IRExpression、IRLinkをPydanticで定義する。

### Task 13

DataStage式をPySpark式に変換するLLM呼び出しを作る。

### Task 14

IRからPySparkコードを生成するdeterministic generatorを作る。

### Task 15

XML → IR → expression conversion → PySpark code generation の一気通貫CLIを作る。

---

## 9. 最初のMVP

### 入力

```xml
<Job name="sample_job">
  <Stage id="s1" name="ReadCustomer" type="source">
    <Property name="format">csv</Property>
    <Property name="path">Files/customer.csv</Property>
  </Stage>

  <Stage id="s2" name="TransformCustomer" type="transformer">
    <Derivation target="full_name">
      Trim(first_name) : ' ' : Trim(last_name)
    </Derivation>
  </Stage>

  <Stage id="s3" name="WriteCustomer" type="sink">
    <Property name="format">delta</Property>
    <Property name="table">customer_output</Property>
  </Stage>

  <Link from="s1" to="s2" />
  <Link from="s2" to="s3" />
</Job>
```

### 出力1: IR

```json
{
  "job_name": "sample_job",
  "stages": [
    {
      "id": "s1",
      "name": "ReadCustomer",
      "stage_type": "source",
      "properties": {
        "format": "csv",
        "path": "Files/customer.csv"
      },
      "expressions": []
    },
    {
      "id": "s2",
      "name": "TransformCustomer",
      "stage_type": "transformer",
      "properties": {},
      "expressions": [
        {
          "target_column": "full_name",
          "source_expression": "Trim(first_name) : ' ' : Trim(last_name)",
          "pyspark_expression": "F.concat(F.trim(F.col('first_name')), F.lit(' '), F.trim(F.col('last_name')))",
          "confidence": 0.9,
          "risk": "low"
        }
      ]
    },
    {
      "id": "s3",
      "name": "WriteCustomer",
      "stage_type": "sink",
      "properties": {
        "format": "delta",
        "table": "customer_output"
      },
      "expressions": []
    }
  ],
  "links": [
    {
      "source_stage_id": "s1",
      "target_stage_id": "s2"
    },
    {
      "source_stage_id": "s2",
      "target_stage_id": "s3"
    }
  ]
}
```

### 出力2: PySpark

```python
from pyspark.sql import functions as F

# Source: ReadCustomer
df_s1 = spark.read.option("header", True).csv("Files/customer.csv")

# Transformer: TransformCustomer
df_s2 = df_s1.withColumn(
    "full_name",
    F.concat(F.trim(F.col("first_name")), F.lit(" "), F.trim(F.col("last_name")))
)

# Sink: WriteCustomer
df_s2.write.mode("overwrite").format("delta").saveAsTable("customer_output")
```

---

## 10. テスト方針

### 10.1 unit test

- temperatureでlogitsが正しく割られる
- top-kで上位k個以外が抑制される
- top-pで累積確率p以内に制限される
- greedyで最大logit tokenが選ばれる
- JSON parserが前後の自然文を除去できる
- Pydantic validationが成功/失敗を返す
- XML parserがstage/link/property/derivationを抽出できる
- PySpark generatorが期待文字列を生成できる

### 10.2 integration test

- sample XML → IR
- IR → expression変換
- IR → PySpark
- Responses mockでstructured output取得

---

## 11. 設計上の重要原則

### 原則1: LLMに全部やらせない

XML parse、graph確定、PySparkコード全体生成はLLMに直接任せない。

### 原則2: LLM出力は必ずPydanticで検証する

自然文出力を後続処理に直接渡さない。

### 原則3: IRを中心にする

DataStage XML、LLM、PySpark generatorの接点はすべてIRに集約する。

### 原則4: 失敗を前提にする

LLM出力は壊れる前提で、retry、risk、validation reportを設計に入れる。

### 原則5: まずは簡略版DataStage XMLでよい

本物のDataStage XMLにすぐ対応しようとしない。

### 原則6: 推論ランタイムとResponses Mockを分ける

`decoder.py` はtoken生成だけを担当する。
`responses_mock/client.py` はtool calling、structured output、reasoning_effortを担当する。

---

## 12. 将来拡張

### 12.1 KV Cache対応

最初は毎回全文forwardでよい。後で `past_key_values` を使って高速化する。

### 12.2 LoRA fine-tuning

DataStage式 → PySpark式のペアを蓄積し、LoRA SFTを行う。

### 12.3 DPO

良い変換・悪い変換のペアを作り、preference tuningを試す。

### 12.4 本物のDataStage XML対応

簡略XMLで安定してから、本物のDataStage export XMLを解析する。

### 12.5 Fabric Spark Job Definition出力

PySparkコードだけでなく、Fabric Spark Job Definition用のmetadataも生成する。

---

## 13. 最終ゴール

最終的には以下のようなCLIが動く状態を目指す。

```bash
python -m local_llm_runtime.cli.main xml-to-pyspark \
  path/to/your_job.xml \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --reasoning-effort high \
  --temperature 0.0 \
  --output output/generated_job.py
```

内部では以下が実行される。

```text
DataStage XML
  ↓
Python XML Parser
  ↓
Raw IR
  ↓
LLMによる式変換
  ↓
Pydantic validation
  ↓
Validated IR
  ↓
PySpark Generator
  ↓
Validation Report
  ↓
generated_job.py
```

---

## 14. Clineに渡す最初の依頼文

以下をClineに渡す。

```text
この設計書に従って、Pythonプロジェクトを作成してください。
まずはPhase 1からPhase 3までを実装してください。

要件:
- Python 3.11以上
- src layout
- pytestを使う
- ruffとmypyを設定する
- Hugging Face Transformersで既存モデルを読み込む
- model.generate() は使わない
- model.forward() からlogitsを取得する
- greedy decodingの自作ループを実装する
- CLIからpromptを渡して生成できるようにする

最初の対象モデルは軽量なモデルでよいです。
GPUがない環境でも動くように、小さいモデル名をREADMEに例示してください。
```

