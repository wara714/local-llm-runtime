# Cline作業指示書

## 目的

このリポジトリは、既存ローカルLLMの `model.forward()` から `logits` を取り、`temperature` 以降の推論ランタイムを自作する実験プロジェクトです。

Clineには、設計変更ではなく、実行環境での動作確認・テスト修正・小さい差分実装を依頼します。

---

## 絶対に守ること

1. `model.generate()` を使わないでください。
2. 推論は `model.forward()` から `logits` を取得し、自作decoderで1 tokenずつ生成してください。
3. 大規模な設計変更をしないでください。
4. ディレクトリ構成を勝手に大きく変えないでください。
5. XML parse、IR生成、PySpark generatorをLLMに丸投げしないでください。
6. LLM出力を後続処理に直接渡さず、Pydantic validationを通してください。
7. 変更前に、短い修正方針を提示してください。
8. 全ファイルを一括で読み込まないでください。関連ファイルだけ読んでください。

---

## 最初にやること

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

PyTorchのインストールで失敗する場合は、環境に合わせてtorchを別途入れてください。

---

## 最初のClineタスク

以下をClineに投げてください。

```text
このリポジトリでpytestを実行し、失敗したテストだけを直してください。
設計変更は禁止です。
model.generate() は使わないでください。
関連する最小限のファイルだけを読んでください。
修正前に短い方針を出してください。
```

---

## 次のClineタスク候補

### Task A: ローカルモデル読み込み確認

```text
READMEの手順に従って、Qwen/Qwen2.5-0.5B-Instruct で inspect-logits コマンドが動くか確認してください。
失敗したら、環境依存のimport errorやdevice指定だけを修正してください。
設計変更は禁止です。
```

### Task B: 自作decoder動作確認

```text
generateコマンドで短いpromptから自作decoderが動くか確認してください。
model.generate() は使わないでください。
失敗したら decoder / sampler / model adapter の関連箇所だけを修正してください。
```

### Task C: XML -> PySpark確認

```text
テスト内のサンプルXMLを使って PySparkコードが生成されるか確認してください。
LLMは使わず、既存のrule-based translatorとgeneratorだけで動かしてください。
```

### Task D: KV cache対応

```text
decoder.py に past_key_values を使ったKV cache対応を追加してください。
ただし既存のテストを壊さないでください。
まずテストを追加してから実装してください。
```

### Task E: JSON constrained decoding改善

```text
constraints/json_constraint.py を改善し、少なくともJSON開始前の余計な自然文を抑制しやすくしてください。
ただし完全なJSON grammar decoderまでは不要です。
```

---

## ファイル責務

```text
model/hf_model_adapter.py
  Hugging Face modelを読み込み、forward/logits取得を担当。

inference/decoder.py
  1 tokenずつ生成する自作decode loopを担当。

inference/logits_processors.py
  temperature/top-k/top-p/repetition penaltyなどを担当。

inference/sampler.py
  logitsからnext tokenを選ぶ。

structured/pydantic_validator.py
  LLM出力をPydantic schemaで検証。

responses_mock/client.py
  Responses API風のcreate()を提供。

datastage/xml_parser.py
  DataStage風XMLをIRに変換。

pyspark_gen/generator.py
  IRからPySparkコードを決定的に生成。
```

---

## 禁止事項

- いきなりLangChainやLlamaIndexを導入しない。
- いきなりvLLMに置き換えない。
- いきなり本物のDataStage XML全仕様に対応しようとしない。
- いきなりFabric REST APIデプロイまで実装しない。
- 全体設計を「便利なチャットボット」に変えない。

---

## このプロジェクトの第一ゴール

```text
既存LLMのforwardからlogitsを取得し、
自作temperature/top-k/top-p/sampler/decoderで文章を生成できる。
さらに、簡略版DataStage XMLをIRに変換し、PySparkコードを生成できる。
```
