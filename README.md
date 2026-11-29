# 冬虫夏層

全二重音声対話モデル [Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) の声と間合いはそのまま使い、何を言うかを外部モデルに委ねる層（研究用 PoC）。Haru 本体は書き換えず、外から差し込む。

## 必要なもの

- Apple Silicon の Mac（メモリ 16GB 以上）、[uv](https://docs.astral.sh/uv/)
- 有線イヤホン（Haru の声がマイクに入らないように）
- OpenAI 互換 API のキー（既定は OpenCode Go）

## 使い方

```sh
uv sync
echo 'OPENCODE_API_KEY=...' > .env
uv run --env-file .env python -m tochuka.live
```

話しかけると Haru が応じ、外部モデルが決めた言葉を Haru の声で話す。Ctrl-C で終了し、記録と録音が `runs/` に残る。初回はモデル（約 10GB）の取得に 20 分以上かかる。初回はマイクと音声認識の許可を求められる。

主なオプション：`--llm-model`、`--llm-base-url`（LM Studio などに切り替え）、`--llm-reasoning`、`--echo`（外部モデルなしの配線確認）。

## 文書

- [docs/overview.md](docs/overview.md)：ゴール・調査結果・方針・段取り
- [GLOSSARY.md](GLOSSARY.md)：用語

## クレジット

Haru-4B とそのコード（`haru-speech-mlx`）は [higurashi](https://github.com/higurashi-ai/Haru) によるもの（Apache 2.0）。
