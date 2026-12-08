# 冬虫夏層

[Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) に層として寄生し、外部の言語モデルの思考を差し込む macOS 向けの音声対話クライアント。相づちや話し始めの反射は Haru に任せつつ、外部モデルが生成した返答を句ごとに Haru の発話ストリームへ流し込む。Haru 本体の変更や追加学習は不要。

## 起動

Apple Silicon Mac、[uv](https://docs.astral.sh/uv/)、マイクとスピーカーを使用する。スピーカーから出た Haru の声はマイクの音声から取り除く（エコーキャンセル。`--no-echo-cancel` で切れる）。遅れが一番小さいのは有線イヤホン。初回起動時に宿主となる Haru-4B のモデルをダウンロードする（約 10 GB）。マイクへのアクセス許可が必要（`--asr mac` では音声認識も）。

リポジトリ直下の `.env` に OpenCode Go と Soniox の API キーを設定する。

```dotenv
OPENCODE_API_KEY=...
SONIOX_API_KEY=...
```

```sh
uv run --env-file .env python -m tochuka.live
```

音声認識は [Soniox](https://soniox.com/) のリアルタイム API で行い、マイクの音声を Soniox に送る（キーはプロジェクトの API キー）。接続先の既定は日本リージョンなので、キーは日本リージョンのプロジェクトのものを使う。US のプロジェクトのキーでは `--soniox-url wss://stt-rt.soniox.com/transcribe-websocket` を付ける（`scripts/asr_replay.py` も同じ）。キーと接続先のリージョンが合わないと、`401 unauthenticated: Incorrect API key provided` と出て、音声認識が止まる（接続を張り直さない）。`--asr mac` にすると macOS の音声認識を Mac の中だけで使い、Soniox のキーは要らない。OpenCode Go に送るのは音声ではなく、文字起こしを含む会話履歴。既定のモデルは `deepseek-v4.1-flash`（`reasoning_effort=none`）。モデルは `--llm-model` で変えられ、OpenCode Go で使えるモデルなら何でも指定できる（例：`--llm-model glm-5.3-flash`）。外部 API を使わずに入出力を確認するには `uv run python -m tochuka.live --echo --asr mac` を使う。推論の強さは `--llm-reasoning`（`none`・`low` など）で変えられる。層を使わない Haru 単体の会話（比較用のベースライン）は `uv run --env-file .env python -m tochuka.live --haru-only`。マイクとスピーカーは `--input-device`・`--output-device`（番号か名前の一部）で指定でき、一覧は `uv run python -m tochuka.live --list-devices` で出る。省略すると macOS の既定を使う。Haru のキャラクターカードと外部モデルのプロンプトは `config/default.toml` に書いてあり、別のファイルは `--config` で渡せる。

端末には会話のログが流れ、その下に直近 10 秒のあなたと Haru の声の大きさ、重なり、Haru の文字ストリーム、外部モデルの返答とその差し込みの進み具合、音声認識の途中結果、層と外部モデルの状態を表示する。記号と色の凡例は起動時に表示する。

Haru の声は参照音声で変えられる（`--reference audio/reference/voice.wav`）。一人の話者で、合計 3 秒〜3 分。複数のファイルを渡すと、それぞれ前後の無音を削ってつなぐ。3 分を超えた分は前から削られる。使う権利のある音声だけを使う。

Ctrl-C で終了すると、録音（`conversation.wav`・エコーキャンセル前のマイクの `microphone.wav`）とイベントログを `runs/live-<時刻>/` に保存する。

[設計と検証結果](docs/overview.md) · [用語集](GLOSSARY.md)  
Haru-4B と MLX 実装の開発元：[higurashi](https://github.com/higurashi-ai/Haru)（Apache License 2.0）

## ライセンス

[Apache License 2.0](LICENSE)。Haru-4B の重みとコードは含まず、実行時に上流から取得する。
