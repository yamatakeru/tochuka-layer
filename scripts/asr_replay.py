"""Play the user side of a recorded conversation to speech recognition in real time.

    uv run --env-file .env python scripts/asr_replay.py runs/live-.../conversation.wav [--asr mac]

Feeds the left channel of ``conversation.wav`` (the user) block by block, at
the pace of the microphone, to the same recognizer as the live client, and
prints each utterance with how late it came. Writes ``runs/asr-replay-<time>/events.jsonl``
with the same ``asr_partial`` / ``asr_utterance`` / ``asr_error`` records as the live client.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tochuka import soniox
from tochuka.aio import EventLoop

SAMPLE_RATE = 24_000
BLOCK = 800  # as the live client's microphone callback


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a recorded conversation to speech recognition in real time.")
    parser.add_argument("wav", type=Path)
    parser.add_argument("--asr", choices=("soniox", "mac"), default="soniox")
    parser.add_argument("--soniox-url", default=soniox.DEFAULT_URL,
                        help="Soniox's region, matching the key's project (US: wss://stt-rt.soniox.com/transcribe-websocket)")
    parser.add_argument("--seconds", type=float, help="play at most this much")
    parser.add_argument("--tail", type=float, default=3.0, help="seconds of silence after the recording; keep it above the endpoint delay (1.5 s), or the last utterance may be lost")
    args = parser.parse_args()

    audio, rate = sf.read(args.wav, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        parser.error(f"{args.wav}: {rate} Hz; the live client records {SAMPLE_RATE} Hz")
    user = audio[: int(args.seconds * rate) if args.seconds is not None else None, 0]
    user = np.concatenate([user, np.zeros(int(args.tail * rate), dtype=np.float32)])
    key = os.environ.get(soniox.KEY_ENV, "")
    if args.asr == "soniox" and not key:
        parser.error(f"{soniox.KEY_ENV} is not set (run with --env-file .env), or use --asr mac")

    out = Path("runs") / f"asr-replay-{datetime.now().astimezone():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    log = (out / "events.jsonl").open("w", encoding="utf-8")
    lock = threading.Lock()
    started = time.monotonic()

    def write(kind: str, **fields) -> None:
        with lock:
            log.write(json.dumps({"t": round(time.monotonic() - started, 3), "kind": kind, **fields},
                                 ensure_ascii=False) + "\n")

    def on_partial(text: str) -> None:
        write("asr_partial", text=text)

    def on_utterance(text: str, **timing: int) -> None:
        write("asr_utterance", text=text, **timing)
        note = f"  ({timing['late_ms']} ms after the speech)" if "late_ms" in timing else ""
        print(f"{time.monotonic() - started:7.2f}  {text}{note}", flush=True)

    def on_error(message: str) -> None:
        write("asr_error", message=message)
        print(message, file=sys.stderr, flush=True)

    aio = EventLoop()
    if args.asr == "soniox":
        speech = soniox.SonioxSpeech(aio, on_partial, on_utterance, SAMPLE_RATE, key, url=args.soniox_url,
                                     on_error=on_error)
    else:
        from tochuka.asr import MacSpeech

        speech = MacSpeech(on_partial, on_utterance, sample_rate=SAMPLE_RATE)
    write("replay", wav=str(args.wav), asr=args.asr, seconds=round(len(user) / rate, 1))
    aio.start()
    speech.start()
    try:
        for i in range(0, len(user), BLOCK):
            speech.feed(user[i:i + BLOCK])
            time.sleep(max(0.0, started + (i + BLOCK) / rate - time.monotonic()))
    finally:
        speech.stop()  # Soniox: returns after its last callback
        if args.asr == "mac":
            time.sleep(0.5)  # let the last callbacks land
        aio.stop()
        log.close()
    print(f"-> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
