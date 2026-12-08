"""Play Haru's voice from the speakers and record the microphone, aligned with what was played (#17).

    uv run python scripts/echo_probe.py runs/live-.../conversation.wav [--talk-after 20]

Plays the right channel of ``conversation.wav`` (Haru) through the same kind of
``sd.Stream`` as the live client (24 kHz, mono, 800-sample blocks), and keeps,
for every callback, the microphone block (``indata``) and the block written to
the speakers (``outdata``). Unlike the live client's ``conversation.wav``,
whose Haru side is the audio as generated, the two channels here are what the
callback saw, so they line up with each other the way an echo canceller sees them.

From ``--talk-after`` seconds on, talk over Haru: the first part is Haru's echo
alone, the second part is Haru and you. No model is loaded.

Writes ``runs/echo-probe-<time>/probe.wav`` (left: microphone, right: played,
the layout of ``conversation.wav``, so ``scripts/asr_replay.py`` can play it) and
``meta.json`` (devices, where the talking starts, the delay PortAudio reports
between writing a block and capturing one).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 24_000
BLOCK = 800  # as the live client's callback


def device_arg(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Record Haru's echo, aligned with what was played.")
    parser.add_argument("source", type=Path, help="a conversation.wav (Haru is the right channel) or a mono wav")
    parser.add_argument("--talk-after", type=float, help="seconds of Haru alone before you talk over it (default: half)")
    parser.add_argument("--seconds", type=float, help="play at most this much of the source")
    parser.add_argument("--gain", type=float, default=1.0, help="scale the played audio")
    parser.add_argument("--input-device", type=device_arg, help="number or part of the name (default: the system's)")
    parser.add_argument("--output-device", type=device_arg, help="number or part of the name (default: the system's)")
    args = parser.parse_args()

    audio, rate = sf.read(args.source, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        parser.error(f"{args.source}: {rate} Hz; expected {SAMPLE_RATE} Hz")
    played_source = audio[:, -1] * args.gain  # Haru's side of conversation.wav, or the only channel
    if args.seconds is not None:
        played_source = played_source[: int(args.seconds * rate)]
    talk_after = args.talk_after if args.talk_after is not None else len(played_source) / rate / 2
    total_blocks = -(-len(played_source) // BLOCK)
    played_source = np.pad(played_source, (0, total_blocks * BLOCK - len(played_source)))

    mic_info = sd.query_devices(args.input_device, "input")
    speaker_info = sd.query_devices(args.output_device, "output")
    mic_blocks: list[np.ndarray] = []
    out_blocks: list[np.ndarray] = []
    delays: list[float] = []  # outputBufferDacTime - inputBufferAdcTime, per callback
    statuses: list[str] = []
    position = 0
    done = threading.Event()

    def callback(indata, outdata, frames, when, status) -> None:
        nonlocal position
        if status:
            statuses.append(str(status))
        block = played_source[position:position + frames]
        block = np.pad(block, (0, frames - len(block)))
        outdata[:, 0] = block
        mic_blocks.append(indata[:, 0].copy())
        out_blocks.append(block.copy())
        if when.outputBufferDacTime and when.inputBufferAdcTime:
            delays.append(when.outputBufferDacTime - when.inputBufferAdcTime)
        position += frames
        if position >= len(played_source):
            done.set()

    stream = sd.Stream(samplerate=SAMPLE_RATE, blocksize=BLOCK, channels=1, dtype="float32", callback=callback,
                       device=(mic_info["index"], speaker_info["index"]))
    print(f"入力：{mic_info['name']}　出力：{speaker_info['name']}　{len(played_source) / rate:.0f} 秒", flush=True)
    print(f"最初の {talk_after:.0f} 秒は黙っていてください（Haru の声だけを録ります）。", flush=True)
    with stream:
        started = time.monotonic()
        announced = False
        while not done.wait(0.1):
            if not announced and time.monotonic() - started >= talk_after:
                print("ここから Haru に重ねて話してください。", flush=True)
                announced = True
        latency = stream.latency

    mic = np.concatenate(mic_blocks)
    out = np.concatenate(out_blocks)
    run = Path("runs") / f"echo-probe-{datetime.now().astimezone():%Y%m%d-%H%M%S}"
    run.mkdir(parents=True)
    sf.write(run / "probe.wav", np.stack([mic, out], axis=1), SAMPLE_RATE, subtype="PCM_16")
    meta = {
        "source": str(args.source),
        "gain": args.gain,
        "input": mic_info["name"],
        "output": speaker_info["name"],
        "talk_after": talk_after,
        "stream_latency_s": list(latency),
        "dac_minus_adc_ms": round(float(np.median(delays)) * 1000, 1) if delays else None,
        "statuses": statuses,
    }
    (run / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"保存しました：{run}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
