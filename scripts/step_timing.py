"""Stage 0: time Haru-4B's frame step on this Mac at the live cadence.

    uv run python scripts/step_timing.py --minutes 10 --quantize 8

Each 133 ms frame is driven after ``haru_mlx.native.NativeServer.measure_step``
(the server's start-up probe, not its live audio path), with one difference:
the user's audio is fed in ``--blocks`` blocks on an absolute real-time
schedule, and the CPU is kept awake for the last ``--warm-ms`` before *each
block* is due (upstream only before the frame's end). The step runs as soon as
the frame's last block has arrived. If a step overruns, the next blocks are fed at
once to catch up, so the GPU's duty cycle (and so its heat) matches a live
conversation.

Writes to ``runs/stage0-<time>/``: ``frames.jsonl`` (one line per frame),
``summary.json``, ``thermal.log`` (``pmset -g therm`` every 30 s) and
``conversation.wav`` (user left, model right).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from importlib import resources
from pathlib import Path

import numpy as np
import soundfile as sf
from haru_mlx import DuplexConfig, DuplexSession, HaruModel
from haru_mlx.audio import load_audio, prepare_reference
from haru_mlx.prompt import card_templates, render_card

SAMPLE_RATE = 24_000
WARMUP_FRAMES = 16  # silent frames stepped back to back before the clock starts, as LocalBackend warms up

# Lines for the synthetic user (macOS `say`); only used without --user.
USER_LINES = [
    "こんにちは。今日はちょっと聞いてほしい話があるんだけど、いいかな。",
    "最近、朝に走るのを始めたんだよね。まだ三日しか続いてないんだけど。",
    "え、本当に？それってどのくらいの距離を走ってるの。",
    "なるほどね。でも、続けるコツって何かあるのかな。",
    "そうそう、それでさ、昨日駅前に新しいラーメン屋ができてたんだよ。",
    "うん、うん。",
    "経済の話で言うと、最近の物価ってやっぱり上がってると思う？",
    "へえ、そういう見方もあるんだ。ちょっと意外だったな。",
    "ところで、週末は何をして過ごすことが多いの。",
    "あはは、それはいいね。私も今度やってみようかな。",
]


def synthesize_user(seconds: float, workdir: Path, rng: np.random.Generator) -> np.ndarray:
    """A conversation-like user track: `say` utterances with 1-4 s of silence between."""
    clips = []
    for i, line in enumerate(USER_LINES):
        path = workdir / f"line{i}.aiff"
        subprocess.run(["say", "-v", "Kyoko", "-o", str(path), line], check=True)
        clips.append(load_audio(path))
    parts, total, need = [], 0, int(seconds * SAMPLE_RATE)
    while total < need:
        clip = clips[int(rng.integers(len(clips)))]
        gap = np.zeros(int(rng.uniform(1.0, 4.0) * SAMPLE_RATE), dtype=np.float32)
        parts += [clip, gap]
        total += len(clip) + len(gap)
    return np.concatenate(parts)[:need]


def watch_thermal(path: Path, stop: threading.Event, period: float = 30.0) -> None:
    with path.open("w", encoding="utf-8") as log:
        while not stop.is_set():
            out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, check=False).stdout
            log.write(f"--- {datetime.now().astimezone().isoformat(timespec='seconds')}\n{out}\n")
            log.flush()
            stop.wait(period)


def percentiles(values: list[float]) -> dict[str, float]:
    a = np.asarray(values)
    return {
        "p50": round(float(np.percentile(a, 50)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "p99": round(float(np.percentile(a, 99)), 2),
        "max": round(float(a.max()), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Time Haru-4B's frame step at the live cadence.")
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--quantize", choices=("8", "none"), default="8")
    parser.add_argument("--user", type=Path, help="user audio (default: a synthetic `say` conversation)")
    parser.add_argument("--reference", type=Path, help="voice clip of the model (default: none)")
    parser.add_argument("--warm-ms", type=float, default=30.0, help="busy-wait this long before a frame is due")
    parser.add_argument("--blocks", type=int, default=20, help="feed() calls per frame (measure_step uses 20)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="output directory (default: runs/stage0-<time>)")
    args = parser.parse_args()

    out = args.out or Path("runs") / f"stage0-{datetime.now().astimezone():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    started = time.perf_counter()
    model = HaruModel.from_pretrained("higurashi-ai/Haru-4B", quantize=None if args.quantize == "none" else 8)
    load_seconds = time.perf_counter() - started
    frame_samples = model.config.frame_samples
    period = frame_samples / SAMPLE_RATE

    frames_total = int(args.minutes * 60 / period)
    if args.user:
        user = load_audio(args.user)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            user = synthesize_user(frames_total * period + 1, Path(tmp), rng)
    user = np.resize(user, frames_total * frame_samples).astype(np.float32)  # loops if short

    cards = json.loads((resources.files("haru_mlx") / "assets" / "cards" / "ja.json").read_text(encoding="utf-8"))
    card = render_card(cards["chat"], card_templates()["templates"]["ja"])
    reference = prepare_reference(load_audio(args.reference)) if args.reference else None
    session = DuplexSession(model, system_prompt=card, reference=reference, config=DuplexConfig(seed=args.seed))

    started = time.perf_counter()
    first = session.start()
    prompt_seconds = time.perf_counter() - started

    stop = threading.Event()
    watcher = threading.Thread(target=watch_thermal, args=(out / "thermal.log", stop), daemon=True)
    watcher.start()

    # The first steps compile kernels and are far slower; get them out of the way
    # so they do not leave a backlog on the real-time schedule.
    silence = np.zeros(frame_samples, dtype=np.float32)
    model_audio = [first.audio]
    for _ in range(WARMUP_FRAMES):
        model_audio.append(session.step(silence).audio)

    block_samples = frame_samples // args.blocks
    warm = args.warm_ms / 1000
    records = []
    t0 = time.perf_counter()
    print(f"loaded in {load_seconds:.1f} s, prompt in {prompt_seconds:.1f} s; running {frames_total} frames ...")
    try:
        with (out / "frames.jsonl").open("w", encoding="utf-8") as log:
            for k in range(frames_total):
                frame_start = t0 + k * period
                feed_seconds = 0.0
                for i in range(args.blocks):
                    due = frame_start + (i + 1) * period / args.blocks
                    if due - time.perf_counter() > warm:
                        time.sleep(max(0.0, due - warm - time.perf_counter()))
                    while time.perf_counter() < due:  # keep the CPU awake
                        time.sleep(0)
                    s = k * frame_samples + i * block_samples
                    fed = time.perf_counter()
                    session.feed(user[s : s + block_samples])
                    feed_seconds += time.perf_counter() - fed
                arrived = frame_start + period  # the frame's last sample is in
                frame = session.step()
                done = time.perf_counter()
                model_audio.append(frame.audio)
                record = {
                    "frame": k,
                    "t": round(done - t0, 3),
                    "step_ms": round(frame.seconds * 1000, 2),
                    "feed_ms": round(feed_seconds * 1000, 2),
                    # When the reply frame is ready, counted from the moment its
                    # input was complete; above `period` the model falls behind.
                    "ready_ms": round((done - arrived) * 1000, 2),
                    "token": frame.token,
                    "text": frame.text,
                }
                records.append(record)
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                if k % 450 == 0:
                    print(f"  {k * period / 60:5.1f} min  step {record['step_ms']:6.1f} ms  ready {record['ready_ms']:6.1f} ms")
    finally:
        stop.set()
        watcher.join()

    timed = records
    budget = period * 1000
    per_minute = {}
    for r in timed:
        per_minute.setdefault(int(r["t"] // 60), []).append(r["step_ms"])
    summary = {
        "machine": {"platform": platform.platform(), "processor": platform.processor()},
        "settings": {
            "quantize": args.quantize,
            "minutes": args.minutes,
            "reference": str(args.reference) if args.reference else None,
            "user": str(args.user) if args.user else "synthetic (say -v Kyoko)",
            "warm_ms": args.warm_ms,
            "blocks": args.blocks,
            "seed": args.seed,
        },
        "load_seconds": round(load_seconds, 1),
        "prompt_seconds": round(prompt_seconds, 2),
        "frames": len(timed),
        "budget_ms": round(budget, 2),
        "step_ms": percentiles([r["step_ms"] for r in timed]),
        "feed_ms": percentiles([r["feed_ms"] for r in timed]),
        "ready_ms": percentiles([r["ready_ms"] for r in timed]),
        "over_budget": sum(r["ready_ms"] > budget for r in timed),
        "step_ms_per_minute": {m: percentiles(v) for m, v in sorted(per_minute.items())},
        "spoken_text": "".join(r["text"] for r in records).strip(),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    model_track = np.concatenate(model_audio)
    # Model frame t is heard while the user speaks frame t (as in haru_mlx.run_inference).
    user_track = np.concatenate([np.zeros(WARMUP_FRAMES * frame_samples, dtype=np.float32), user])
    n = min(len(model_track), len(user_track))
    sf.write(out / "conversation.wav", np.stack([user_track[:n], model_track[:n]], axis=1), SAMPLE_RATE, subtype="PCM_16")

    print(json.dumps({k: summary[k] for k in ("step_ms", "feed_ms", "ready_ms", "over_budget", "budget_ms")}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
