"""Stage 1: log Haru's own text stream, frame by frame, while it talks freely.

    uv run python scripts/free_speech.py --user audio/user/me.wav --reference audio/reference/voice.wav

Offline: frames are stepped back to back, so speed does not matter. Haru itself
is untouched; ``haru_mlx.session.sample_token`` is wrapped from outside only to
record the probabilities of PAD and EOP at each frame.

Writes to ``runs/stage1-<time>/``:
- ``frames.jsonl``: per frame the token id and kind (pad / eop / text), its text,
  the loudness of Haru's and the user's audio, and P(PAD), P(EOP).
- ``chunks.jsonl``: per chunk (the text between an EOP and the next PAD) its
  text, length in tokens, the PAD run after it, and when Haru's voice starts and
  ends relative to the chunk's text.
- ``summary.json`` and ``conversation.wav`` (user left, Haru right).

Whether the text runs ahead of the voice is read from ``voice_end_lag`` (frames
from the chunk's last text token to the end of the voice) and
``voice_onset_lag`` (frames from the EOP to the start of the voice). Voice is
"on" when a frame is louder than ``--voice-db``; this is a rough cut, so the
loudness of every frame is kept for a better analysis later.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime
from importlib import resources
from pathlib import Path

import haru_mlx.session as haru_session
import mlx.core as mx
import numpy as np
import soundfile as sf
from haru_mlx import DuplexConfig, DuplexSession, HaruModel
from haru_mlx.audio import load_audio, prepare_reference
from haru_mlx.prompt import card_templates, render_card
from step_timing import SAMPLE_RATE, synthesize_user

_original_sample_token = haru_session.sample_token


class ProbabilityTap:
    """Wraps ``sample_token`` to record P(PAD) and P(EOP) of the logits it is given."""

    def __init__(self, pad_id: int, eop_id: int, temperature: float):
        self.ids = mx.array([pad_id, eop_id], dtype=mx.int32)
        self.temperature = temperature
        self.last: tuple[float, float] = (float("nan"), float("nan"))

    def __call__(self, logits, *args, **kwargs):
        probs = mx.softmax(logits / max(self.temperature, 1e-6), axis=-1)[0, self.ids]
        p_pad, p_eop = np.array(probs, dtype=np.float64)
        self.last = (float(p_pad), float(p_eop))
        return _original_sample_token(logits, *args, **kwargs)


def loudness_db(pcm: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64)))) if len(pcm) else 0.0
    return round(20 * float(np.log10(max(rms, 1e-6))), 1)


def find_chunks(frames: list[dict], voice_db: float, max_gap: int = 2) -> list[dict]:
    """Split the stream into chunks: text tokens between an EOP (or start) and the next PAD."""
    chunks, i, n = [], 0, len(frames)
    voiced = [f["model_db"] > voice_db for f in frames]
    while i < n:
        if frames[i]["kind"] != "text":
            i += 1
            continue
        start = i
        while i < n and frames[i]["kind"] == "text":
            i += 1
        end = i - 1  # last text token of the chunk
        pad_end = i
        while pad_end < n and frames[pad_end]["kind"] == "pad":
            pad_end += 1
        eop = start - 1 if start > 0 and frames[start - 1]["kind"] == "eop" else None
        # Voice of this chunk: the first voiced frame from the EOP on, then the
        # end of that stretch of voice (gaps up to `max_gap` frames bridged), so
        # a later breath or noise in the same PAD run is not counted.
        search_from = eop if eop is not None else start
        onset = next((k for k in range(search_from, pad_end) if voiced[k]), None)
        last_voiced = None
        if onset is not None:
            last_voiced, k = onset, onset + 1
            while k < pad_end and k - last_voiced <= max_gap + 1:
                if voiced[k]:
                    last_voiced = k
                k += 1
        chunks.append({
            "start_frame": start,
            "text": "".join(f["text"] for f in frames[start:end + 1]),
            "tokens": end - start + 1,
            "pad_after": pad_end - i,
            "after_eop": eop is not None,
            "voice_onset_lag": None if onset is None or eop is None else onset - eop,
            "voice_end_lag": None if last_voiced is None else last_voiced - end,
            "voiced_frames": sum(voiced[start:pad_end]),
        })
        i = pad_end
    return chunks


def stats(values: list[float]) -> dict[str, float] | None:
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(a):
        return None
    return {
        "n": len(a),
        "p10": round(float(np.percentile(a, 10)), 1),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "max": round(float(a.max()), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Log Haru's free speech frame by frame (offline).")
    parser.add_argument("--minutes", type=float, default=3.0)
    parser.add_argument("--quantize", choices=("8", "none"), default="8")
    parser.add_argument("--user", type=Path, help="user audio (default: a synthetic `say` conversation)")
    parser.add_argument("--reference", type=Path, help="voice clip of Haru (default: none)")
    parser.add_argument("--card", default="chat", help="character card in haru_mlx's ja.json")
    parser.add_argument("--voice-db", type=float, default=-40.0, help="a frame louder than this counts as voice")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="output directory (default: runs/stage1-<time>)")
    args = parser.parse_args()

    out = args.out or Path("runs") / f"stage1-{datetime.now().astimezone():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    model = HaruModel.from_pretrained("higurashi-ai/Haru-4B", quantize=None if args.quantize == "none" else 8)
    frame_samples = model.config.frame_samples
    frames_total = int(args.minutes * 60 * SAMPLE_RATE / frame_samples)
    if args.user:
        user = load_audio(args.user)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            user = synthesize_user(frames_total * frame_samples / SAMPLE_RATE + 1, Path(tmp),
                                   np.random.default_rng(args.seed))
    user = np.resize(user, frames_total * frame_samples).astype(np.float32)  # loops if short

    cards = json.loads((resources.files("haru_mlx") / "assets" / "cards" / "ja.json").read_text(encoding="utf-8"))
    card = render_card(cards[args.card], card_templates()["templates"]["ja"])
    reference = prepare_reference(load_audio(args.reference)) if args.reference else None
    config = DuplexConfig(seed=args.seed)
    session = DuplexSession(model, system_prompt=card, reference=reference, config=config)

    tap = ProbabilityTap(session.pad_id, session.eop_id, config.temperature)
    haru_session.sample_token = tap
    kinds = {session.pad_id: "pad", session.eop_id: "eop"}

    frame = session.start()
    frames, model_audio = [], []
    print(f"running {frames_total} frames offline ...")
    with (out / "frames.jsonl").open("w", encoding="utf-8") as log:
        for k in range(frames_total):
            user_frame = user[k * frame_samples:(k + 1) * frame_samples]
            record = {
                "frame": frame.index,
                "token": frame.token,
                "kind": kinds.get(frame.token, "text"),
                "text": frame.text,
                "model_db": loudness_db(frame.audio),
                "user_db": loudness_db(user_frame),  # the user frame heard while Haru plays this one
                "p_pad": round(tap.last[0], 4),
                "p_eop": round(tap.last[1], 4),
            }
            frames.append(record)
            model_audio.append(frame.audio)
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            frame = session.step(user_frame)
            if k % 450 == 0:
                print(f"  {k * frame_samples / SAMPLE_RATE / 60:4.1f} min")
    haru_session.sample_token = _original_sample_token

    chunks = find_chunks(frames, args.voice_db)
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as log:
        for c in chunks:
            log.write(json.dumps(c, ensure_ascii=False) + "\n")

    counts = {kind: sum(f["kind"] == kind for f in frames) for kind in ("pad", "eop", "text")}
    summary = {
        "settings": {
            "quantize": args.quantize, "minutes": args.minutes, "card": args.card, "seed": args.seed,
            "voice_db": args.voice_db,
            "reference": str(args.reference) if args.reference else None,
            "user": str(args.user) if args.user else "synthetic (say -v Kyoko)",
        },
        "frames": len(frames),
        "token_counts": counts,
        "chunks": len(chunks),
        "chunks_after_eop": sum(c["after_eop"] for c in chunks),
        "chunk_tokens": stats([c["tokens"] for c in chunks]),
        "chunk_chars": stats([len(c["text"].strip()) for c in chunks]),
        "pad_after_chunk": stats([c["pad_after"] for c in chunks]),
        "voice_onset_lag": stats([c["voice_onset_lag"] for c in chunks]),
        "voice_end_lag": stats([c["voice_end_lag"] for c in chunks]),
        "spoken_text": "".join(f["text"] for f in frames).strip(),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    n = len(model_audio) * frame_samples
    sf.write(out / "conversation.wav", np.stack([user[:n], np.concatenate(model_audio)], axis=1),
             SAMPLE_RATE, subtype="PCM_16")
    print(json.dumps({k: summary[k] for k in ("token_counts", "chunks", "chunk_tokens", "pad_after_chunk",
                                               "voice_onset_lag", "voice_end_lag")}, ensure_ascii=False, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
