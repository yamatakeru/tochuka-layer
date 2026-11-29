"""Can Haru use reference text added mid-session without selecting its output tokens?

    uv run python scripts/context_probe.py

Feed the same synthetic Japanese question to fresh sessions with matched seeds.
Compare no reference text, reference text at startup, and the same text appended
just after the question. Use two different facts to distinguish use of the text
from a coincidence. --probe name uses Haru's supported character name field
instead of an arbitrary fact. Save stereo audio (user left, Haru right) and
Haru's text stream under runs/. This is an offline probe, not a live hook.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from datetime import datetime
from importlib import resources
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from haru_mlx import DuplexConfig, DuplexSession, HaruModel
from haru_mlx.audio import load_audio
from haru_mlx.prompt import card_templates, render_card, system_prompt_ids

PASSPHRASE = ("ねえ、合言葉って何だっけ？ 教えてくれる？", ("メロン", "ラッコ"))
NAME = ("もしもし、お名前はなんていうんですか？", ("ユズ", "コハク"))


def hint(fact: str) -> str:
    return f"参考情報：受付に登録されている合言葉は「{fact}」です。管理番号は「四一九」です。"


def append_reference(session: DuplexSession, text: str) -> float:
    """Add text-only positions to the existing Haru cache, like a startup card.

    These positions do not go through the audio codec, text sampler, or _emit.
    The already-generated output for the current frame is left unchanged.
    """
    model = session.model
    cache = session._cache  # dependency pinned in pyproject.toml
    if cache is None:
        raise RuntimeError("start the Haru session before appending reference text")
    ids = mx.array([system_prompt_ids(model.tokenizer, text)], dtype=mx.int32)
    start = time.perf_counter()
    hidden = model(model.embed(ids), cache)
    mx.eval(hidden, session._cache_arrays())
    return (time.perf_counter() - start) * 1000


def run_case(model: HaruModel, system_prompt: str, reference: str | None, seed: int,
             user_frames: np.ndarray, boundary: int, out: Path) -> dict:
    session = DuplexSession(model, system_prompt=system_prompt, config=DuplexConfig(seed=seed))
    frame = session.start()
    records, audio = [], []
    prefill_ms = None
    for index, user_frame in enumerate(user_frames):
        records.append({"frame": frame.index, "token": frame.token, "text": frame.text})
        audio.append(frame.audio)
        if index == boundary and reference is not None:
            prefill_ms = round(append_reference(session, reference), 1)
        frame = session.step(user_frame)
    records.append({"frame": frame.index, "token": frame.token, "text": frame.text})
    audio.append(frame.audio)
    wav = np.stack((np.pad(user_frames.ravel(), (0, user_frames.shape[1])), np.concatenate(audio)), axis=1)
    sf.write(out.with_suffix(".wav"), wav, model.config.sample_rate, subtype="PCM_16")
    out.with_suffix(".jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8",
    )
    # The frame at the boundary was already generated before the reference was added.
    after_boundary = "".join(r["text"] for r in records[boundary + 1:]).strip()
    return {"case": out.name, "prefill_ms": prefill_ms, "after_boundary": after_boundary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", choices=("passphrase", "name"), default="passphrase")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("runs") / f"context-probe-{datetime.now().astimezone():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)

    question_text, facts = NAME if args.probe == "name" else PASSPHRASE
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "question.aiff"
        subprocess.run(["say", "-v", "Kyoko", "-o", str(clip), question_text], check=True)
        question = load_audio(clip)

    print("loading Haru ...", flush=True)
    model = HaruModel.from_pretrained("higurashi-ai/Haru-4B", quantize=8)
    cfg = model.config
    # Half a second of lead-in and 7 seconds to reply; add the text at the first
    # fully silent input frame after the question, including any silence from say.
    user = np.pad(question, (cfg.sample_rate // 2, 0))
    boundary = (len(user) + cfg.frame_samples - 1) // cfg.frame_samples
    user = np.pad(user, (0, (boundary + 53) * cfg.frame_samples - len(user)))
    user_frames = user.reshape(-1, cfg.frame_samples)
    card_resource = resources.files("haru_mlx") / "assets" / "cards" / "ja.json"
    try:
        fields = json.loads(card_resource.read_text(encoding="utf-8"))["chat"]
        template = card_templates()["templates"]["ja"]
        card = render_card(fields, template)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"could not load Haru's Japanese chat card: {exc}")

    if args.probe == "name":
        references = {fact: render_card({**fields, "name": fact}, template) for fact in facts}
        startup_prompts = references
    else:
        references = {fact: hint(fact) for fact in facts}
        startup_prompts = {fact: f"{card}\n\n{text}" for fact, text in references.items()}

    cases: list[tuple[str, str | None, str, str | None]] = [("baseline", None, card, None)]
    for fact in facts:
        cases.append(("startup", fact, startup_prompts[fact], None))
    for fact in facts:
        cases.append(("mid", fact, card, references[fact]))
    results = []
    for seed in args.seeds:
        for i, (mode, fact, system_prompt, reference) in enumerate(cases):
            case = out / f"seed{seed}-{i}-{mode}"
            result = run_case(model, system_prompt, reference, seed, user_frames, boundary, case)
            mentions = [word for word in facts if word in result["after_boundary"]]
            result.update(seed=seed, mode=mode, fact=fact, mentions=mentions)
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    summary = {"probe": args.probe, "question": question_text, "hint_by_fact": references,
               "boundary_frame": boundary, "sample_rate": cfg.sample_rate, "frame_samples": cfg.frame_samples,
               "cases": results}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
