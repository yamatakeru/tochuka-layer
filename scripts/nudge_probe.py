"""寄せ (nudge, #29): can a vector added to Haru's hidden states move how an injected line is said?

    uv run python scripts/nudge_probe.py --reference audio/reference/<voice> \
        --contrast-reference audio/reference/<same voice, another mood>

Offline. The same synthetic question is played to fresh sessions with matched
seeds; when it ends, a fixed line is injected through the live ``Injector``.

``--stage pair`` runs the contrast pairs and derives the nudge directions:
- card: the bundled ``chat`` card with only its mood sentence changed (bright vs gloomy);
- reference: the base voice reference vs ``--contrast-reference`` (optional).
A direction is the mean hidden state over Haru's voiced frames of the line in A
minus that in B, at the final hidden state (fed to the audio head) and after a
few backbone layers. Listen to the pair itself first: a pair that does not
change Haru's voice gives a direction without the mood in it.

``--stage nudge`` adds ``scale x direction`` from the frame the line is queued on:
- ``head``: only to the hidden state given to the audio head (S1; text, PAD and EOP untouched);
- ``layer<i>``: to the residual stream after backbone layer i (S2; moves the text logits too).
Controls: a random direction of the same norm, and the largest scale switched
back off mid-line (``off``). Existing knobs (``guidance_scale``, ``eop_bias``)
are run once for comparison. ``--stage all`` (default) does both.

Nothing is added during the prompt (prefill); only single-frame steps.
Haru itself is untouched: ``Qwen3_5TextModel.__call__``, ``model.head.sample``
and ``haru_mlx.session.sample_token`` are replaced from outside (pinned in
pyproject.toml). Writes ``runs/nudge-probe-<time>/``: per case a stereo wav
(user left, Haru right) and a frames jsonl; ``vectors.npz``; ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from importlib import resources
from pathlib import Path

import haru_mlx.session as haru_session
import mlx.core as mx
import numpy as np
import soundfile as sf
from haru_mlx import DuplexConfig, DuplexSession, HaruModel
from haru_mlx.audio import load_audio, prepare_reference
from haru_mlx.models.qwen3_5 import Qwen3_5TextModel
from haru_mlx.prompt import card_templates, render_card

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tochuka.injector import Injector, split_phrases

QUESTION = "ねえ、最近どう？何か面白いことあった？"
LINE = "そうだね、昨日は一日中家にいて、ずっと本を読んでたよ。それで夜になってから、少しだけ外を走ってきた。"
CALM = "落ち着いた話し方をする。"  # the mood sentence of the bundled chat card's persona
MOODS = {
    "bright": "今日はとても機嫌が良く、明るく弾んだ声で、楽しそうに話す。",
    "gloomy": "今日はひどく落ち込んでいて、沈んだ暗い声で、元気なく話す。",
}
VOICE_DB = -40.0  # a frame of Haru's audio louder than this counts as voiced
TAIL_FRAMES = 6  # voice outlasts the line's last token by 0-5 frames (stage 1)


@dataclass
class Taps:
    """What the patched forward pass adds and records, on single-frame steps only."""

    add: dict[str, mx.array] = field(default_factory=dict)  # location -> vector
    keys: tuple[str, ...] = ()  # locations to record
    recording: bool = False
    step: dict[str, mx.array] = field(default_factory=dict)  # this step's recorded states

    def take(self) -> dict[str, np.ndarray]:
        taken = {key: np.array(value.astype(mx.float32)) for key, value in self.step.items()}
        self.step = {}
        return taken


TAPS = Taps()
_haru_sample_token = haru_session.sample_token  # restored after each case


def _lm_call(self: Qwen3_5TextModel, embeddings: mx.array, cache: list) -> mx.array:
    """``Qwen3_5TextModel.__call__`` with taps after each layer (same loop as haru_mlx at the pinned commit)."""
    single = TAPS.recording and embeddings.shape[1] == 1
    h = embeddings
    for i, (layer, layer_cache) in enumerate(zip(self.layers, cache, strict=True)):
        h = layer(h, layer_cache)
        if single:
            key = f"layer{i}"
            if key in TAPS.add:
                h = h + TAPS.add[key].astype(h.dtype)
            if key in TAPS.keys:
                TAPS.step[key] = h[0, -1]
    out = self.norm(h)
    if single and "head" in TAPS.keys:
        TAPS.step["head"] = out[0, -1]
    return out


def install(model: HaruModel) -> None:
    Qwen3_5TextModel.__call__ = _lm_call
    original = model.head.sample

    def sample(hidden, noise, guidance=None, steps=None):
        if TAPS.recording and "head" in TAPS.add:
            hidden = hidden + TAPS.add["head"].astype(hidden.dtype)
        return original(hidden, noise, guidance, steps)

    model.head.sample = sample


@dataclass
class Case:
    name: str
    card: str
    reference: np.ndarray | None
    seed: int
    nudge: dict[str, mx.array] = field(default_factory=dict)
    off_at: int | None = None  # frame (loop index) from which the nudge is switched back off
    overrides: dict = field(default_factory=dict)  # DuplexConfig fields
    meta: dict = field(default_factory=dict)


def loudness_db(pcm: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64)))) if len(pcm) else 0.0
    return 20 * float(np.log10(max(rms, 1e-6)))


def pitch_hz(pcm: np.ndarray, rate: int) -> float | None:
    """A rough F0 of one frame by autocorrelation (70-400 Hz); None if not periodic."""
    x = pcm.astype(np.float64) - pcm.mean()
    spectrum = np.fft.rfft(x, 2 * len(x))
    ac = np.fft.irfft(spectrum * np.conj(spectrum))[: len(x)]
    if ac[0] <= 0:
        return None
    lo, hi = rate // 400, rate // 70
    lag = lo + int(np.argmax(ac[lo:hi]))
    return rate / lag if ac[lag] / ac[0] > 0.3 else None


def run_case(model: HaruModel, case: Case, user_frames: np.ndarray, boundary: int, keys: tuple[str, ...],
             out: Path) -> tuple[list[dict], list[dict[str, np.ndarray]]]:
    session = DuplexSession(model, system_prompt=case.card, reference=case.reference,
                            config=DuplexConfig(seed=case.seed, **case.overrides))
    injector = Injector(model.tokenizer, session.pad_id, session.eop_id)
    kinds = {session.pad_id: "pad", session.eop_id: "eop"}
    haru_session.sample_token = injector.sample_token
    TAPS.add, TAPS.keys, TAPS.step = {}, keys, {}
    TAPS.recording = False  # the prompt's last prefill chunk can be a single position
    try:
        frame = session.start()
        TAPS.recording = True
        records, states, audio = [], [], []
        for i, user_frame in enumerate(user_frames):
            if i == boundary:
                phrases, rest = split_phrases(LINE)
                for phrase in [*phrases, rest.strip()]:
                    if phrase:
                        injector.push_text(phrase)
            on = i >= boundary and (case.off_at is None or i < case.off_at)
            TAPS.add = case.nudge if on else {}
            frame = session.step(user_frame)
            states.append(TAPS.take())
            audio.append(frame.audio)
            records.append({
                "i": i, "token": frame.token, "kind": kinds.get(frame.token, "text"), "text": frame.text,
                "choice": injector.last_choice, "nudged": bool(TAPS.add),
                "db": round(loudness_db(frame.audio), 1),
            })
    finally:
        haru_session.sample_token = _haru_sample_token
        TAPS.recording, TAPS.add = False, {}
    rate = model.config.sample_rate
    haru = np.concatenate(audio)
    wav = np.stack((user_frames.ravel(), haru), axis=1)
    sf.write(out.with_suffix(".wav"), wav, rate, subtype="PCM_16")
    out.with_suffix(".jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return records, states


def line_window(records: list[dict]) -> range:
    """Frames of the injected line: from the EOP before its first token to the voice's tail after its last."""
    inserted = [r["i"] for r in records if r["choice"] == "inserted"]
    if not inserted:
        return range(0)
    return range(inserted[0] - 1, min(len(records), inserted[-1] + TAIL_FRAMES))


def measure(records: list[dict], user_frames: np.ndarray, wav_path: Path, rate: int,
            baseline: list[dict] | None, off_at: int | None) -> dict:
    haru = sf.read(wav_path.with_suffix(".wav"), dtype="float32")[0][:, 1]
    frames = haru.reshape(len(records), -1)
    window = line_window(records)
    voiced = [i for i in window if records[i]["db"] > VOICE_DB]

    def voice_stats(indices: list[int]) -> dict:
        pitches = [p for i in indices if (p := pitch_hz(frames[i], rate)) is not None]
        return {
            "voiced_frames": len(indices),
            "db_mean": round(float(np.mean([records[i]["db"] for i in indices])), 1) if indices else None,
            "f0_median": round(float(np.median(pitches)), 1) if pitches else None,
        }

    choices = [r["choice"] for r in records]
    result = {
        "text": "".join(r["text"] for r in records).strip(),
        "inserted": "".join(r["text"] for r in records if r["choice"] == "inserted"),
        "after_line": "".join(r["text"] for r in records[window.stop:] if r["choice"] != "inserted").strip()
        if window else None,
        "choices": {c: choices.count(c) for c in ("free", "gated", "layer_eop", "inserted")},
        "haru_eop": sum(1 for r in records if r["choice"] == "gated" and r["kind"] == "eop"),
        "line_frames": [window.start, window.stop] if window else None,
        **voice_stats(voiced),
    }
    if off_at is not None:
        result["before_off"] = voice_stats([i for i in voiced if i < off_at])
        result["after_off"] = voice_stats([i for i in voiced if i >= off_at])
    if baseline is not None:
        result["diverges_at"] = next((r["i"] for r, b in zip(records, baseline, strict=True)
                                      if r["token"] != b["token"]), None)
    return result


def mean_states(states: list[dict[str, np.ndarray]], records: list[dict]) -> dict[str, np.ndarray]:
    voiced = [i for i in line_window(records) if records[i]["db"] > VOICE_DB]
    if not voiced:
        raise RuntimeError("Haru did not voice the injected line; no direction can be taken")
    return {key: np.mean([states[i][key] for i in voiced], axis=0) for key in states[voiced[0]]}


def load_card(mood: str | None) -> str:
    cards = json.loads((resources.files("haru_mlx") / "assets" / "cards" / "ja.json").read_text(encoding="utf-8"))
    fields = dict(cards["chat"])
    if mood is not None:
        if CALM not in fields["persona"]:
            raise ValueError(f"the bundled chat card no longer says {CALM!r}; update CALM")
        fields["persona"] = fields["persona"].replace(CALM, MOODS[mood])
    return render_card(fields, card_templates()["templates"]["ja"])


def user_track(rate: int, frame_samples: int, reply_frames: int) -> tuple[np.ndarray, int]:
    """Half a second of lead-in, the question, then silence; returns (frames, first silent frame)."""
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "question.aiff"
        subprocess.run(["say", "-v", "Kyoko", "-o", str(clip), QUESTION], check=True)
        question = load_audio(clip)
    user = np.pad(question, (rate // 2, 0))
    boundary = (len(user) + frame_samples - 1) // frame_samples
    user = np.pad(user, (0, (boundary + reply_frames) * frame_samples - len(user)))
    return user.reshape(-1, frame_samples).astype(np.float32), boundary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("pair", "nudge", "all"), default="all")
    parser.add_argument("--reference", type=Path, help="Haru's base voice reference (default: none)")
    parser.add_argument("--contrast-reference", type=Path, help="the same voice in another mood (reference pair)")
    parser.add_argument("--vectors", type=Path, help="vectors.npz of an earlier pair stage (for --stage nudge)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--layers", type=int, nargs="+", default=[7, 15, 23], help="backbone layers (0-31) for S2")
    parser.add_argument("--scales", type=float, nargs="+", default=[-2.0, 2.0, 4.0],
                        help="multiples of the direction (the mean difference of the pair)")
    parser.add_argument("--locations", nargs="+", help="subset of head, layer<i> to nudge (default: all)")
    parser.add_argument("--directions", nargs="+", help="subset of card, reference to nudge with (default: all)")
    parser.add_argument("--reply-frames", type=int, default=105, help="frames after the question (7.5 per second)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.stage == "nudge" and args.vectors is None:
        parser.error("--stage nudge needs --vectors from a pair stage")
    if args.contrast_reference and not args.reference:
        parser.error("--contrast-reference needs --reference (the base voice)")
    keys = ("head", *(f"layer{i}" for i in args.layers))
    if bad := set[str](args.locations or ()) - set(keys):
        parser.error(f"unknown --locations {sorted(bad)}; choose from {', '.join(keys)} (or change --layers)")
    if bad := set[str](args.directions or ()) - {"card", "reference"}:
        parser.error(f"unknown --directions {sorted(bad)}; choose from card, reference")
    if args.stage == "nudge":
        saved = set(np.load(args.vectors).files)
        wanted = {f"{d}__{k}" for d in args.directions or ("card",) for k in args.locations or keys}
        if missing := wanted - saved:
            parser.error(f"{args.vectors} lacks {sorted(missing)}; run the pair stage with the same --layers")
    try:
        base_card = load_card(None)
        mood_cards = {mood: load_card(mood) for mood in MOODS}
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"could not build the cards from haru_mlx's chat card: {exc}")

    out = args.out or Path("runs") / f"nudge-probe-{datetime.now().astimezone():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    reference = prepare_reference(load_audio(args.reference)) if args.reference else None
    contrast = prepare_reference(load_audio(args.contrast_reference)) if args.contrast_reference else None

    print("loading Haru ...", flush=True)
    model = HaruModel.from_pretrained("higurashi-ai/Haru-4B", quantize=8)
    install(model)
    rate, frame_samples = model.config.sample_rate, model.config.frame_samples
    user_frames, boundary = user_track(rate, frame_samples, args.reply_frames)
    results: list[dict] = []
    baselines: dict[int, list[dict]] = {}

    def run(case: Case) -> tuple[list[dict], list[dict[str, np.ndarray]]]:
        path = out / case.name
        records, states = run_case(model, case, user_frames, boundary, keys, path)
        result = {"case": case.name, "seed": case.seed, **case.meta,
                  **measure(records, user_frames, path, rate, baselines.get(case.seed), case.off_at)}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return records, states

    # ---- pair stage: baselines and contrast pairs; directions = mean(A) - mean(B) over voiced frames
    directions: dict[str, dict[str, np.ndarray]] = {}
    stats: dict = {}
    if args.stage in ("pair", "all"):
        means: dict[str, list[dict[str, np.ndarray]]] = {
            "base": [], "bright": [], "gloomy": [], "contrast": []}
        for seed in args.seeds:
            records, states = run(Case(f"seed{seed}-pair-base", base_card, reference, seed, meta={"group": "pair"}))
            baselines[seed] = records
            means["base"].append(mean_states(states, records))
            for mood in MOODS:
                records, states = run(Case(f"seed{seed}-pair-card-{mood}", mood_cards[mood], reference, seed,
                                           meta={"group": "pair"}))
                means[mood].append(mean_states(states, records))
            if contrast is not None:
                records, states = run(Case(f"seed{seed}-pair-reference-contrast", base_card, contrast, seed,
                                           meta={"group": "pair"}))
                means["contrast"].append(mean_states(states, records))

        def pooled(name: str) -> dict[str, np.ndarray]:
            return {key: np.mean([m[key] for m in means[name]], axis=0) for key in keys}

        base = pooled("base")
        pairs = {"card": ("bright", "gloomy")}  # + = brighter
        if contrast is not None:
            pairs["reference"] = ("contrast", "base")  # + = toward the contrast reference's mood
        for direction, (a, b) in pairs.items():
            pa, pb = pooled(a), base if b == "base" else pooled(b)
            directions[direction] = {key: pa[key] - pb[key] for key in keys}
        for key in keys:
            norm = float(np.linalg.norm(base[key]))
            stats[key] = {"state_norm": round(norm, 2)}
            for direction, vectors in directions.items():
                stats[key][f"{direction}_norm_ratio"] = round(float(np.linalg.norm(vectors[key])) / norm, 4)
            if len(directions) == 2:
                c, r = directions["card"][key], directions["reference"][key]
                stats[key]["cosine_card_reference"] = round(
                    float(c @ r / (np.linalg.norm(c) * np.linalg.norm(r))), 3)
        arrays = {f"{d}__{k}": v for d, vs in directions.items() for k, v in vs.items()}
        np.savez(out / "vectors.npz", **arrays)  # pyright: ignore[reportArgumentType]
        print(json.dumps({"directions": stats}, ensure_ascii=False), flush=True)
    else:
        saved = np.load(args.vectors)
        for name in saved.files:
            direction, key = name.split("__")
            directions.setdefault(direction, {})[key] = saved[name]
        for seed in args.seeds:
            records, _ = run(Case(f"seed{seed}-base", base_card, reference, seed, meta={"group": "base"}))
            baselines[seed] = records

    # ---- nudge stage
    if args.stage in ("nudge", "all"):
        locations = args.locations or list(keys)
        chosen = args.directions or list(directions)
        biggest = max(args.scales, key=abs)
        rng = np.random.default_rng(0)
        for seed in args.seeds:
            for direction in chosen:
                for location in locations:
                    vector = directions[direction][location]
                    for scale in args.scales:
                        run(Case(f"seed{seed}-{direction}-{location}-x{scale:+g}", base_card, reference, seed,
                                 nudge={location: mx.array(scale * vector)},
                                 meta={"group": "nudge", "direction": direction, "location": location,
                                       "scale": scale}))
                    # controls on the head and the middle layer only
                    if location in ("head", f"layer{args.layers[len(args.layers) // 2]}"):
                        noise = rng.standard_normal(vector.shape)
                        noise *= abs(biggest) * np.linalg.norm(vector) / np.linalg.norm(noise)
                        run(Case(f"seed{seed}-{direction}-{location}-random", base_card, reference, seed,
                                 nudge={location: mx.array(noise.astype(np.float32))},
                                 meta={"group": "random", "direction": direction, "location": location,
                                       "scale": biggest}))
                        first = baselines[seed]
                        window = line_window(first)
                        off_at = (window.start + window.stop) // 2 if window else boundary + 20
                        run(Case(f"seed{seed}-{direction}-{location}-x{biggest:+g}-off", base_card, reference, seed,
                                 nudge={location: mx.array(biggest * vector)}, off_at=off_at,
                                 meta={"group": "off", "direction": direction, "location": location,
                                       "scale": biggest, "off_at": off_at}))
            for knob, value in (("guidance_scale", 1.0), ("guidance_scale", 2.0), ("eop_bias", 1.0)):
                run(Case(f"seed{seed}-knob-{knob}-{value:g}", base_card, reference, seed, overrides={knob: value},
                         meta={"group": "knob", knob: value}))

    summary = {
        "question": QUESTION, "line": LINE, "moods": MOODS, "boundary_frame": boundary,
        "reference": str(args.reference) if args.reference else None,
        "contrast_reference": str(args.contrast_reference) if args.contrast_reference else None,
        "vectors": str(args.vectors) if args.vectors else None,
        "seeds": args.seeds, "layers": args.layers, "scales": args.scales, "voice_db": VOICE_DB,
        "directions": stats, "cases": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
