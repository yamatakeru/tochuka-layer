"""Cancel Haru's echo in a recording offline, as the live client does (#17).

    uv run python scripts/echo_cancel_offline.py runs/echo-probe-<time>/probe.wav
    uv run python scripts/echo_cancel_offline.py runs/live-<time>/microphone.wav

Takes a recording whose left channel is the microphone and right channel what
was played, lined up as the callback saw them (``probe.wav`` from
``scripts/echo_probe.py``, or the live client's ``microphone.wav``), and runs
it through :class:`tochuka.echo.EchoCanceller` in the live client's blocks.
Writes ``cleaned.wav`` next to it in the same layout, so
``scripts/asr_replay.py`` plays either file.

Prints the echo's delay and correlation before and after, and how much quieter
the microphone got where Haru was playing, before and after ``talk_after``
(``meta.json`` of a probe): before it there is Haru's echo alone, after it you
talk over Haru, and your voice should stay. Judge by speech recognition and by
ear, not by these numbers alone: other sounds in the room count as your voice here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tochuka.echo import EchoCanceller

SAMPLE_RATE = 24_000
BLOCK = 800  # as the live client's callback
WINDOW = SAMPLE_RATE // 10  # 100 ms, for the energy comparison
SETTLE_SECONDS = 2.0  # left out of the comparison while the canceller adapts


def cancel(mic: np.ndarray, played: np.ndarray) -> np.ndarray:
    canceller = EchoCanceller(SAMPLE_RATE)
    return np.concatenate([canceller.process(mic[i:i + BLOCK], played[i:i + BLOCK])
                           for i in range(0, len(mic), BLOCK)])


def energies(signal: np.ndarray) -> np.ndarray:
    n = len(signal) // WINDOW
    return (signal[: n * WINDOW].reshape(n, WINDOW) ** 2).mean(axis=1)


def echo_lag(mic: np.ndarray, played: np.ndarray) -> tuple[float, float]:
    """The delay (ms) at which the microphone best matches the played audio, and that correlation."""
    n = 1 << int(np.ceil(np.log2(2 * len(mic))))
    corr = np.fft.irfft(np.fft.rfft(mic, n) * np.conj(np.fft.rfft(played, n)), n)[:SAMPLE_RATE]
    k = int(np.argmax(np.abs(corr)))
    return k / SAMPLE_RATE * 1000, float(corr[k] / (np.sqrt((mic ** 2).sum() * (played ** 2).sum()) + 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser(description="Cancel Haru's echo in a recording, offline.")
    parser.add_argument("recording", type=Path, help="left: microphone, right: played (probe.wav, microphone.wav)")
    parser.add_argument("--out", type=Path, help="default: cleaned.wav next to the recording")
    args = parser.parse_args()

    audio, rate = sf.read(args.recording, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        parser.error(f"{args.recording}: {rate} Hz; expected {SAMPLE_RATE} Hz")
    mic, played = audio[:, 0], audio[:, 1]
    meta_path = args.recording.with_name("meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    talk_after = meta.get("talk_after")  # None for a live run: Haru and you are not apart

    cleaned = cancel(mic, played)
    out = args.out or args.recording.with_name("cleaned.wav")
    sf.write(out, np.stack([cleaned, played], axis=1), SAMPLE_RATE, subtype="PCM_16")

    # the lag from Haru alone when there is enough of it, else from everything (your voice only weakens the match)
    measured = slice(0, int(talk_after * rate)) if talk_after is not None and talk_after >= SETTLE_SECONDS else slice(None)
    lag_ms, corr = echo_lag(mic[measured], played[measured])
    after_lag_ms, after_corr = echo_lag(cleaned[measured], played[measured])
    print(f"echo lag {lag_ms:.0f} ms (corr {corr:.2f}); after cancelling: corr {after_corr:.2f} at {after_lag_ms:.0f} ms")
    shift = round(lag_ms * rate / 1000)
    e_mic, e_clean, e_played = energies(mic), energies(cleaned), energies(np.roll(played, shift))
    times = np.arange(len(e_mic)) * WINDOW / rate
    loud = e_played > np.percentile(e_played, 50)
    settled = times >= SETTLE_SECONDS
    parts = ([("Haru alone", settled & (times < talk_after)), ("talking over", settled & (times >= talk_after))]
             if talk_after is not None else [("Haru and you, not apart", settled)])
    for name, part in parts:
        sel = part & loud
        if sel.sum() >= 10:
            reduction = 10 * np.log10(e_mic[sel].sum() / (e_clean[sel].sum() + 1e-12))
            level = 10 * np.log10(e_clean[sel].mean() + 1e-12)
            print(f"{name}: {reduction:.1f} dB quieter where Haru plays ({sel.sum()} windows), left at {level:.1f} dBFS")
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
