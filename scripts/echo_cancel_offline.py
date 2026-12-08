"""Cancel Haru's echo in a probe recording with WebRTC's echo canceller (AEC3), offline (#17).

    uv run --with livekit python scripts/echo_cancel_offline.py runs/echo-probe-<time>/probe.wav [--delay-ms 160] [--rate 16000]

Feeds ``probe.wav`` (from ``scripts/echo_probe.py``; left: microphone, right:
played) to LiveKit's ``AudioProcessingModule`` 10 ms at a time: the played audio
as the reverse (far-end) stream, then the microphone as the near-end stream.
Writes ``cleaned.wav`` next to it in the same layout (left: microphone after
cancelling, right: played), so ``scripts/asr_replay.py`` plays either file.

Prints how much quieter the microphone got where Haru was playing, before and
after ``talk_after`` (``meta.json``): before it there is Haru's echo alone,
after it you talk over Haru, and your voice should stay.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from livekit import rtc
from scipy.signal import resample_poly

SAMPLE_RATE = 24_000
WINDOW = SAMPLE_RATE // 10  # 100 ms, for the energy comparison
SETTLE_SECONDS = 2.0  # left out of the comparison while the canceller adapts


def to_frame(samples: np.ndarray, rate: int) -> rtc.AudioFrame:
    frame = rtc.AudioFrame.create(rate, 1, len(samples))
    np.frombuffer(frame.data, dtype=np.int16)[:] = np.clip(samples * 32768, -32768, 32767).astype(np.int16)
    return frame


def from_frame(frame: rtc.AudioFrame) -> np.ndarray:
    return np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768


def cancel(mic: np.ndarray, played: np.ndarray, delay_ms: int, noise_suppression: bool, rate: int) -> np.ndarray:
    """The microphone with the echo of ``played`` cancelled, processed at ``rate`` and returned at 24 kHz."""
    mic_r, played_r = (resample_poly(x, rate, SAMPLE_RATE).astype(np.float32) for x in (mic, played))
    apm = rtc.AudioProcessingModule(echo_cancellation=True, noise_suppression=noise_suppression)
    chunk = rate // 100  # the module takes exactly 10 ms
    out = np.zeros_like(mic_r)
    for start in range(0, len(mic_r) - chunk + 1, chunk):
        apm.process_reverse_stream(to_frame(played_r[start:start + chunk], rate))
        apm.set_stream_delay_ms(delay_ms)
        near = to_frame(mic_r[start:start + chunk], rate)
        apm.process_stream(near)
        out[start:start + chunk] = from_frame(near)
    return resample_poly(out, SAMPLE_RATE, rate).astype(np.float32)[: len(mic)]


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
    parser = argparse.ArgumentParser(description="Cancel Haru's echo in a probe recording, offline.")
    parser.add_argument("probe", type=Path, help="probe.wav from scripts/echo_probe.py")
    parser.add_argument("--delay-ms", type=int, help="delay hint for the canceller (default: the measured echo lag)")
    parser.add_argument("--noise-suppression", action="store_true")
    parser.add_argument("--rate", type=int, default=SAMPLE_RATE, help="process at this sample rate (e.g. 16000, 48000)")
    parser.add_argument("--out", type=Path, help="default: cleaned.wav next to the probe")
    args = parser.parse_args()

    audio, rate = sf.read(args.probe, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        parser.error(f"{args.probe}: {rate} Hz; expected {SAMPLE_RATE} Hz")
    mic, played = audio[:, 0], audio[:, 1]
    meta_path = args.probe.with_name("meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    talk_after = meta.get("talk_after", len(mic) / rate)

    alone = slice(0, int(talk_after * rate))
    lag_ms, corr = echo_lag(mic[alone], played[alone])
    delay_ms = args.delay_ms if args.delay_ms is not None else round(lag_ms)
    cleaned = cancel(mic, played, delay_ms, args.noise_suppression, args.rate)
    out = args.out or args.probe.with_name("cleaned.wav")
    sf.write(out, np.stack([cleaned, played], axis=1), SAMPLE_RATE, subtype="PCM_16")

    after_lag_ms, after_corr = echo_lag(cleaned[alone], played[alone])
    print(f"echo lag {lag_ms:.0f} ms (corr {corr:.2f}); after cancelling: corr {after_corr:.2f} at {after_lag_ms:.0f} ms;"
          f" delay hint {delay_ms} ms")
    e_mic, e_clean, e_played = energies(mic), energies(cleaned), energies(np.roll(played, round(lag_ms * rate / 1000)))
    times = np.arange(len(e_mic)) * WINDOW / rate
    loud = e_played > np.percentile(e_played, 50)
    for name, part in (("Haru alone", (times >= SETTLE_SECONDS) & (times < talk_after)), ("talking over", times >= talk_after)):
        sel = part & loud
        if sel.sum() >= 10:
            reduction = 10 * np.log10(e_mic[sel].sum() / (e_clean[sel].sum() + 1e-12))
            level = 10 * np.log10(e_clean[sel].mean() + 1e-12)
            print(f"{name}: {reduction:.1f} dB quieter where Haru plays ({sel.sum()} windows), left at {level:.1f} dBFS")
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
