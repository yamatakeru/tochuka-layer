"""Remove Haru's own voice from the microphone, so that Haru and speech recognition hear only you (#17).

With speakers instead of earphones, Haru's voice comes back into the
microphone, and both Haru and speech recognition take it for yours.
:class:`EchoCanceller` takes it out with WebRTC's echo canceller (AEC3, through
LiveKit's ``AudioProcessingModule``), using as its reference the audio the
callback writes to the speaker. It runs in PortAudio's callback, before the
microphone audio splits between Haru and speech recognition.

The canceller finds the delay between the speaker and the microphone itself;
no delay is set per device.
"""

from __future__ import annotations

import numpy as np
from livekit import rtc


def _to_frame(samples: np.ndarray, sample_rate: int) -> rtc.AudioFrame:
    frame = rtc.AudioFrame.create(sample_rate, 1, len(samples))
    np.frombuffer(frame.data, dtype=np.int16)[:] = np.clip(samples * 32768, -32768, 32767).astype(np.int16)
    return frame


class EchoCanceller:
    """Microphone blocks in, the same blocks without the echo of what was played out, about 20 ms later.

    The module takes exactly 10 ms at a time, and a block need not be a whole
    number of those; the output runs a fixed 10 ms behind the input so that
    every block comes back at its own length. The module itself adds about
    another 10 ms (measured, #17).
    """

    def __init__(self, sample_rate: int):
        self._rate = sample_rate
        self._chunk = sample_rate // 100
        self._apm = rtc.AudioProcessingModule(echo_cancellation=True)
        self._mic = np.zeros(0, dtype=np.float32)  # not yet processed
        self._played = np.zeros(0, dtype=np.float32)
        self._out = np.zeros(self._chunk, dtype=np.float32)  # processed, not yet returned; starts 10 ms ahead

    def process(self, mic: np.ndarray, played: np.ndarray) -> np.ndarray:
        """``mic`` without the echo; ``played`` is what goes to the speaker in the same callback."""
        self._mic = np.concatenate([self._mic, mic])
        self._played = np.concatenate([self._played, played])
        done = []
        chunk = self._chunk
        while len(self._mic) >= chunk:
            self._apm.process_reverse_stream(_to_frame(self._played[:chunk], self._rate))
            self._apm.set_stream_delay_ms(0)  # let it find the delay (#17: a hint did not help)
            near = _to_frame(self._mic[:chunk], self._rate)
            self._apm.process_stream(near)
            done.append(np.frombuffer(near.data, dtype=np.int16).astype(np.float32) / 32768)
            self._mic, self._played = self._mic[chunk:], self._played[chunk:]
        self._out = np.concatenate([self._out, *done])
        block, self._out = self._out[:len(mic)], self._out[len(mic):]
        return block
