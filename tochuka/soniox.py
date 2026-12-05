"""The user's words as text: Soniox real-time speech recognition, over a WebSocket.

Same shape as :class:`tochuka.asr.MacSpeech`: the PortAudio callback passes
each microphone block to ``feed``; ``on_partial`` gets the utterance so far
while the user talks (final and not-yet-final words), and ``on_utterance`` gets
it when Soniox's endpoint detection decides the user has finished (the
``<end>`` token).

Runs on threads, like the external model (:mod:`tochuka.llm`): one keeps the
connection and reads the responses, one sends the audio. If the connection
drops, the words heard so far end the utterance, the audio meanwhile is
dropped, and a new stream starts.
"""

from __future__ import annotations

import contextlib
import json
import queue
import socket
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.client import ClientConnection, connect

DEFAULT_URL = "wss://stt-rt.soniox.com/transcribe-websocket"  # US; Japan: wss://stt-rt.jp.soniox.com/...
KEY_ENV = "SONIOX_API_KEY"
MODEL = "stt-rt-v6"
CONTEXT = {  # what the conversation is, and names to spell our way (docs: stt/concepts/context)
    "general": [{"key": "domain", "value": "雑談"}, {"key": "agent name", "value": "ハル"}],
    "terms": ["ハル"],
}
PING_SECONDS = 5.0  # a quarter of the server's idle timeout (20 s), as the docs suggest
SILENT_SECONDS = 15.0  # no response (not even a pong) for this long: the connection is lost
QUEUE_BLOCKS = 90  # about 3 s of microphone audio; more waiting than this is dropped


@dataclass
class Endpoint:
    """Endpoint detection, tuned with Soniox's three parameters (docs: stt/rt/endpoint-detection)."""

    max_delay_ms: int = 1500
    latency_level: int = 2
    sensitivity: float = 0.3

    def __post_init__(self) -> None:  # the server would refuse them, only once the stream starts
        if not 500 <= self.max_delay_ms <= 3000:
            raise ValueError(f"max endpoint delay must be 500-3000 ms: {self.max_delay_ms}")
        if self.latency_level not in range(4):
            raise ValueError(f"endpoint latency level must be 0-3: {self.latency_level}")
        if not -1.0 <= self.sensitivity <= 1.0:
            raise ValueError(f"endpoint sensitivity must be -1.0 to 1.0: {self.sensitivity}")


class SonioxError(Exception):
    pass


class Transcript:
    """Soniox responses turned into partial text and utterances; no I/O.

    Final tokens arrive once and accumulate; non-final tokens are replaced by
    each response. ``<end>`` closes the utterance; ``<fin>`` (manual
    finalization) is ignored.
    """

    def __init__(self, on_partial: Callable[[str], None], on_utterance: Callable[..., None]):
        self.on_partial, self.on_utterance = on_partial, on_utterance
        self.final = ""  # this utterance's final words
        self.shown = ""  # what on_partial last got
        self.speech_end_ms: int | None = None  # where the last final word ends in the stream

    def response(self, tokens: list[dict], sent_ms: float) -> None:
        pending = ""
        for token in tokens:
            text = token.get("text", "")
            if not token.get("is_final"):
                pending += text
            elif text == "<end>":
                self._end(sent_ms)
            elif text != "<fin>":
                self.final += text
                self.speech_end_ms = token.get("end_ms", self.speech_end_ms)
        self._show(self.final + pending)

    def flush(self, sent_ms: float) -> None:
        """The stream ended early: what was shown ends the utterance."""
        if self.shown.strip():
            self.final = self.shown
        self._end(sent_ms)

    def _end(self, sent_ms: float) -> None:
        text = self.final.strip()
        if text:
            timing = {}
            if self.speech_end_ms is not None:
                timing = {"sent_ms": round(sent_ms), "speech_end_ms": self.speech_end_ms,
                          "late_ms": round(sent_ms) - self.speech_end_ms}
            self.on_utterance(text, **timing)
            self.shown = ""  # the utterance clears the shown text
        else:
            self._show("")
        self.final, self.speech_end_ms = "", None

    def _show(self, text: str) -> None:
        text = text.strip()
        if text != self.shown:
            self.shown = text
            self.on_partial(text)


class SonioxSpeech:
    def __init__(
        self,
        on_partial: Callable[[str], None],
        on_utterance: Callable[..., None],
        sample_rate: int,
        key: str,
        url: str = DEFAULT_URL,
        endpoint: Endpoint | None = None,
        on_error: Callable[[str], None] | None = None,
    ):
        """``on_partial`` may get "" when shown words are withdrawn. ``on_utterance`` gets the
        text and, when known, keyword arguments for how late it came: ``sent_ms`` (audio sent so
        far), ``speech_end_ms`` (where the last word ended; both from the stream's start) and
        ``late_ms`` (the gap)."""
        if not key:
            raise ValueError(f"{KEY_ENV} is not set")
        self.transcript = Transcript(on_partial, on_utterance)
        self.sample_rate, self.key, self.url = sample_rate, key, url
        self.endpoint = endpoint or Endpoint()
        self.on_error = on_error or (lambda message: print(message, file=sys.stderr))
        self._audio: queue.Queue[np.ndarray] = queue.Queue(maxsize=QUEUE_BLOCKS)
        self._listening = threading.Event()
        self._stop = threading.Event()
        self._ws: ClientConnection | None = None
        self._sent_samples = 0  # in the current stream
        self._streams = 0  # started so far
        self._worker = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._worker.start()
        self._listening.set()

    def feed(self, block: np.ndarray) -> None:
        """Hand over one block of mono float32 microphone audio; safe from the audio callback.

        Audio before ``start``, after ``stop``, or beyond ~3 s waiting to be sent is dropped.
        """
        if self._listening.is_set():
            with contextlib.suppress(queue.Full):
                self._audio.put_nowait(block)

    def stop(self) -> None:
        """End the stream; returns once no more callbacks will come (or after a few seconds)."""
        self._listening.clear()
        self._stop.set()
        ws = self._ws
        if ws is not None:
            _abort(ws)
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)

    # ------------------------------------------------------------ internals

    def _start_request(self) -> dict:
        return {
            "model": MODEL,
            "audio_format": "pcm_s16le",
            "sample_rate": self.sample_rate,
            "num_channels": 1,
            "language_hints": ["ja"],
            "context": CONTEXT,
            "enable_endpoint_detection": True,
            "max_endpoint_delay_ms": self.endpoint.max_delay_ms,
            "endpoint_latency_adjustment_level": self.endpoint.latency_level,
            "endpoint_sensitivity": self.endpoint.sensitivity,
        }

    @property
    def _sent_ms(self) -> float:
        return self._sent_samples * 1000 / self.sample_rate

    def _run(self) -> None:
        """Keep a stream open until ``stop``; a dropped one is replaced after a short wait."""
        wait = 1.0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._stream()
            except (OSError, WebSocketException, SonioxError, ValueError) as error:
                if not self._stop.is_set():
                    self.on_error(f"音声認識（Soniox）の接続が切れました：{error}")
            finally:
                self._ws = None
                if not self._stop.is_set():  # at the end of the conversation the words go nowhere
                    self.transcript.flush(self._sent_ms)
            if time.monotonic() - started > 30:  # it had been working: retry soon
                wait = 1.0
            if self._stop.wait(wait):
                return
            wait = min(wait * 2, 10.0)

    def _stream(self) -> None:
        with connect(self.url, additional_headers={"Authorization": f"Bearer {self.key}"},
                     open_timeout=10) as ws:
            self._ws = ws
            ws.send(json.dumps(self._start_request()))
            self._sent_samples = 0
            self._streams += 1
            # Audio queued while connecting at startup is the user's first words; while the
            # last stream was down, it is stale (its words were already cut off).
            while self._streams > 1 and not self._audio.empty():
                self._audio.get_nowait()
            ended = threading.Event()
            sender = threading.Thread(target=self._send, args=(ws, ended), daemon=True)
            sender.start()
            try:
                while not self._stop.is_set():
                    message = ws.recv(timeout=SILENT_SECONDS)
                    response = json.loads(message)
                    if response.get("error_code"):
                        raise SonioxError(f"{response.get('error_code')} {response.get('error_type')}: "
                                          f"{response.get('error_message')}")
                    if response.get("type") == "pong":
                        continue
                    self.transcript.response(response.get("tokens", []), self._sent_ms)
                    if response.get("finished"):
                        return
            except TimeoutError as error:
                raise SonioxError(f"no response for {SILENT_SECONDS:.0f} s") from error
            finally:
                ended.set()
                sender.join(timeout=1.0)  # so it stops counting before the next stream resets the count
                if sender.is_alive():  # stuck in a send to a stalled network: closing would wait on it
                    _abort(ws)
                    sender.join(timeout=1.0)

    def _send(self, ws: ClientConnection, ended: threading.Event) -> None:
        """Send the microphone audio as 16-bit PCM, with a ping every few seconds."""
        next_ping = time.monotonic() + PING_SECONDS
        try:
            while not ended.is_set():
                try:
                    block = self._audio.get(timeout=0.1)
                    ws.send((np.clip(block, -1.0, 1.0) * 32767).astype("<i2").tobytes())
                    self._sent_samples += len(block)
                except queue.Empty:
                    pass
                if time.monotonic() >= next_ping:
                    ws.send(json.dumps({"type": "ping"}))
                    next_ping += PING_SECONDS
        except (OSError, WebSocketException):
            pass  # the reading side sees the connection end and reconnects


def _abort(ws: ClientConnection) -> None:
    """Break the connection at once. ``close()`` would wait for a send stuck on a stalled
    network (it holds the same lock); shutting the socket down makes that send fail."""
    with contextlib.suppress(OSError):
        ws.socket.shutdown(socket.SHUT_RDWR)
