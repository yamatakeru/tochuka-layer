"""The user's words as text: Soniox real-time speech recognition, over a WebSocket.

Same shape as :class:`tochuka.asr.MacSpeech`: the PortAudio callback passes
each microphone block to ``feed``; ``on_partial`` gets the utterance so far
while the user talks (final and not-yet-final words), and ``on_utterance`` gets
it when Soniox's endpoint detection decides the user has finished (the
``<end>`` token).

The connection runs on the shared event loop (:mod:`tochuka.aio`): per stream,
one task reads the responses and one sends the audio, and either ending ends
both. If the connection drops, the words heard so far end the utterance, the
audio meanwhile is dropped, and a new stream starts. Callbacks come from the
loop's thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException
from websockets.protocol import State

from .aio import EventLoop

DEFAULT_URL = "wss://stt-rt.jp.soniox.com/transcribe-websocket"  # Japan; needs a Japan project's key (US: stt-rt.soniox.com)
KEY_ENV = "SONIOX_API_KEY"
MODEL = "stt-rt-v6"
CONTEXT = {  # what the conversation is, and names to spell our way (docs: stt/concepts/context)
    "general": [{"key": "domain", "value": "雑談"}, {"key": "agent name", "value": "ハル"}],
    "terms": ["ハル"],
}
SILENT_SECONDS = 15.0  # no response for this long (one comes about every second): the connection is lost
QUEUE_BLOCKS = 90  # about 3 s of microphone audio; more waiting than this is dropped
CLOSE_SECONDS = 1.0  # closing a stream gives up on the server's reply after this long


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


class KeyRejected(Exception):
    """The server refused the key (401): every new stream would be refused too."""


LOST = (OSError, WebSocketException, SonioxError)  # a stream ended by these is replaced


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
            self.final = self.shown  # speech_end_ms stays at the last final word, so late_ms may be overstated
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
        aio: EventLoop,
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
        self.aio = aio
        self._audio: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=QUEUE_BLOCKS)
        self._listening = False
        self._task: asyncio.Task | None = None
        self._sent_samples = 0  # in the current stream

    def start(self) -> None:
        self.aio.call(self._begin)
        self._listening = True

    def feed(self, block: np.ndarray) -> None:
        """Hand over one block of mono float32 microphone audio; safe from the audio callback.

        Audio before ``start``, after ``stop``, or beyond ~3 s waiting to be sent is dropped.
        """
        if self._listening:
            self.aio.call(self._enqueue, block)

    def stop(self) -> None:
        """End the stream; returns once no more callbacks will come (within about CLOSE_SECONDS)."""
        self._listening = False
        with contextlib.suppress(TimeoutError):  # the loop's own stop cancels it anyway
            self.aio.wait(self._end(), CLOSE_SECONDS + 1.0)

    # ------------------------------------------------------------ internals

    def _begin(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run())
        self._task.add_done_callback(self._report)

    async def _end(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.wait([self._task])

    def _report(self, task: asyncio.Task) -> None:
        """A bug ended recognition: say so, rather than go deaf without a word."""
        if not task.cancelled() and (error := task.exception()) is not None:
            self.on_error(f"音声認識（Soniox）が止まりました：{error!r}")

    def _enqueue(self, block: np.ndarray) -> None:
        with contextlib.suppress(asyncio.QueueFull):
            self._audio.put_nowait(block)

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

    async def _run(self) -> None:
        """Keep a stream open until cancelled by ``stop``; a dropped one is replaced after a short wait.

        A refused key ends recognition for good: retrying would only repeat the refusal.

        Cancelling skips the flush: at the end of the conversation the words go nowhere.
        """
        task = self._task
        assert task is not None
        wait, first = 1.0, True
        while True:
            started = time.monotonic()
            rejected = None
            try:
                await self._stream(drop_queued=not first)
            except* KeyRejected as group:  # ``return`` is not allowed in ``except*``
                rejected = group.exceptions[0]
            except* LOST as lost:
                self.on_error(f"音声認識（Soniox）の接続が切れました：{lost.exceptions[0]}")
            if task.cancelling():  # a stream failing as ``stop`` cancels: the TaskGroup drops the cancel
                raise asyncio.CancelledError
            if rejected is not None:
                self.on_error(f"音声認識（Soniox）がキーを受け付けないので止めます：{rejected}"
                              "（キーのプロジェクトのリージョンと --soniox-url が合っているか確かめてください）")
                return
            first = False
            self.transcript.flush(self._sent_ms)
            if time.monotonic() - started > 30:  # it had been working: retry soon
                wait = 1.0
            await asyncio.sleep(wait)
            wait = min(wait * 2, 10.0)

    async def _stream(self, drop_queued: bool) -> None:
        """One stream. ``drop_queued``: audio queued since the last attempt is stale (its words were
        already cut off); on the first attempt it is the user's first words."""
        ws = await connect(self.url, additional_headers={"Authorization": f"Bearer {self.key}"}, open_timeout=10)
        try:
            await ws.send(json.dumps(self._start_request()))
            self._sent_samples = 0
            while drop_queued and not self._audio.empty():
                self._audio.get_nowait()
            async with asyncio.TaskGroup() as tasks:  # one failing cancels the other
                sender = tasks.create_task(self._send(ws))
                await self._receive(ws)
                sender.cancel()
        finally:
            await _close(ws)

    async def _receive(self, ws: ClientConnection) -> None:
        """Turn responses into text until the server says the stream is finished."""
        while True:
            try:
                async with asyncio.timeout(SILENT_SECONDS):
                    message = await ws.recv()
            except TimeoutError as error:
                raise SonioxError(f"no response for {SILENT_SECONDS:.0f} s") from error
            try:
                response = json.loads(message)
            except ValueError as error:
                raise SonioxError(f"not JSON: {message[:80]!r}") from error
            if code := response.get("error_code"):
                error = KeyRejected if code == 401 else SonioxError
                raise error(f"{code} {response.get('error_type')}: {response.get('error_message')}")
            self.transcript.response(response.get("tokens", []), self._sent_ms)
            if response.get("finished"):
                return

    async def _send(self, ws: ClientConnection) -> None:
        """Send the microphone audio as 16-bit PCM. No keepalive: a block comes every ~33 ms."""
        while True:
            block = await self._audio.get()
            await ws.send((np.clip(block, -1.0, 1.0) * 32767).astype("<i2").tobytes())
            self._sent_samples += len(block)


async def _close(ws: ClientConnection) -> None:
    """Close the connection, at most CLOSE_SECONDS. ``close()`` alone first waits, without
    limit, for unsent audio to drain, which a stalled network never does (websockets 17.4)."""
    try:
        async with asyncio.timeout(CLOSE_SECONDS):
            await ws.close()
    except TimeoutError:
        pass
    finally:
        if ws.state is not State.CLOSED:  # timed out, or ``stop`` cancelled the close
            ws.transport.abort()
            await ws.wait_closed()
