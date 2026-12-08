"""Talk with Haru while the external model decides what it says.

    uv run --env-file .env python -m tochuka.live

``--haru-only`` runs Haru alone, without the layer, as a baseline to compare with.

Speakers work as well as earphones: Haru's voice coming back into the
microphone is cancelled before Haru and speech recognition hear it
(:mod:`tochuka.echo`; ``--no-echo-cancel`` turns it off). The terminal
shows the conversation, with a live view of the last seconds below it
(:mod:`tochuka.view`). Ctrl-C ends the conversation and writes
``runs/live-<time>/``: ``events.jsonl``, ``conversation.wav`` (left: what Haru
heard of you, right: Haru as generated), and ``microphone.wav`` (left: the
microphone before cancelling, right: what was played, lined up as the callback
saw them; ``scripts/echo_cancel_offline.py`` reads it).

``--list-devices`` lists the microphones and speakers; ``--input-device`` and
``--output-device`` pick one by number or part of its name.

Speech recognition is Soniox (:mod:`tochuka.soniox`, ``SONIOX_API_KEY`` in
``.env``); ``--asr mac`` uses macOS's own instead (:mod:`tochuka.asr`).

Threads: PortAudio's callback only moves audio in and out of buffers; the main
thread owns the model (MLX) and steps Haru as each 133 ms of microphone audio
arrives; the external APIs (Soniox, the external model) and the conversation's
side of speech recognition run on one asyncio event loop in its own thread
(:mod:`tochuka.aio`; macOS's recognition has its own thread and hands over to
the loop), and talk to the model thread only through the :class:`Injector`. Speech
recognition gets the same microphone blocks from the callback, after the echo is
cancelled, so it hears what Haru hears and does not wait when Haru falls behind.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import json
import os
import queue
import signal
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import haru_mlx.session as haru_session
import numpy as np
import sounddevice as sd
import soundfile as sf
from haru_mlx import DuplexConfig, DuplexSession, HaruModel
from haru_mlx.audio import load_audio, prepare_reference, trim_silence

from . import config, soniox
from .aio import STOP_SECONDS, EventLoop
from .asr import MacSpeech
from .echo import EchoCanceller
from .injector import MAX_WAIT_FRAMES, Injector, split_phrases
from .llm import DEFAULT_BASE_URL, ChatModel, EchoModel
from .view import DIM, RESET, View

SAMPLE_RATE = 24_000
BLOCK = 800  # microphone samples per callback: 4 per frame (stage 0)
WARMUP_FRAMES = 16
MIC_QUEUE_BLOCKS = 30  # about 1 s; if Haru falls further behind, the oldest audio is dropped
PLAYER_MAX_FRAMES = 3  # Haru's audio waiting for the speaker beyond this is dropped, so the delay cannot build up
REFERENCE_SECONDS = (3.0, 180.0)  # what Haru expects of a voice reference (haru_mlx.audio)


class Log:
    def __init__(self, path: Path):
        self.started = time.monotonic()
        self._file = path.open("w", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, kind: str, **fields) -> None:
        record = {"t": round(time.monotonic() - self.started, 3), "kind": kind, **fields}
        with self._lock:
            if not self._file.closed:  # a reply that did not end within the loop's stop may still write
                self._file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(self) -> None:
        with self._lock:
            self._file.close()


def load_reference(paths: list[Path]) -> tuple[np.ndarray, float]:
    """Haru's voice from one speaker's recordings: each trimmed of silence, then joined.

    Haru keeps the last 180 s. Returns the clip and the joined length in seconds.
    Exits, before the model is loaded, on a file that cannot be read or is silent,
    or when less than 3 s of voice remains.
    """
    clips = []
    for path in paths:
        try:
            clip = trim_silence(load_audio(path))
        except (OSError, ValueError) as error:
            raise SystemExit(f"参照音声 {path} を読めません：{error}") from error
        if not len(clip):
            raise SystemExit(f"参照音声 {path} は無音です（-45 dBFS 未満）")
        clips.append(clip)
    joined = np.concatenate(clips)
    reference = prepare_reference(joined)
    seconds, used = len(joined) / SAMPLE_RATE, len(reference) / SAMPLE_RATE
    low, high = REFERENCE_SECONDS
    if used < low:
        raise SystemExit(f"参照音声が {used:.1f} 秒しかありません。{low:.0f} 秒以上にしてください")
    note = f"（{high:.0f} 秒を超えた分は前から削りました）" if seconds > high else ""
    print(f"参照音声：{len(paths)} 本、{used:.1f} 秒{note}", flush=True)
    return reference, seconds


class Player:
    """Haru's frames waiting for the speaker; read by PortAudio's callback.

    At most ``max_frames`` wait: when Haru produced frames faster than they
    play (catching up after a stall), the oldest are dropped instead of
    delaying everything after them.
    """

    def __init__(self, cushion_frames: int = 2, frame_samples: int = 3200, max_frames: int = PLAYER_MAX_FRAMES):
        self._cushion = cushion_frames * frame_samples
        self._chunks: deque[np.ndarray] = deque([np.zeros(self._cushion, dtype=np.float32)])
        self._offset = 0
        self._max_samples = max_frames * frame_samples
        self._lock = threading.Lock()
        self.dropped_samples = 0

    def reset(self) -> None:
        """Back to the silent cushion alone (a stall may have played it out)."""
        with self._lock:
            self._chunks = deque([np.zeros(self._cushion, dtype=np.float32)])
            self._offset = 0

    def push(self, audio: np.ndarray) -> None:
        with self._lock:
            self._chunks.append(audio)
            waiting = sum(len(chunk) for chunk in self._chunks) - self._offset
            while waiting > self._max_samples and len(self._chunks) > 1:
                head = len(self._chunks.popleft()) - self._offset
                self._offset = 0
                waiting -= head
                self.dropped_samples += head

    def read(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        with self._lock:
            while filled < n and self._chunks:
                chunk = self._chunks[0]
                take = min(n - filled, len(chunk) - self._offset)
                out[filled:filled + take] = chunk[self._offset:self._offset + take]
                filled += take
                self._offset += take
                if self._offset == len(chunk):
                    self._chunks.popleft()
                    self._offset = 0
        return out


class Conversation:
    """What was said, and the external model's turns.

    Speech recognition's callbacks and the replies run on the event loop's thread
    (:mod:`tochuka.aio`), so a reply is stopped by cancelling its task and never
    runs on past that; only ``haru_text`` comes from the model thread.
    """

    def __init__(self, model, injector: Injector, log: Log, view: View, interrupt_chars: int):
        self.model, self.injector, self.log, self.view = model, injector, log, view
        self.interrupt_chars = interrupt_chars
        self.history: list[dict] = []
        self.haru_said = ""  # Haru's words since the user's last utterance
        self._lock = threading.Lock()  # haru_said, shared with the model thread
        self._reply_task: asyncio.Task | None = None
        self._closed = False

    # ------------------------------------------------ from the model thread

    def haru_text(self, text: str, forced: bool) -> None:
        with self._lock:
            self.haru_said += text
        self.view.haru_text(text, forced)

    # ------------------------------------------------ from speech recognition, on the event loop

    def user_partial(self, text: str) -> None:
        """The utterance so far; "" when the recognizer withdrew the words it had shown."""
        self.injector.user_talking = bool(text)
        self.log.write("asr_partial", text=text)
        self.view.partial(text)
        if self.injector.busy and len(text) >= self.interrupt_chars:
            self._stop_reply(finish_chunk=False)
            with self._lock:
                self.haru_said = self.haru_said.rstrip() + "…（遮られた）"
            self.log.write("interrupt", text=text)
            self.view.interrupted()

    def user_utterance(self, text: str, **timing: int) -> None:
        """The user finished speaking; ``timing`` is how late it came, if the recognizer knows (Soniox)."""
        self.injector.user_talking = False
        self.view.utterance(text)
        self.log.write("asr_utterance", text=text, **timing)
        # what the user just said may change the answer: the rest of the last reply is out of date (#24)
        if dropped := self._stop_reply(finish_chunk=True):
            self.log.write("drop", text=dropped)
        with self._lock:
            said = self.haru_said.strip()
            if said:
                self.history.append({"role": "assistant", "content": said})
            self.history.append({"role": "user", "content": text})
            self.haru_said = ""
            messages = list(self.history[-40:])
        if self.model is None or self._closed:  # Haru alone, or a late utterance (macOS) after the end
            return
        self._reply_task = asyncio.get_running_loop().create_task(self._reply(messages))

    def asr_error(self, message: str) -> None:
        self.log.write("asr_error", message=message)
        self.view.say(f"{DIM}[{message}]{RESET}")

    async def close(self) -> None:
        """The conversation ends: stop the running reply, and let go of the external model's connection."""
        self._closed = True
        self._stop_reply(finish_chunk=False)
        if self._reply_task is not None:
            await asyncio.wait([self._reply_task])
        if self.model is not None:
            await self.model.close()

    def _stop_reply(self, finish_chunk: bool) -> str:
        """Cancel the running reply and drop its words not yet spoken, in one step so that none are
        left behind to be spoken after a newer reply has started; returns the dropped words.

        ``finish_chunk``: let the chunk being spoken end (see :meth:`Injector.clear`).
        """
        if self._reply_task is not None:
            self._reply_task.cancel()
        return self.injector.clear(finish_chunk)

    async def _reply(self, messages: list[dict]) -> None:
        owner = asyncio.current_task()  # the view ignores a replaced reply by this
        started = time.monotonic()
        self.log.write("llm_start")
        self.view.llm("waiting", owner)
        buffer, reply, first, cancelled = "", "", True, False

        def inject(phrase: str) -> None:
            self.injector.push_text(phrase)
            self.log.write("inject", text=phrase)

        try:
            async for delta in self.model.stream(messages):
                if first:
                    self.log.write("llm_first", seconds=round(time.monotonic() - started, 2))
                    self.view.llm("streaming", owner)
                    first = False
                buffer += delta
                reply += delta
                self.view.reply(delta, owner)
                phrases, buffer = split_phrases(buffer)
                for phrase in phrases:
                    inject(phrase)
            if buffer.strip():
                inject(buffer.strip())
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as error:  # noqa: BLE001 -- a failed turn must not end the conversation
            message = f"{type(error).__name__}: {error}"  # httpx's timeouts have no message of their own
            self.log.write("llm_error", message=message)
            self.view.say(f"{DIM}[外部モデルのエラー：{message}]{RESET}")
        finally:
            self.view.llm("", owner)
            self.log.write("llm_done", text=reply, cancelled=cancelled,
                           seconds=round(time.monotonic() - started, 2))


def device_arg(value: str) -> int | str:
    """A device number, or part of its name (as in ``--list-devices``)."""
    return int(value) if value.isdigit() else value


def resolve_device(device: int | str | None, kind: str) -> dict:
    """The input or output device to use (the system default for None); raises ValueError."""
    try:
        info = sd.query_devices(device, kind)
        check = sd.check_input_settings if kind == "input" else sd.check_output_settings
        check(device=info["index"], channels=1, samplerate=SAMPLE_RATE, dtype="float32")
    except (ValueError, sd.PortAudioError) as error:
        raise ValueError(f"{kind} device {device!r}: {error} (see --list-devices)") from error
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Talk with Haru; the external model decides what it says.")
    parser.add_argument("--llm-model", default="deepseek-v4.1-flash", help="any model on OpenCode Go, e.g. glm-5.3-flash")
    parser.add_argument("--llm-reasoning", default="none", help="reasoning_effort sent to the API ('' to omit)")
    parser.add_argument("--llm-base-url", default=DEFAULT_BASE_URL, help="any OpenAI-compatible API (LM Studio, ...)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--echo", action="store_true", help="no external model: Haru repeats you (wiring check)")
    mode.add_argument("--haru-only", action="store_true",
                      help="Haru alone, without the layer (a baseline): nothing is injected, no external model")
    parser.add_argument("--config", type=Path, default=config.DEFAULT_PATH,
                        help="prompts for Haru and the external model (TOML; see config/default.toml)")
    parser.add_argument("--reference", type=Path, nargs="+",
                        help="Haru's voice: recordings of one speaker, 3-180 s in all (several files are joined)")
    parser.add_argument("--quantize", choices=("8", "none"), default="8")
    parser.add_argument("--interrupt-chars", type=int, default=4,
                        help="user text this long while Haru speaks injected words stops the injection")
    parser.add_argument("--asr", choices=("soniox", "mac"), default="soniox",
                        help="speech recognition: Soniox (needs SONIOX_API_KEY) or macOS's own, on this Mac")
    parser.add_argument("--soniox-url", default=soniox.DEFAULT_URL,
                        help="Soniox's region, matching the key's project (US: wss://stt-rt.soniox.com/transcribe-websocket)")
    defaults = soniox.Endpoint()
    parser.add_argument("--endpoint-delay", type=int, default=defaults.max_delay_ms,
                        help="Soniox: most ms after your speech ends before your utterance ends (500-3000)")
    parser.add_argument("--endpoint-level", type=int, choices=range(4), default=defaults.latency_level,
                        help="Soniox: how much sooner than its default your utterance ends (0-3)")
    parser.add_argument("--endpoint-sensitivity", type=float, default=defaults.sensitivity,
                        help="Soniox: how readily your utterance ends (-1.0 to 1.0)")
    parser.add_argument("--silence", type=float, default=0.7,
                        help="--asr mac only: seconds without new words that end your utterance")
    parser.add_argument("--max-wait-frames", type=int, default=MAX_WAIT_FRAMES,
                        help="PAD frames Haru may stay silent, with the external model's words waiting, "
                             "before the layer starts them (Haru may start them sooner)")
    parser.add_argument("--list-devices", action="store_true", help="list the microphones and speakers, then exit")
    parser.add_argument("--input-device", type=device_arg, help="microphone: number or part of the name")
    parser.add_argument("--output-device", type=device_arg, help="speaker: number or part of the name")
    parser.add_argument("--no-echo-cancel", action="store_true",
                        help="pass the microphone on as it is, Haru's voice from the speakers included")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return
    try:  # before loading Haru, so a typo fails at once
        prompts = config.load(args.config)
        mic_device = resolve_device(args.input_device, "input")
        speaker_device = resolve_device(args.output_device, "output")
    except ValueError as error:
        parser.error(str(error))
    try:
        endpoint = soniox.Endpoint(args.endpoint_delay, args.endpoint_level, args.endpoint_sensitivity)
    except ValueError as error:
        parser.error(str(error))
    soniox_key = os.environ.get(soniox.KEY_ENV, "")
    if args.asr == "soniox" and not soniox_key:
        parser.error(f"{soniox.KEY_ENV} がありません（.env に書いて --env-file .env で起動）。"
                     "macOS の音声認識で話すなら --asr mac")

    reference, reference_seconds = load_reference(args.reference) if args.reference else (None, 0.0)

    out = Path("runs") / f"live-{datetime.now().astimezone():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "events.jsonl")
    log.write("devices", input=mic_device["name"], output=speaker_device["name"])

    if reference is not None:
        log.write("reference", files=[str(p) for p in args.reference], seconds=round(reference_seconds, 1),
                  used_seconds=round(len(reference) / SAMPLE_RATE, 1))
    print("loading Haru ...", flush=True)
    model = HaruModel.from_pretrained("higurashi-ai/Haru-4B", quantize=None if args.quantize == "none" else 8)
    frame_samples = model.config.frame_samples
    session = DuplexSession(model, system_prompt=prompts.haru, reference=reference, config=DuplexConfig())

    injector = Injector(model.tokenizer, session.pad_id, session.eop_id, max_wait_frames=args.max_wait_frames)
    if args.haru_only:  # Haru samples its own tokens; the injector only reports an empty state to the view
        llm, llm_name = None, "なし（Haru 単体）"
    else:
        haru_session.sample_token = injector.sample_token
        llm = EchoModel() if args.echo else ChatModel(args.llm_model, prompts.external, args.llm_base_url,
                                                      reasoning_effort=args.llm_reasoning or None)
        llm_name = "echo" if args.echo else args.llm_model
    log.write("mode", haru_only=args.haru_only, echo=args.echo, llm=llm_name, asr=args.asr,
              max_wait_frames=args.max_wait_frames, echo_cancel=not args.no_echo_cancel)
    log.write("prompts", config=str(args.config), haru=prompts.haru, external=prompts.external)
    view = View(injector, external=llm is not None)
    conversation = Conversation(llm, injector, log, view, args.interrupt_chars)
    aio = EventLoop()
    kinds = {session.pad_id: "pad", session.eop_id: "eop"}

    # The first frames compile kernels and are slow; run them before the audio starts.
    frame = session.start()
    silence = np.zeros(frame_samples, dtype=np.float32)
    for _ in range(WARMUP_FRAMES):
        frame = session.step(silence)

    mic: queue.Queue[np.ndarray] = queue.Queue(maxsize=MIC_QUEUE_BLOCKS)
    dropped = 0  # microphone blocks dropped because Haru fell behind
    startup_dropped = 0  # microphone audio thrown away before the conversation started
    player = Player(frame_samples=frame_samples)
    recorded_user, recorded_haru = [], [np.zeros(2 * frame_samples, dtype=np.float32)]  # the player's cushion
    recorded_mic, recorded_played = [], []  # from the callback, before cancelling
    user_rms = 0.0  # loudest microphone block since the last frame, for the view
    canceller = None if args.no_echo_cancel else EchoCanceller(SAMPLE_RATE)

    def callback(indata, outdata, frames, when, status) -> None:
        nonlocal dropped
        played = player.read(frames)
        outdata[:, 0] = played
        raw = indata[:, 0].copy()
        recorded_mic.append(raw)
        recorded_played.append(played)
        block = canceller.process(raw, played) if canceller else raw
        if mic.full():
            try:
                mic.get_nowait()
                dropped += 1
            except queue.Empty:
                pass
        mic.put_nowait(block)
        speech.feed(block)

    if args.asr == "soniox":
        log.write("asr", url=args.soniox_url, model=soniox.MODEL, endpoint=vars(endpoint))
        speech = soniox.SonioxSpeech(aio, conversation.user_partial, conversation.user_utterance, SAMPLE_RATE,
                                     soniox_key, url=args.soniox_url, endpoint=endpoint,
                                     on_error=conversation.asr_error)
    else:  # its callbacks come from its own thread: hand them to the loop
        speech = MacSpeech(functools.partial(aio.call, conversation.user_partial),
                           functools.partial(aio.call, conversation.user_utterance),
                           sample_rate=SAMPLE_RATE, silence_seconds=args.silence)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())  # end at a frame boundary, not inside PortAudio
    stream = sd.Stream(samplerate=SAMPLE_RATE, blocksize=BLOCK, channels=1, dtype="float32", callback=callback,
                       device=(mic_device["index"], speaker_device["index"]))
    try:
        aio.start()
        with stream:
            speech.start()
            print(f"話しかけてください（Ctrl-C で終了）。外部モデル：{llm_name}\n", flush=True)
            view.start()
            # Starting up can stall for seconds (cause unconfirmed; see docs/overview.md); the audio
            # queued meanwhile is stale. Processed now, it would make Haru produce frames ahead of
            # time and every later frame would play that much late.
            while True:
                try:
                    mic.get_nowait()
                    startup_dropped += 1
                except queue.Empty:
                    break
            startup_dropped += dropped
            dropped = 0
            player.reset()
            while not stop.is_set():
                try:
                    block = mic.get(timeout=0.5)
                except queue.Empty:
                    continue
                session.feed(block)
                recorded_user.append(block)
                user_rms = max(user_rms, float(np.sqrt(np.mean(block ** 2))))
                while session.frames_ready > 0:
                    frame = session.step()
                    player.push(frame.audio)
                    recorded_haru.append(frame.audio)
                    inserted = injector.last_choice == "inserted"
                    log.write("frame", index=frame.index, token=frame.token,
                              type=kinds.get(frame.token, "text"), choice=injector.last_choice,
                              waiting=injector.last_waiting, text=frame.text,
                              step_ms=round(frame.seconds * 1000, 1))
                    if frame.text.strip():
                        conversation.haru_text(frame.text, inserted)
                    view.frame(user_rms, float(np.sqrt(np.mean(frame.audio ** 2))),
                               kinds.get(frame.token, "text"), inserted)
                    user_rms = 0.0
    finally:
        speech.stop()
        with contextlib.suppress(Exception):  # whatever happens, save the recording
            aio.wait(conversation.close(), STOP_SECONDS)
        aio.stop()
        view.stop()
        log.write("end", dropped_mic_blocks=dropped, startup_mic_blocks=startup_dropped,
                  dropped_haru_seconds=round(player.dropped_samples / SAMPLE_RATE, 2))

    log.close()
    user = np.concatenate(recorded_user) if recorded_user else np.zeros(0, dtype=np.float32)
    haru = np.concatenate(recorded_haru)
    n = min(len(user), len(haru))
    sf.write(out / "conversation.wav", np.stack([user[:n], haru[:n]], axis=1), SAMPLE_RATE, subtype="PCM_16")
    if recorded_mic:
        sf.write(out / "microphone.wav", np.stack([np.concatenate(recorded_mic), np.concatenate(recorded_played)], axis=1),
                 SAMPLE_RATE, subtype="PCM_16")
    print(f"\n-> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
