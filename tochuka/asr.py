"""The user's words as text: macOS speech recognition, on this Mac only.

Listens to the default microphone on its own (AVAudioEngine), next to the
PortAudio stream that feeds Haru. Partial results arrive while the user talks;
an utterance ends when the text has not changed for ``silence_seconds``. Each
utterance runs in a fresh recognition request (a request is limited to about a
minute).
"""

# PyObjC fills these modules at runtime, so their classes are invisible to pyright.
# pyright: reportAttributeAccessIssue=false

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import AVFoundation
import Foundation
import Speech


class MacSpeech:
    def __init__(
        self,
        on_partial: Callable[[str], None],
        on_utterance: Callable[[str], None],
        locale: str = "ja-JP",
        silence_seconds: float = 0.7,
    ):
        self.on_partial, self.on_utterance = on_partial, on_utterance
        self.silence_seconds = silence_seconds
        self.recognizer = Speech.SFSpeechRecognizer.alloc().initWithLocale_(
            Foundation.NSLocale.localeWithLocaleIdentifier_(locale)
        )
        if self.recognizer is None or not self.recognizer.isAvailable():
            raise RuntimeError(f"speech recognition for {locale} is not available")
        self.recognizer.setQueue_(Foundation.NSOperationQueue.alloc().init())
        self.engine = AVFoundation.AVAudioEngine.alloc().init()
        self._lock = threading.Lock()
        self._request = None
        self._task = None
        self._text = ""  # the utterance so far
        self._done = ""  # text before the recognizer last started over
        self._latest = ""  # the recognizer's current text
        self._changed = 0.0
        self._stop = threading.Event()

    def start(self) -> None:
        status = _authorize()
        if status != Speech.SFSpeechRecognizerAuthorizationStatusAuthorized:
            raise RuntimeError(f"speech recognition is not authorized (status {status})")
        self._new_request()
        node = self.engine.inputNode()
        node.installTapOnBus_bufferSize_format_block_(0, 1024, node.outputFormatForBus_(0), self._tap)
        self.engine.prepare()
        ok, error = self.engine.startAndReturnError_(None)
        if not ok:
            raise RuntimeError(f"could not start the microphone for speech recognition: {error}")
        threading.Thread(target=self._watch, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self.engine.inputNode().removeTapOnBus_(0)
        self.engine.stop()
        with self._lock:
            if self._request is not None:
                self._request.endAudio()

    # ------------------------------------------------------------ internals

    def _tap(self, buffer, when) -> None:
        request = self._request
        if request is not None:
            request.appendAudioPCMBuffer_(buffer)

    def _new_request(self, after_silence: bool = False) -> str | None:
        """Start a fresh recognition request and return the old one's text.

        With ``after_silence``, only if the text is still unchanged for
        ``silence_seconds`` (checked under the same lock as the switch, so a
        result arriving meanwhile is not lost); otherwise returns None.
        """
        request = Speech.SFSpeechAudioBufferRecognitionRequest.alloc().init()
        request.setShouldReportPartialResults_(True)
        request.setRequiresOnDeviceRecognition_(True)
        request.setAddsPunctuation_(True)

        def handle(result, error, request=request) -> None:
            if result is None:
                return
            latest = str(result.bestTranscription().formattedString())
            with self._lock:
                if request is not self._request or latest == self._latest:
                    return
                # On-device recognition starts its text over after a pause; keep
                # what came before as part of the same utterance.
                if self._latest and not _bare(latest).startswith(_bare(self._latest)[:2]):
                    self._done += self._latest
                self._latest = latest
                self._text, self._changed = self._done + latest, time.monotonic()
                text = self._text
            self.on_partial(text)

        with self._lock:
            if after_silence and not self._quiet():
                return None
            text = self._text
            old_request, old_task = self._request, self._task
            self._request, self._text, self._done, self._latest = request, "", "", ""
            self._task = self.recognizer.recognitionTaskWithRequest_resultHandler_(request, handle)
        if old_request is not None:
            old_request.endAudio()
        if old_task is not None:
            old_task.cancel()
        return text

    def _quiet(self) -> bool:
        """Whether the utterance has ended; call with ``_lock`` held."""
        return bool(self._text) and time.monotonic() - self._changed > self.silence_seconds

    def _watch(self) -> None:
        while not self._stop.wait(0.05):
            with self._lock:
                quiet = self._quiet()
            if quiet:
                text = self._new_request(after_silence=True)
                if text and not self._stop.is_set():
                    self.on_utterance(text)


def _authorize(timeout: float = 60.0) -> int:
    """The speech recognition permission; asks the user the first time.

    The answer is delivered through the run loop, so this spins the calling
    thread's run loop until it arrives.
    """
    status = Speech.SFSpeechRecognizer.authorizationStatus()
    if status != Speech.SFSpeechRecognizerAuthorizationStatusNotDetermined:
        return status
    answer: list[int] = []
    Speech.SFSpeechRecognizer.requestAuthorization_(answer.append)
    loop, deadline = Foundation.NSRunLoop.currentRunLoop(), time.monotonic() + timeout
    while not answer and time.monotonic() < deadline:
        loop.runUntilDate_(Foundation.NSDate.dateWithTimeIntervalSinceNow_(0.1))
    return answer[0] if answer else Speech.SFSpeechRecognizer.authorizationStatus()


def _bare(text: str) -> str:
    """Text without punctuation and spaces, to compare two results."""
    return "".join(ch for ch in text if ch not in "、。，．,.？！?! 　")
