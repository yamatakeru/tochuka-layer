"""A live view in the terminal: the last seconds of both voices, and the layer's state.

The conversation log scrolls above; a footer at the bottom is redrawn several
times a second by its own thread::

    ──────── 直近 10 秒
    あなた  ▁▃▆▇▆▃▁            ▂▅▆▃
    Haru      ▂▂     ▁▃▅▆▆▅▃▂▁▃▅▆
    重なり           ====
    文字        |--   |====  |===
    Haru：まずは週に三回、
    認識中：じゃあ明日から
    状態：差し込み中（残り 2 チャンク）｜外部モデル：応答中 1.8 秒

Other threads only record into it (cheap, under a lock); nothing here touches MLX.
When stdout is not a terminal, only the log lines are printed.
"""

from __future__ import annotations

import math
import shutil
import sys
import threading
import time
import unicodedata
from collections import deque

BARS = " ▁▂▃▄▅▆▇█"
VOICED = 2  # bar level from which a voice counts as sounding, for 重なり (a provisional threshold)
FRAMES = 75  # about 10 s of 133 ms frames
LABEL = 8  # display columns for the row labels
CYAN, MAGENTA, YELLOW, RED, DIM, RESET = "\033[36m", "\033[35m", "\033[33m", "\033[31m", "\033[2m", "\033[0m"


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _head(text: str, columns: int) -> str:
    """The start of ``text`` that fits in ``columns``."""
    out, used = [], 0
    for ch in text:
        used += _width(ch)
        if used > columns:
            break
        out.append(ch)
    return "".join(out)


def _tail(text: str, columns: int) -> str:
    """The end of ``text`` that fits in ``columns``."""
    return _head(text[::-1], columns)[::-1]


def _label(text: str) -> str:
    return text + " " * (LABEL - _width(text))


def _level(rms: float) -> int:
    """0 (silence) to 8, from -55 dBFS to -15 dBFS."""
    db = 20 * math.log10(max(rms, 1e-9))
    return round(min(max((db + 55) / 40, 0.0), 1.0) * (len(BARS) - 1))


class View:
    def __init__(self, injector, fps: float = 8.0):
        self.injector = injector
        self.enabled = sys.stdout.isatty()
        self._interval = 1.0 / fps
        self._lock = threading.Lock()
        # one entry per frame: (your level, Haru's level, text-stream mark)
        self._frames: deque[tuple[int, int, str]] = deque(maxlen=FRAMES)
        self._interrupted = False
        self._haru: list[tuple[str, bool]] = []  # Haru's words since your last utterance: (text, forced)
        self._partial = ""
        self._llm = ""  # waiting / streaming / ""
        self._llm_since = 0.0
        self._footer_lines = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    # ------------------------------------------------ recording (any thread)

    def frame(self, user_rms: float, haru_rms: float, kind: str, forced: bool) -> None:
        """One frame of Haru; ``kind`` is pad / eop / text."""
        mark = {"eop": "|", "pad": " "}.get(kind, "=" if forced else "-")
        with self._lock:
            if self._interrupted:
                mark, self._interrupted = "X", False
            self._frames.append((_level(user_rms), _level(haru_rms), mark))

    def haru_text(self, text: str, forced: bool) -> None:
        with self._lock:
            self._haru.append((text, forced))

    def partial(self, text: str) -> None:
        with self._lock:
            self._partial = text

    def interrupted(self) -> None:
        with self._lock:
            self._interrupted = True
            self._haru.append(("…（遮られた）", False))
        self.say(f"{DIM}[割り込み：差し込みを止めた]{RESET}")

    def utterance(self, text: str) -> None:
        """You finished speaking: Haru's words so far and yours go to the log."""
        with self._lock:
            self._partial = ""
        self._log_haru()
        self.say(f"{DIM}あなた：{text}{RESET}")

    def llm(self, state: str) -> None:
        """The external model's state: waiting / streaming / "" (idle)."""
        with self._lock:
            if state != "streaming" or self._llm != "streaming":
                self._llm_since = time.monotonic()
            self._llm = state

    def _log_haru(self) -> None:
        """Move Haru's words so far from the footer to the log."""
        with self._lock:
            haru, self._haru = self._haru, []
        if haru:
            self.say("Haru：" + "".join(f"{CYAN}{t}{RESET}" if forced else t for t, forced in haru))

    def say(self, line: str) -> None:
        """A line for the scrolling log above the footer."""
        with self._lock:
            if self.enabled:
                sys.stdout.write(self._erase() + line + "\n" + self._footer())
            else:
                sys.stdout.write(line + "\n")
            sys.stdout.flush()

    # ------------------------------------------------ drawing

    def start(self) -> None:
        if self.enabled:
            sys.stdout.write("\033[?25l")  # hide the cursor
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        self._log_haru()
        if self.enabled:
            sys.stdout.write("\033[?25h\n")
            sys.stdout.flush()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            with self._lock:
                sys.stdout.write(self._erase() + self._footer())
                sys.stdout.flush()

    def _erase(self) -> str:
        """Move back over the footer and clear it (call with the lock held)."""
        if not self._footer_lines:
            return ""
        up = f"\033[{self._footer_lines - 1}A" if self._footer_lines > 1 else ""
        return "\r" + up + "\033[J"

    def _footer(self) -> str:
        """The footer, without a final newline so the cursor stays on its last line (lock held)."""
        columns = shutil.get_terminal_size().columns - 1
        span = max(10, min(FRAMES, columns - LABEL))
        frames = list(self._frames)[-span:]
        frames = [(0, 0, " ")] * (span - len(frames)) + frames
        user = "".join(BARS[u] for u, _, _ in frames)
        haru = "".join(BARS[h] for _, h, _ in frames)
        both = "".join("=" if u >= VOICED and h >= VOICED else " " for u, h, _ in frames)
        marks = "".join(
            {"|": MAGENTA + "|", "=": CYAN + "=", "X": RED + "X"}.get(m, m) + RESET for _, _, m in frames
        )
        haru_said = "".join(text for text, _ in self._haru)
        tail = _tail(haru_said, columns - _width("Haru："))
        lines = [
            DIM + "─" * (LABEL + span - 12) + f" 直近 {span * 0.133:.0f} 秒" + RESET,
            _label("あなた") + user,
            _label("Haru") + haru,
            _label("重なり") + YELLOW + both + RESET,
            _label("文字") + marks,
            "Haru：" + tail,
            _head("認識中：" + self._partial, columns),
            _head("状態：" + self._state(), columns),
        ]
        self._footer_lines = len(lines)
        return "\n".join(lines)

    def _state(self) -> str:
        pending, forcing, waited = self.injector.status()
        if forcing:
            layer = "差し込み中"
        elif pending:
            layer = f"Haru の話し出し待ち（{waited} コマ）"
        else:
            layer = "Haru に任せている"
        if pending:
            layer += f"（残り {pending} チャンク）"
        llm = {"waiting": "最初の文字待ち", "streaming": "受信中"}.get(self._llm, "待機")
        if self._llm:
            llm += f" {time.monotonic() - self._llm_since:.1f} 秒"
        return f"{layer}｜外部モデル：{llm}"
