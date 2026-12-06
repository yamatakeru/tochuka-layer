"""Inject the external model's words into Haru's text stream, chunk by chunk.

Haru is untouched: ``haru_mlx.session.sample_token`` is replaced from outside by
:meth:`Injector.sample_token`, which runs on the model thread once per frame.

The shape follows Haru's own stream (stage 1): a chunk is a few text tokens
right after an EOP, followed by PAD while the voice catches up. With chunks
waiting, the injector lets Haru choose only between PAD and EOP; once Haru has
been silent for ``max_wait_frames`` PAD frames, the layer puts in the EOP
itself, unless the user is talking (#24: waiting for Haru to choose left
silences of about 2 s, even mid-reply). On the frame after the EOP the chunk's
tokens are forced one per frame. If Haru is in the middle of a chunk of its own
words, it is allowed to finish it first (the external model takes over at the
next chunk).
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Literal

import mlx.core as mx
import numpy as np
from haru_mlx.sampling import sample_token as _haru_sample_token

PUNCTUATION = "、。！？!?…"
MAX_WAIT_FRAMES = 4  # chosen by ear among 0, 2 and 4 (#24); 0 broke the voice

Choice = Literal["free", "gated", "layer_eop", "inserted"]
"""How the token of a frame was chosen.

- ``free``: Haru chose among all tokens (no chunk waiting, Haru finishing a chunk of its own, or Haru alone).
- ``gated``: chunks were waiting, so Haru chose only between PAD and EOP.
- ``layer_eop``: Haru had stayed silent for ``max_wait_frames`` with chunks waiting, so the layer put in EOP.
- ``inserted``: a token of the external model's chunk.
"""


class Injector:
    def __init__(self, tokenizer, pad_id: int, eop_id: int, max_chunk_tokens: int = 10,
                 max_wait_frames: int = MAX_WAIT_FRAMES):
        self.tokenizer = tokenizer
        self.pad_id, self.eop_id = pad_id, eop_id
        self._silent_ids = mx.array([pad_id, eop_id], dtype=mx.int32)
        self.max_chunk_tokens = max_chunk_tokens
        self.max_wait_frames = max_wait_frames  # PAD frames before the layer's EOP, unless the user is talking
        self._lock = threading.Lock()
        self._pending: deque[list[int]] = deque()
        self._current: list[int] = []
        self._haru_mid_chunk = False
        self._waited = 0
        self.user_talking = False
        self.last_choice: Choice = "free"  # how the token of the latest frame was chosen
        self.last_waiting = 0  # chunks waiting, not yet started, just before that token was chosen

    # ------------------------------------------------ called from other threads

    def push_text(self, text: str) -> None:
        """Queue a phrase of the external model; long phrases are split into chunks."""
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        ids = list(getattr(encoded, "ids", encoded))  # tokenizers.Encoding or a list of ids
        chunks = [ids[i:i + self.max_chunk_tokens] for i in range(0, len(ids), self.max_chunk_tokens)]
        with self._lock:
            self._pending.extend(c for c in chunks if c)

    def clear(self, finish_chunk: bool = False) -> str:
        """Drop the words not yet spoken, and return them.

        ``finish_chunk``: the chunk being forced is spoken to its end (the user's utterance ended: the
        reply is out of date, but cutting a word off may break the voice); otherwise it is cut off too
        (the user interrupted).
        """
        with self._lock:
            dropped = [token for chunk in self._pending for token in chunk]
            if not finish_chunk:
                dropped = self._current + dropped
                self._current = []
            self._pending.clear()
            self._waited = 0  # or the next reply would start before Haru has had its frames
        return self.tokenizer.decode(dropped, skip_special_tokens=False) if dropped else ""

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._pending or self._current)

    def status(self) -> tuple[int, bool, int]:
        """(chunks waiting, whether a chunk is being forced, frames Haru has been waited for)."""
        with self._lock:
            return len(self._pending), bool(self._current), self._waited

    # ------------------------------------------------ model thread, once per frame

    def sample_token(self, logits, temperature=0.7, top_k=25, top_p=1.0, key=None):
        with self._lock:
            self.last_waiting = len(self._pending)
            if self._current:
                self.last_choice = "inserted"
                return _token_array(self._current.pop(0))
            if self._pending and not self._haru_mid_chunk:
                self._waited += 1
                if self._waited > self.max_wait_frames and not self.user_talking:
                    self.last_choice = "layer_eop"
                    token = self.eop_id
                else:
                    self.last_choice = "gated"
                    masked = mx.full(logits.shape, -mx.inf, dtype=logits.dtype)
                    masked[:, self._silent_ids] = logits[:, self._silent_ids]
                    token = _as_int(_haru_sample_token(masked, temperature, top_k, top_p, key))
                if token == self.eop_id:
                    self._current = self._pending.popleft()
                    self._waited = 0
                return _token_array(token)
            self.last_choice = "free"
        sampled = _haru_sample_token(logits, temperature, top_k, top_p, key)
        token = _as_int(sampled)
        self._haru_mid_chunk = token not in (self.pad_id, self.eop_id)
        return sampled


def _token_array(token: int):
    """A token id in the shape ``sample_token`` returns (``[1]``)."""
    return mx.array([token], dtype=mx.int32)


def _as_int(token) -> int:
    return int(np.array(token).reshape(-1)[0])


def split_phrases(buffer: str) -> tuple[list[str], str]:
    """Cut streamed text after each punctuation mark; returns (phrases, rest)."""
    phrases, start = [], 0
    for i, ch in enumerate(buffer):
        if ch in PUNCTUATION:
            phrase = buffer[start:i + 1].strip()
            if phrase:
                phrases.append(phrase)
            start = i + 1
    return phrases, buffer[start:]
