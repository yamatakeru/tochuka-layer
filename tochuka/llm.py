"""The external model: an OpenAI-compatible chat API, streamed (OpenCode Go, LM Studio, ...).

Runs on the shared event loop (:mod:`tochuka.aio`); cancelling the task that
reads ``stream`` stops the request at once, mid-response included.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator

import httpx

DEFAULT_BASE_URL = "https://opencode.ai/zen/go/v1"
KEY_ENV = "OPENCODE_API_KEY"

SYSTEM_PROMPT = """\
あなたは、声でリアルタイムに会話する音声キャラクター「ハル」が次に話す言葉を考える役です。
相手の発言に対して、ハルが次に話す言葉だけを出力してください。
- 話し言葉の日本語で、短く。1〜3 文、全体で 60 字程度まで。
- 句読点（、。？！）でこまめに区切る。
- 記号・絵文字・括弧・箇条書き・ト書きは使わない。
- 冒頭に「えーと」「あー」などのつなぎ言葉を入れない。つなぎはハル自身が先に言っているので、その続きとして自然につながるように話す。
- 会話の記録で、ハルの発言が途中で遮られている場合（末尾に「…（遮られた）」）、言えなかった内容を繰り返すかは文脈で判断する。
"""


class ChatModel:
    def __init__(self, model: str, base_url: str = DEFAULT_BASE_URL, persona: str = "", max_tokens: int = 400,
                 reasoning_effort: str | None = "none"):
        self.model = model
        if not base_url.startswith(("https://", "http://")):
            raise ValueError(f"base URL must be http(s): {base_url}")
        self.base_url = base_url.rstrip("/")
        self.system = SYSTEM_PROMPT + (f"\nハルの人物像：\n{persona}\n" if persona else "")
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort  # reasoning tokens count toward max_tokens
        self.key = os.environ.get(KEY_ENV, "")
        self.session_id = uuid.uuid4().hex  # OpenCode routes and caches one conversation by this
        self._client: httpx.AsyncClient | None = None  # made on the loop; keeps the connection between turns

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """Yield text deltas of the reply."""
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system}, *messages],
            "stream": True,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        headers = {"Content-Type": "application/json", "User-Agent": "tochuka-layer/0.1", "x-opencode-session": self.session_id}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=60)
        async with self._client.stream("POST", f"{self.base_url}/chat/completions", json=body,
                                       headers=headers) as response:
            if response.is_error:
                await response.aread()
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
            async for line in response.aiter_lines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    choices = json.loads(data).get("choices") or [{}]
                except json.JSONDecodeError:
                    continue
                delta = (choices[0].get("delta") or {}).get("content")
                if delta:
                    yield delta

    async def close(self) -> None:
        if self._client is not None:
            client, self._client = self._client, None
            await client.aclose()


class EchoModel:
    """Stand-in without an API: repeats the user's words, to check the wiring."""

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        said = messages[-1]["content"] if messages else ""
        yield f"なるほど、{said}、ってことだね。"

    async def close(self) -> None:
        pass
