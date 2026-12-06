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


class ChatModel:
    def __init__(self, model: str, system: str, base_url: str = DEFAULT_BASE_URL, max_tokens: int = 400,
                 reasoning_effort: str | None = "none"):
        """``system`` is the system prompt (``[external]`` in the config)."""
        self.model = model
        if not base_url.startswith(("https://", "http://")):
            raise ValueError(f"base URL must be http(s): {base_url}")
        self.base_url = base_url.rstrip("/")
        self.system = system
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
