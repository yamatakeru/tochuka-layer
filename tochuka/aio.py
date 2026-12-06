"""The asyncio side: one event loop on its own thread, where the external APIs run.

MLX may only be called from the model's thread, so the external APIs (Soniox,
the external model) live here and never hold Haru up. Other threads hand work
over with ``call``; ``wait`` runs a coroutine here and blocks until it is done.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import threading
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

T = TypeVar("T")
STOP_SECONDS = 3.0  # what is still running gets this long to finish once cancelled


class EventLoop:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, name="asyncio", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def call(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Run ``function`` on the loop's thread soon, in the order called; safe from any thread,
        the audio callback included. Dropped once the loop has stopped."""
        with contextlib.suppress(RuntimeError):  # the loop is closed
            self.loop.call_soon_threadsafe(functools.partial(function, *args, **kwargs))

    def wait(self, coroutine: Coroutine[Any, Any, T], timeout: float) -> T:
        """Run ``coroutine`` on the loop and wait for its result; from any other thread."""
        assert threading.current_thread() is not self._thread, "would wait for itself"
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(timeout)

    def stop(self) -> None:
        """Cancel what is still running, let it finish (up to STOP_SECONDS), then end the loop."""
        if not self._thread.is_alive():
            return
        with contextlib.suppress(TimeoutError):
            self.wait(_cancel_all(), STOP_SECONDS)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join()
        self.loop.close()


async def _cancel_all() -> None:
    tasks = asyncio.all_tasks() - {asyncio.current_task()}
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
