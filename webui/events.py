"""The event bus between the agent thread and connected browsers.

One process-wide bus. Producers (the agent worker, the console bridge, the status
ticker) call :meth:`EventBus.publish`; each open ``/events`` SSE stream holds one
subscriber queue. Every event carries a monotonic ``seq`` so a browser that
reloads — or reconnects after a dropped stream — replays from where it left off
instead of showing an empty transcript for a turn that is still running.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections import deque
from queue import Queue
from typing import Any, Iterator

# How many events to keep for replay. A long turn with a chatty model produces a
# few thousand text deltas; this is generous enough to survive one and small
# enough to stay well under a megabyte.
HISTORY = 4000


class EventBus:
    def __init__(self, history: int = HISTORY):
        self._lock = threading.Lock()
        self._subscribers: set[Queue] = set()
        self._history: deque[dict[str, Any]] = deque(maxlen=history)
        self._seq = itertools.count(1)

    def publish(self, kind: str, **data: Any) -> dict[str, Any]:
        event = {"seq": next(self._seq), "kind": kind, "t": time.time(), **data}
        with self._lock:
            self._history.append(event)
            subscribers = list(self._subscribers)
        for q in subscribers:
            # Never block the agent thread on a browser that stopped reading.
            try:
                q.put_nowait(event)
            except Exception:
                pass
        return event

    def subscribe(self, since: int = 0) -> tuple[Queue, list[dict[str, Any]]]:
        """A live queue plus every retained event newer than ``since``.

        Both are taken under one lock so an event published mid-subscribe lands in
        exactly one of them — a gap loses output, a duplicate renders twice."""
        q: Queue = Queue()
        with self._lock:
            backlog = [e for e in self._history if e["seq"] > since]
            self._subscribers.add(q)
        return q, backlog

    def unsubscribe(self, q: Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def stream(self, q: Queue, keepalive: float = 15.0) -> Iterator[dict[str, Any] | None]:
        """Yield events, or ``None`` every ``keepalive`` seconds so the caller can
        write an SSE comment and notice a browser that has gone away."""
        while True:
            try:
                yield q.get(timeout=keepalive)
            except Exception:
                yield None

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._history[-1]["seq"] if self._history else 0

    def clear(self) -> None:
        with self._lock:
            self._history.clear()
