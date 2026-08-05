"""Cancelling an in-flight model response.

Interrupting a turn is implemented by raising KeyboardInterrupt in the worker thread,
which only takes effect at a bytecode boundary — and a thread blocked reading the model
socket has no boundary to reach until the next token arrives. On a local 30B model that
can be tens of seconds, so Esc appeared to do nothing.

Closing the HTTP response unblocks that read immediately. Streams register here while
they are being consumed, so the main thread can close them from outside.
"""

from __future__ import annotations

import threading
from typing import Any

_lock = threading.Lock()
_active: dict[int, Any] = {}  # thread ident -> the SDK's streaming response


def register(stream: Any) -> None:
    with _lock:
        _active[threading.get_ident()] = stream


def unregister() -> None:
    with _lock:
        _active.pop(threading.get_ident(), None)


def cancel_all() -> int:
    """Close every in-flight stream. Returns how many were closed."""
    with _lock:
        streams = list(_active.values())
        _active.clear()
    closed = 0
    for stream in streams:
        try:
            stream.close()
            closed += 1
        except Exception:
            pass  # already finished, or the SDK object doesn't support it
    return closed


def cancelled_here() -> bool:
    """True if this thread's stream was closed out from under it."""
    with _lock:
        return threading.get_ident() not in _active
