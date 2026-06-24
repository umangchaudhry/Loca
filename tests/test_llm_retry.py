"""Retry/backoff in LLMClient: a single transient blip shouldn't end a turn,
but a bad request shouldn't be retried, and streamed output must never duplicate.

No real network or model — a fake stands in for the OpenAI client surface
(``client.chat.completions.create``).
"""

import types

import pytest

from localagent import llm
from localagent.llm import LLMClient, _is_transient


class _Transient(Exception):
    """Looks transient to the classifier via its status_code (no SDK dependency)."""

    status_code = 503


def _result(content="ok"):
    msg = types.SimpleNamespace(content=content, tool_calls=None)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def _chunk(content=None, reasoning=None):
    delta = types.SimpleNamespace(content=content, tool_calls=None)
    if reasoning is not None:
        delta.reasoning_content = reasoning
    return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=delta)])


class FakeCompletions:
    """``create`` walks a script: raise the entry if it's an Exception, else, if
    it's callable, call it (to build a fresh iterator), else return it as-is."""

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def create(self, **kwargs):
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item() if callable(item) else item


def _fake_client(script):
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions(script)))


def _client(monkeypatch, script, max_retries=2):
    monkeypatch.setattr(llm.time, "sleep", lambda *_a, **_k: None)  # no real waiting
    c = LLMClient(
        base_url="http://test", api_key="k", model="m",
        temperature=0.0, max_tokens=16,
        max_retries=max_retries, retry_base_delay=0.0,
    )
    c.client = _fake_client(script)
    return c


# -- classifier -------------------------------------------------------------

def test_is_transient_classification():
    assert _is_transient(_Transient())
    assert _is_transient(ConnectionError("reset"))
    assert _is_transient(TimeoutError("slow"))
    assert not _is_transient(ValueError("malformed request"))

    class _BadRequest(Exception):
        status_code = 400

    assert not _is_transient(_BadRequest())


# -- non-streaming ----------------------------------------------------------

def test_retries_transient_then_succeeds(monkeypatch):
    c = _client(monkeypatch, [_Transient(), _Transient(), _result("hi")], max_retries=2)
    msg = c.chat([{"role": "user", "content": "x"}], stream=False)
    assert msg.content == "hi"
    assert c.client.chat.completions.calls == 3  # two failures, then success


def test_non_transient_is_not_retried(monkeypatch):
    c = _client(monkeypatch, [ValueError("bad request")], max_retries=2)
    with pytest.raises(ValueError):
        c.chat([{"role": "user", "content": "x"}], stream=False)
    assert c.client.chat.completions.calls == 1  # surfaced immediately


def test_transient_exhausts_then_raises(monkeypatch):
    c = _client(monkeypatch, [_Transient()] * 5, max_retries=2)
    with pytest.raises(_Transient):
        c.chat([{"role": "user", "content": "x"}], stream=False)
    assert c.client.chat.completions.calls == 3  # max_retries + 1 attempts


def test_zero_retries_means_one_attempt(monkeypatch):
    c = _client(monkeypatch, [_Transient(), _result("hi")], max_retries=0)
    with pytest.raises(_Transient):
        c.chat([{"role": "user", "content": "x"}], stream=False)
    assert c.client.chat.completions.calls == 1


# -- streaming --------------------------------------------------------------

def test_streaming_retries_before_any_output(monkeypatch):
    # First stream dies on the first chunk (nothing shown yet) → safe to retry.
    def dying():
        def gen():
            raise _Transient()
            yield  # pragma: no cover - makes this a generator
        return gen()

    def good():
        return iter([_chunk(content="hel"), _chunk(content="lo")])

    c = _client(monkeypatch, [dying, good], max_retries=2)
    seen = []
    msg = c.chat([{"role": "user", "content": "x"}], stream=True,
                 on_text=lambda t, r: seen.append((t, r)))

    assert msg.content == "hello"
    assert c.client.chat.completions.calls == 2  # retried once
    assert "".join(t for t, r in seen if not r) == "hello"  # shown exactly once


def test_streaming_does_not_retry_after_emitting(monkeypatch):
    # Stream emits a token, THEN dies — retrying would duplicate output, so it must
    # re-raise instead. (Second script entry proves we don't fall through to it.)
    def partial():
        def gen():
            yield _chunk(content="par")
            raise _Transient()
        return gen()

    c = _client(monkeypatch, [partial, lambda: iter([_chunk(content="WRONG")])], max_retries=2)
    seen = []
    with pytest.raises(_Transient):
        c.chat([{"role": "user", "content": "x"}], stream=True,
               on_text=lambda t, r: seen.append((t, r)))

    assert c.client.chat.completions.calls == 1  # no retry after output began
    assert seen == [("par", False)]  # and no duplicate / second-attempt text
