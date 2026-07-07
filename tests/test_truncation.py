"""Recovery from max_tokens truncation and server-rejected responses.

A response cut off at the token limit (finish_reason "length") is continued —
not silently truncated — and a server error with a status code (e.g. llama.cpp's
500 when a huge tool call gets cut mid-JSON) is fed back to the model so it can
retry differently, instead of killing the turn.
"""

import types

import pytest

from localagent import llm
from localagent.agent import MAX_API_RECOVERIES, MAX_CONTINUATIONS
from localagent.llm import LLMClient


# -- finish_reason propagation (LLMClient) -----------------------------------

def _sdk_result(content="ok", finish_reason="stop"):
    msg = types.SimpleNamespace(content=content, tool_calls=None)
    choice = types.SimpleNamespace(message=msg, finish_reason=finish_reason)
    return types.SimpleNamespace(choices=[choice])


def _sdk_chunk(content=None, finish_reason=None):
    delta = types.SimpleNamespace(content=content, tool_calls=None)
    choice = types.SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return types.SimpleNamespace(choices=[choice])


def _client(create):
    c = LLMClient(
        base_url="http://test", api_key="k", model="m",
        temperature=0.0, max_tokens=16, max_retries=0, retry_base_delay=0.0,
    )
    c.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    return c


def test_chat_returns_finish_reason():
    c = _client(lambda **kw: _sdk_result("hi", finish_reason="length"))
    msg = c.chat([{"role": "user", "content": "x"}])
    assert msg.content == "hi"
    assert msg.finish_reason == "length"


def test_streaming_returns_finish_reason():
    chunks = [_sdk_chunk("par"), _sdk_chunk("tial"), _sdk_chunk(finish_reason="length")]
    c = _client(lambda **kw: iter(chunks))
    msg = c.chat([{"role": "user", "content": "x"}], stream=True)
    assert msg.content == "partial"
    assert msg.finish_reason == "length"


def test_missing_finish_reason_is_none():
    # Older/odd servers may omit finish_reason entirely — must not blow up.
    msg_ns = types.SimpleNamespace(content="ok", tool_calls=None)
    resp = types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg_ns)])
    c = _client(lambda **kw: resp)
    assert c.chat([{"role": "user", "content": "x"}]).finish_reason is None


# -- agent loop: auto-continuation and API-error recovery --------------------

def _msg(content=None, tool_calls=None, finish_reason=None):
    return types.SimpleNamespace(
        content=content, tool_calls=tool_calls, finish_reason=finish_reason
    )


class FakeClient:
    """Returns scripted messages in order (repeats the last one if over-called);
    entries that are exceptions are raised instead."""

    def __init__(self, scripted):
        self.scripted = scripted
        self.calls = 0
        self.max_tokens = 8192  # mirrors LLMClient's attribute (base for effort scaling)
        self.seen_max_tokens = []

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None):
        self.seen_max_tokens.append(max_tokens)
        item = self.scripted[min(self.calls, len(self.scripted) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


def test_length_response_is_continued_and_stitched(make_agent):
    agent = make_agent()
    tier = agent.models.default_tier()
    agent.models._clients[tier] = FakeClient([
        _msg(content="first half, ", finish_reason="length"),
        _msg(content="second half.", finish_reason="stop"),
    ])

    result = agent.run_turn("write something long")

    assert result == "first half, second half."
    notes = [m for m in agent.main.messages
             if m.get("role") == "user" and "cut off by the output-token limit" in str(m.get("content"))]
    assert len(notes) == 1


def test_continuation_is_bounded(make_agent):
    agent = make_agent()
    tier = agent.models.default_tier()
    client = FakeClient([_msg(content="part.", finish_reason="length")])
    agent.models._clients[tier] = client

    result = agent.run_turn("go")

    # Initial response + MAX_CONTINUATIONS follow-ups, then it stops asking.
    assert client.calls == 1 + MAX_CONTINUATIONS
    assert result == "part." * (1 + MAX_CONTINUATIONS)


def test_max_tokens_scales_with_effort(make_agent):
    # Thinking counts against max_tokens and effort raises the thinking budget,
    # so the per-request cap must scale with effort too (½× low … 2× max).
    agent = make_agent()
    tier = agent.models.default_tier()
    client = FakeClient([_msg(content="ok")])
    agent.models._clients[tier] = client

    for effort, expected in (("low", 4096), ("medium", 8192), ("high", 12288), ("max", 16384)):
        agent.set_effort(effort)
        agent.run_turn("hi")
        assert client.seen_max_tokens[-1] == expected, effort


def test_max_tokens_clamped_to_context_window(make_agent):
    # A response that runs into the end of the context window can't be continued
    # or compacted — the cap must never exceed what actually fits.
    agent = make_agent()
    tier = agent.models.default_tier()
    agent.models.spec(tier).ctx = 8192  # small window (auto-sized tiers set this)
    client = FakeClient([_msg(content="ok")])
    agent.models._clients[tier] = client

    agent.set_effort("max")  # scaled cap would be 16384 — far beyond the window
    agent.run_turn("hi")

    sent = client.seen_max_tokens[-1]
    assert 1024 <= sent <= 8192 - 2048


class _ServerRejected(Exception):
    status_code = 500


def test_server_error_is_fed_back_and_recovered(make_agent):
    agent = make_agent()
    tier = agent.models.default_tier()
    agent.models._clients[tier] = FakeClient([
        _ServerRejected("Failed to parse tool call arguments as JSON"),
        _msg(content="recovered fine."),
    ])

    result = agent.run_turn("write a big file")

    assert result == "recovered fine."
    notes = [m for m in agent.main.messages
             if m.get("role") == "user" and "rejected by the model server" in str(m.get("content"))]
    assert len(notes) == 1
    assert "append=true" in notes[0]["content"]


def test_server_error_recovery_is_bounded(make_agent):
    agent = make_agent()
    tier = agent.models.default_tier()
    client = FakeClient([_ServerRejected("persistent failure")])
    agent.models._clients[tier] = client

    with pytest.raises(_ServerRejected):
        agent.run_turn("go")
    assert client.calls == 1 + MAX_API_RECOVERIES


def test_connection_error_still_raises_immediately(make_agent):
    # No status code => the server never answered; feeding it back can't help.
    agent = make_agent()
    tier = agent.models.default_tier()
    client = FakeClient([ConnectionError("refused")])
    agent.models._clients[tier] = client

    with pytest.raises(ConnectionError):
        agent.run_turn("go")
    assert client.calls == 1


# -- write_file append (the mechanism for chunked large writes) --------------

def test_write_file_append(make_agent, tmp_path):
    agent = make_agent()
    assert "Wrote" in agent.registry.execute(
        "write_file", {"path": "big.md", "content": "# Title\n"}
    )
    assert "Appended" in agent.registry.execute(
        "write_file", {"path": "big.md", "content": "body\n", "append": True}
    )
    assert (tmp_path / "big.md").read_text() == "# Title\nbody\n"


def test_write_file_append_to_missing_file_creates_it(make_agent, tmp_path):
    agent = make_agent()
    assert "Wrote" in agent.registry.execute(
        "write_file", {"path": "new.md", "content": "hello", "append": True}
    )
    assert (tmp_path / "new.md").read_text() == "hello"


def test_write_file_append_skips_read_first_guard(make_agent, tmp_path):
    # Appending can't clobber unseen content, so it's exempt from read-before-edit.
    (tmp_path / "existing.md").write_text("old\n")
    agent = make_agent()
    assert "Appended" in agent.registry.execute(
        "write_file", {"path": "existing.md", "content": "new\n", "append": True}
    )
    assert (tmp_path / "existing.md").read_text() == "old\nnew\n"
