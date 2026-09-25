"""Compaction must never be able to destroy the conversation.

`_summarize` used to turn *any* failure — including the cold-load of a second model
— into the plausible-looking string "(summary unavailable: …)", and `compact()` then
replaced the history with it while printing a success message. With no autosave, that
was unrecoverable data loss. It now keeps everything unless a real summary came back,
and carries the user's original request and the live checklist forward in Python
instead of trusting a small model to remember them.
"""

import io
import json
from types import SimpleNamespace

from rich.console import Console

from localagent.agent import SUMMARY_PROMPT
from localagent.config import ModelSpec


class SummaryClient:
    max_tokens = 8192

    def __init__(self, content="## Goal\nship it\n", raises=None):
        self.content = content
        self.raises = raises
        self.calls = []

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.calls.append({"messages": messages, "max_tokens": max_tokens})
        if self.raises:
            raise self.raises
        return SimpleNamespace(content=self.content, tool_calls=None, reasoning_content=None,
                              finish_reason=None)


def _history(agent, turns=10):
    for i in range(turns):
        agent.main.messages.append({"role": "user", "content": f"request {i}"})
        agent.main.messages.append({"role": "assistant", "content": f"answer {i}"})


def test_a_failing_summarizer_leaves_the_history_intact(make_agent):
    agent = make_agent()
    agent.console = Console(file=io.StringIO(), force_terminal=False)
    _history(agent)
    agent.models._clients[agent.models.default_tier()] = SummaryClient(
        raises=RuntimeError("llama-server not ready")
    )
    before = json.dumps(agent.main.messages)

    result = agent.compact()

    assert "failed" in result.lower()
    assert json.dumps(agent.main.messages) == before
    out = " ".join(agent.console.file.getvalue().split())  # console wraps at width
    assert "keeping the full history" in out
    assert "Compaction failed" in out
    assert "compacted 14 earlier messages into a summary" not in out


def test_an_empty_summary_also_leaves_the_history_intact(make_agent):
    agent = make_agent()
    agent.console = Console(file=io.StringIO(), force_terminal=False)
    _history(agent)
    # A thinking model that spent its whole budget in <think> returns no content.
    agent.models._clients[agent.models.default_tier()] = SummaryClient(content=None)
    before = len(agent.main.messages)

    agent.compact()

    assert len(agent.main.messages) == before


def test_successful_compaction_keeps_system_tail_and_the_original_request(make_agent):
    agent = make_agent(compact_keep_recent=4)
    agent.console = Console(file=io.StringIO(), force_terminal=False)
    agent.main.messages.append({"role": "user", "content": "MIGRATE THE DATABASE LAYER"})
    _history(agent, turns=8)
    agent.models._clients[agent.models.default_tier()] = SummaryClient()

    agent.compact()

    msgs = agent.main.messages
    assert msgs[0]["role"] == "system"
    note = msgs[1]
    assert note["role"] == "user"
    assert "MIGRATE THE DATABASE LAYER" in note["content"]
    assert "ground truth" in note["content"]
    assert "ship it" in note["content"]  # the model's summary is included
    assert len(msgs) == 2 + 4  # system + note + compact_keep_recent
    assert msgs[-1]["content"] == "answer 7"


def test_todos_survive_compaction(make_agent):
    agent = make_agent(compact_keep_recent=2)
    agent.console = Console(file=io.StringIO(), force_terminal=False)
    _history(agent)
    agent.todos = [
        {"content": "write the migration", "status": "completed"},
        {"content": "run it against staging", "status": "in_progress"},
    ]
    agent.models._clients[agent.models.default_tier()] = SummaryClient()

    agent.compact()

    note = agent.main.messages[1]["content"]
    assert "[x] write the migration" in note
    assert "[~] run it against staging" in note


def test_the_summarizer_sees_the_most_recent_turns(make_agent):
    """The transcript used to be head-truncated, throwing away exactly the recent
    context compaction exists to carry forward."""
    agent = make_agent(max_context_chars=4000, compact_keep_recent=0)
    agent.console = Console(file=io.StringIO(), force_terminal=False)
    for i in range(40):
        agent.main.messages.append({"role": "user", "content": f"old filler {i} " + "x" * 300})
    agent.main.messages.append({"role": "user", "content": "THE LATEST DECISION"})
    client = SummaryClient()
    agent.models._clients[agent.models.default_tier()] = client

    agent.compact()

    sent = client.calls[0]["messages"][1]["content"]
    assert "THE LATEST DECISION" in sent
    assert "middle of the conversation elided" in sent
    assert client.calls[0]["messages"][0]["content"] == SUMMARY_PROMPT
    assert client.calls[0]["max_tokens"] == 2048


def test_summarizer_prefers_a_resident_tier_over_a_cold_cheap_one(make_agent, tmp_path):
    """Summarizing on the cheap tier cold-loads a second llama-server beside the big
    one — minutes of stall and a memory overcommit on a 48GB machine."""
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "small.gguf").write_bytes(b"x" * 100)
    (models / "big.gguf").write_bytes(b"x" * 200)
    agent = make_agent(
        models={
            "small": ModelSpec(gguf=str(models / "small.gguf")),
            "large": ModelSpec(gguf=str(models / "big.gguf")),
        },
        default_tier="large",
        router_tier="small",
    )

    # Nothing loaded yet: fall back to the tier the conversation is already on.
    assert agent._summary_tier() == "large"

    agent.llama._servers["small"] = SimpleNamespace(ready=SimpleNamespace(is_set=lambda: True))
    assert agent._summary_tier() == "small"


def test_remote_tiers_are_always_eligible_to_summarize(make_agent):
    agent = make_agent(
        models={"small": ModelSpec(model="small-remote"), "large": ModelSpec(model="big-remote")},
        default_tier="large",
        router_tier="small",
    )

    assert agent._summary_tier() == "small"


def test_compaction_repairs_a_dangling_tool_call_first(make_agent):
    from tests.test_transcript import assert_transcript_valid

    agent = make_agent(compact_keep_recent=2)
    agent.console = Console(file=io.StringIO(), force_terminal=False)
    _history(agent, turns=6)
    agent.main.messages.append({
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "dangling", "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"}}],
    })
    agent.models._clients[agent.models.default_tier()] = SummaryClient()

    agent.compact()

    assert_transcript_valid(agent.main.messages)
