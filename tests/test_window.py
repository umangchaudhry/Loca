"""The request window: stable across a turn, and never without the task.

Two properties are tested here.

*Stability*: the window is chosen once per turn (`start_turn`) and then held, so
every request in the turn shares a byte-identical prefix. It used to be recomputed
per request under a `context_messages` count cap, which slid the window by one
message on every step even with a nearly-empty context window — moving the prefix,
voiding llama.cpp's prompt cache, and re-processing the whole conversation each step.

*The task survives*: a turn produces two messages per tool call and may run 25 steps
(50 at max effort). The current turn's user message is pinned inside the window, and
if the history no longer holds it (mid-turn compaction can drop it) it is restated.
"""

from types import SimpleNamespace

from localagent.agent import AgentRunner, _message_chars, _window_chars
from localagent.config import ModelSpec


def _runner(agent, **kw):
    return AgentRunner(agent, tier=agent.models.default_tier(), system="SYSTEM", **kw)


def _fill(runner, pairs, chars=200):
    """Append `pairs` assistant/tool message pairs of roughly `chars` each."""
    for i in range(pairs):
        runner.messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": "grep", "arguments": "{}"}}],
        })
        runner.messages.append({
            "role": "tool", "tool_call_id": f"c{i}", "name": "grep", "content": "x" * chars,
        })


def test_pinned_user_message_survives_a_long_turn(make_agent):
    agent = make_agent()
    runner = _runner(agent)
    runner.turn_user_msg = {"role": "user", "content": "REFACTOR THE PARSER"}
    runner.messages.append(runner.turn_user_msg)
    _fill(runner, 40)  # 80 messages: well past context_messages=40

    window = runner._window()

    assert window[0]["content"] == "SYSTEM"
    assert any("REFACTOR THE PARSER" in str(m.get("content", "")) for m in window)


def test_pin_is_restated_when_the_history_no_longer_holds_it(make_agent):
    """Mid-turn compaction rewrites the conversation and can drop the message that
    started the turn. The model must still be told what it is doing."""
    agent = make_agent()
    runner = _runner(agent)
    runner.turn_user_msg = {"role": "user", "content": "FIX THE FLAKY TEST"}
    runner.messages.append(runner.turn_user_msg)
    _fill(runner, 4)
    # What compact() does: system + summary + the recent tail, pin gone.
    runner.messages = [runner.messages[0], {"role": "user", "content": "summary"}]
    runner.window_anchor = None

    window = runner._window()
    pinned = window[1]

    assert pinned["role"] == "user"
    assert "restated" in pinned["content"] and "FIX THE FLAKY TEST" in pinned["content"]
    # The original message object is untouched.
    assert runner.turn_user_msg["content"] == "FIX THE FLAKY TEST"


def test_an_oversized_turn_drops_history_rather_than_sending_it(make_agent):
    """Last resort: when the turn's own messages outgrow the budget and nothing can
    be reclaimed, history goes and the task is restated — a request the context
    window cannot hold would just fail."""
    agent = make_agent(max_context_chars=3000)
    runner = _runner(agent)
    runner.turn_user_msg = {"role": "user", "content": "BIG TASK"}
    runner.messages.append(runner.turn_user_msg)
    _fill(runner, 30, chars=1000)

    window = runner._window()

    assert _window_chars(window[1:]) <= 3000 + 1000
    assert "BIG TASK" in window[1]["content"] and "restated" in window[1]["content"]


def test_no_duplicate_pin_when_the_message_still_fits(make_agent):
    agent = make_agent()
    runner = _runner(agent)
    runner.turn_user_msg = {"role": "user", "content": "SMALL TASK"}
    runner.messages.append(runner.turn_user_msg)
    _fill(runner, 2)

    window = runner._window()

    assert sum("SMALL TASK" in str(m.get("content", "")) for m in window) == 1


def test_window_is_trimmed_by_characters(make_agent):
    agent = make_agent(max_context_chars=3000, context_messages=1000)
    runner = _runner(agent)
    _fill(runner, 30, chars=1000)  # ~30k chars of history vs a 3k budget
    runner.turn_user_msg = {"role": "user", "content": "task"}
    runner.messages.append(runner.turn_user_msg)
    runner.start_turn()

    window = runner._window()

    assert _window_chars(window[1:]) <= 3000 + 1000  # newest message may exceed alone
    assert len(window) < len(runner.messages)
    # The newest tool result is what survived.
    assert window[-1] is runner.messages[-1]


def test_a_single_oversized_message_is_still_sent(make_agent):
    agent = make_agent(max_context_chars=500, context_messages=1000)
    runner = _runner(agent)
    runner.messages.append({"role": "user", "content": "y" * 5000})

    window = runner._window()

    assert len(window) == 2 and len(window[1]["content"]) == 5000


def test_orphaned_tool_result_is_dropped_at_the_cut(make_agent):
    agent = make_agent(max_context_chars=2500, context_messages=1000)
    runner = _runner(agent)
    _fill(runner, 6, chars=1000)

    window = runner._window()

    assert window[1]["role"] != "tool"


def test_window_budget_follows_the_model_context(make_agent, tmp_path):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "m.gguf").write_bytes(b"x" * 100)
    agent = make_agent(
        models={"default": ModelSpec(gguf=str(models / "m.gguf"), ctx=10_000)},
        max_context_chars=1000,
    )
    runner = _runner(agent)

    # 10_000 tokens × ~4 chars × 0.85 ≫ the 1000-char config fallback.
    assert runner._window_budget() > 30_000


def test_image_payloads_are_counted(make_agent):
    """A base64 data URL is the biggest thing in a conversation; it used to count as 0."""
    data_url = "data:image/png;base64," + "A" * 50_000
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    }

    assert _message_chars(message) > 50_000
    assert _window_chars([message]) > 50_000


def test_context_report_sees_images(make_agent):
    agent = make_agent()
    agent.main.messages.append({
        "role": "user",
        "content": [{"type": "image_url",
                     "image_url": {"url": "data:image/png;base64," + "A" * 40_000}}],
    })

    assert agent.context_chars() > 40_000


def test_pin_carries_multimodal_content_unchanged(make_agent):
    agent = make_agent()
    runner = _runner(agent)
    parts = [{"type": "text", "text": "describe"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]
    runner.turn_user_msg = {"role": "user", "content": parts}
    runner.messages.append(runner.turn_user_msg)
    _fill(runner, 60)

    window = runner._window()

    assert window[1]["content"] == parts


class _Client:
    max_tokens = 8192

    def __init__(self):
        self.windows = []

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.windows.append(messages)
        n = len(self.windows)
        if n < 6:
            return SimpleNamespace(
                content=None, reasoning_content=None, finish_reason=None,
                tool_calls=[SimpleNamespace(
                    id=f"c{n}", type="function",
                    function=SimpleNamespace(name="grep", arguments='{"pattern": "x"}'))],
            )
        return SimpleNamespace(content="done", tool_calls=None, reasoning_content=None,
                               finish_reason=None)


def test_every_request_in_a_long_turn_states_the_task(make_agent):
    agent = make_agent(context_messages=4)  # force aggressive trimming
    client = _Client()
    agent.models._clients[agent.models.default_tier()] = client

    assert agent.run_turn("MIGRATE THE CONFIG LOADER") == "done"

    assert len(client.windows) >= 5
    for window in client.windows:
        assert any("MIGRATE THE CONFIG LOADER" in str(m.get("content", "")) for m in window)


# -- prefix stability ---------------------------------------------------------
#
# llama.cpp reuses its prompt cache only while a request's prefix is byte-identical
# to the previous one. These tests assert the property directly: within a turn, each
# request must be an EXTENSION of the one before it, never a different slice.

class _RecordingClient:
    """Answers with `steps` tool calls, recording each request window verbatim."""

    max_tokens = 8192

    def __init__(self, steps: int):
        self.steps = steps
        self.i = 0
        self.windows: list[list[str]] = []

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.windows.append([repr(m) for m in messages])
        self.i += 1
        if self.i <= self.steps:
            return SimpleNamespace(
                content=None, reasoning_content=None, finish_reason=None,
                tool_calls=[SimpleNamespace(
                    id=f"s{self.i}", type="function",
                    function=SimpleNamespace(name="grep", arguments='{"pattern": "x"}'))],
            )
        return SimpleNamespace(content="done", tool_calls=None, reasoning_content=None,
                               finish_reason=None)


def _assert_each_request_extends_the_last(windows):
    for n, (before, after) in enumerate(zip(windows, windows[1:]), start=1):
        assert after[:len(before)] == before, (
            f"request {n + 1} changed the prefix of request {n} instead of extending "
            "it — the server must re-process the whole prompt"
        )


def test_every_request_in_a_turn_extends_the_previous_prefix(make_agent):
    agent = make_agent()
    runner = agent.main
    _fill(runner, 60)  # 120 messages of history: far past the old 40-message cap
    client = _RecordingClient(steps=6)
    agent.models._clients[agent.models.default_tier()] = client

    assert agent.run_turn("KEEP THE PREFIX STABLE") == "done"

    assert len(client.windows) == 7
    _assert_each_request_extends_the_last(client.windows)


def test_a_message_cap_trims_once_at_the_turn_boundary_not_per_step(make_agent):
    """A user who sets context_messages still gets a stable prefix: the cap applies
    when the turn starts, and the window is then held for the whole turn."""
    agent = make_agent(context_messages=20)
    runner = agent.main
    _fill(runner, 40)
    client = _RecordingClient(steps=5)
    agent.models._clients[agent.models.default_tier()] = client

    agent.run_turn("TRIM ONCE")

    assert len(client.windows[0]) < len(runner.messages)  # the cap did apply
    _assert_each_request_extends_the_last(client.windows)


def test_the_window_is_not_trimmed_when_the_context_window_is_roomy(make_agent):
    """The measured bug: 77 messages inside a 245k-token context window still slid
    every step, because the trim was keyed off a message COUNT."""
    agent = make_agent(max_context_chars=200_000)
    runner = agent.main
    _fill(runner, 45)  # 90 messages, ~20k chars — trivial next to the budget
    client = _RecordingClient(steps=3)
    agent.models._clients[agent.models.default_tier()] = client

    agent.run_turn("NOTHING SHOULD BE DROPPED")

    # The first request carried the system prompt, all 90 filled messages, and the
    # new user message: nothing was dropped.
    assert len(client.windows[0]) == 1 + 90 + 1
    _assert_each_request_extends_the_last(client.windows)
