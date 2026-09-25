"""Mid-turn steering: Ctrl-S hands a message to the turn already running."""

from types import SimpleNamespace

from localagent.tools.base import Tool


class _Client:
    """Calls a tool `steps` times, then answers. Records every window it saw."""

    max_tokens = 4096

    def __init__(self, steps=2):
        self.steps = steps
        self.i = 0
        self.windows = []

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.windows.append([dict(m) for m in messages])
        self.i += 1
        if self.i <= self.steps:
            return SimpleNamespace(
                content=None, reasoning_content=None, finish_reason=None,
                tool_calls=[SimpleNamespace(
                    id=f"c{self.i}", type="function",
                    function=SimpleNamespace(name="noop", arguments="{}"))],
            )
        return SimpleNamespace(content="done", tool_calls=None, reasoning_content=None,
                               finish_reason=None)


def _wire(agent, client):
    agent.registry.add(Tool(name="noop", description="does nothing",
                            parameters={"type": "object", "properties": {}},
                            run=lambda **kw: "ok"))
    agent.models.client = lambda tier=None: client
    agent.main.reset_system("sys")


def test_a_steer_reaches_the_running_turn_at_the_next_step(make_agent):
    agent = make_agent()
    client = _Client(steps=2)
    _wire(agent, client)

    calls = {"n": 0}
    original = agent.registry.execute

    def execute(name, args):
        calls["n"] += 1
        if calls["n"] == 1:
            agent.steer("actually, check the other file")
        return original(name, args)

    agent.registry.execute = execute
    agent.run_turn("do the thing")

    # the window for step 2 must carry the steered message
    steered = [m for m in client.windows[1] if m.get("content") == "actually, check the other file"]
    assert steered and steered[0]["role"] == "user"
    assert not any(m.get("content") == "actually, check the other file"
                   for m in client.windows[0])


def test_a_steer_sent_as_the_turn_ends_is_still_answered(make_agent):
    """Queuing would wait for the next turn; sending now must not be dropped
    just because the model happened to be writing its answer."""
    agent = make_agent()
    client = _Client(steps=0)  # answers on every call
    _wire(agent, client)

    # Sent while the model is producing its answer — there are no tool calls
    # left for it to be picked up between.
    inner = client.chat

    def chat(*args, **kwargs):
        if not client.windows:
            agent.steer("and one more thing")
        return inner(*args, **kwargs)

    client.chat = chat
    agent.run_turn("first question")

    assert len(client.windows) == 2  # it kept going instead of returning
    assert any(m.get("content") == "and one more thing" for m in client.windows[1])


def test_an_empty_steer_is_ignored(make_agent):
    agent = make_agent()
    assert agent.steer("   ") is False
    assert agent.steer("") is False
    assert agent.take_steer() == []


def test_steering_does_not_leak_into_the_next_turn(make_agent):
    agent = make_agent()
    client = _Client(steps=0)
    _wire(agent, client)
    agent.steer("only once")
    agent.run_turn("one")
    before = len(client.windows)
    agent.run_turn("two")
    later = client.windows[before]
    assert sum(1 for m in later if m.get("content") == "only once") == 1
