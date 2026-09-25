"""The console bridge: what Loca prints must become the right events."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest
from rich.panel import Panel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from webui.bridge import EventConsole, PromptChannel, wrap_registry  # noqa: E402
from webui.events import EventBus  # noqa: E402


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


def kinds(bus: EventBus) -> list[str]:
    queue, backlog = bus.subscribe(0)
    bus.unsubscribe(queue)
    return [e["kind"] for e in backlog]


def events(bus: EventBus, kind: str) -> list[dict]:
    queue, backlog = bus.subscribe(0)
    bus.unsubscribe(queue)
    return [e for e in backlog if e["kind"] == kind]


def test_streamed_answer_and_reasoning_are_separate_channels(bus):
    console = EventConsole(bus)
    # How agent.py streams the answer …
    console.print("Hello ", end="", markup=False, highlight=False)
    console.print("world", end="", markup=False, highlight=False)
    # … and how it streams the model's thinking.
    console.print("let me check", end="", style="dim", markup=False, highlight=False)
    console.flush_text()

    # Runs of one kind merge into a single event; the switch starts a new one.
    assert [e["text"] for e in events(bus, "delta")] == ["Hello world"]
    assert [e["text"] for e in events(bus, "reason")] == ["let me check"]


def test_streamed_text_is_coalesced_rather_than_one_event_per_chunk(bus):
    """A model emits a few characters at a time. One SSE message each is
    thousands per answer, and it churns the replay history."""
    console = EventConsole(bus)
    for chunk in "the quick brown fox":
        console.print(chunk, end="", markup=False, highlight=False)
    console.flush_text()
    assert [e["text"] for e in events(bus, "delta")] == ["the quick brown fox"]


def test_alternating_channels_keep_their_order(bus):
    console = EventConsole(bus)
    console.print("think ", end="", style="dim", markup=False, highlight=False)
    console.print("answer ", end="", markup=False, highlight=False)
    console.print("think again", end="", style="dim", markup=False, highlight=False)
    console.flush_text()
    assert [(e["kind"], e["text"]) for e in
            [x for x in _backlog(bus) if x["kind"] in ("delta", "reason")]] == [
        ("reason", "think "), ("delta", "answer "), ("reason", "think again"),
    ]


def test_a_finished_line_never_overtakes_the_text_before_it(bus):
    """Anything that is not streamed text has to appear after the text that came
    before it, or a tool row lands above the sentence that introduced it."""
    console = EventConsole(bus)
    console.print("about to run ", end="", markup=False, highlight=False)
    console.print("[dim](routing → small)[/dim]")
    kinds = [e["kind"] for e in _backlog(bus)]
    assert kinds.index("delta") < kinds.index("line")


def _backlog(bus):
    queue, backlog = bus.subscribe(0)
    bus.unsubscribe(queue)
    return backlog


def test_markup_is_stripped_and_kept_as_a_tone(bus):
    console = EventConsole(bus)
    console.print("[red]Failed to start: boom[/red]")
    console.print("[dim](routing → small)[/dim]")
    console.print("[yellow]Blocked[/yellow]")

    lines = events(bus, "line")
    assert [(e["text"], e["tone"]) for e in lines] == [
        ("Failed to start: boom", "error"),
        ("(routing → small)", "muted"),
        ("Blocked", "warn"),
    ]


def test_a_highlighted_value_does_not_tone_the_whole_line(bus):
    console = EventConsole(bus)
    console.print("Effort set to [yellow]high[/yellow].")
    console.print("\n[yellow]⎿ Interrupted.[/yellow]")

    assert [e["tone"] for e in events(bus, "line")] == ["plain", "warn"]


def test_untrusted_text_never_raises_a_markup_error(bus):
    """The CLI's markup-safety rule has a counterpart here: a stray '[/INST]' in
    model output must not take the stream down."""
    console = EventConsole(bus)
    console.print("[/INST] stray close tag", markup=False)
    assert events(bus, "line")[0]["text"] == "[/INST] stray close tag"


def test_tool_lines_are_swallowed_in_favour_of_structured_events(bus):
    console = EventConsole(bus)
    console.print("[dim]→ read_file(agent.py)[/dim]")
    console.print("[dim]  [A1] → run_shell(pytest -q)[/dim]")
    assert events(bus, "line") == []


def test_result_line_is_swallowed_only_right_after_a_tool(bus):
    console = EventConsole(bus)
    console.expect_tool_result()
    console.print("[dim]  ⎿ 48 lines[/dim]")
    assert events(bus, "line") == []

    # The same glyph is used for a warning that is NOT a tool result.
    console.print("[yellow]⎿ Response still hit the token limit[/yellow]")
    assert [e["text"] for e in events(bus, "line")] == ["⎿ Response still hit the token limit"]


def test_panels_and_blank_lines(bus):
    console = EventConsole(bus)
    console.print(Panel("Loca v0.1.0"))
    console.print()
    assert events(bus, "line")[0]["tone"] == "panel"
    assert "Loca v0.1.0" in events(bus, "line")[0]["text"]
    assert kinds(bus).count("break") == 1


def test_status_and_bell_do_not_write_to_the_stream(bus):
    console = EventConsole(bus)
    with console.status("[dim]✻ Thinking…[/dim]"):
        pass
    console.bell()
    assert kinds(bus) == ["phase", "bell"]


class _Registry:
    def __init__(self):
        self.calls = []

    def execute(self, name, args):
        self.calls.append((name, args))
        return "done: " + name


class _Agent:
    def __init__(self):
        self.registry = _Registry()
        self._tls = threading.local()


def test_tool_calls_are_reported_with_arguments_and_duration(bus):
    agent = _Agent()
    seen = []
    wrap_registry(agent, bus, on_call=lambda n, a: seen.append(n))
    assert agent.registry.execute("read_file", {"path": "a.py"}) == "done: read_file"

    start = events(bus, "tool_start")[0]
    end = events(bus, "tool_end")[0]
    assert start["name"] == "read_file" and start["args"] == {"path": "a.py"}
    assert end["result"] == "done: read_file" and end["failed"] is False
    assert start["id"] == end["id"] and end["ms"] >= 0
    assert seen == ["read_file"]


def test_a_raising_tool_still_closes_its_event(bus):
    agent = _Agent()

    def boom(name, args):
        raise RuntimeError("no")

    agent.registry.execute = boom
    wrap_registry(agent, bus)
    with pytest.raises(RuntimeError):
        agent.registry.execute("run_shell", {"command": "x"})
    end = events(bus, "tool_end")[0]
    assert end["failed"] is True and "RuntimeError" in end["result"]


def test_huge_arguments_are_trimmed_before_they_reach_a_browser(bus):
    agent = _Agent()
    wrap_registry(agent, bus)
    agent.registry.execute("write_file", {"path": "x", "content": "y" * 5000})
    shown = events(bus, "tool_start")[0]["args"]["content"]
    assert len(shown) < 900 and shown.endswith("chars)")


def test_prompt_channel_blocks_until_the_browser_answers(bus):
    channel = PromptChannel(bus)
    result = {}

    def asker():
        result["value"] = channel.ask("select", "Allow?", options=["Yes", "No"], default=0)

    thread = threading.Thread(target=asker)
    thread.start()
    for _ in range(200):  # the ask is published from the other thread
        if channel.pending:
            break
        threading.Event().wait(0.01)
    prompt_id = channel.pending[0]
    assert channel.answer(prompt_id, 1)
    thread.join(timeout=3)
    assert result["value"] == 1
    assert events(bus, "prompt")[0]["options"] == ["Yes", "No"]


def test_cancelling_releases_a_waiting_ask(bus):
    channel = PromptChannel(bus)
    result = {}
    thread = threading.Thread(
        target=lambda: result.update(value=channel.ask("select", "Allow?", options=["Yes"]))
    )
    thread.start()
    for _ in range(200):
        if channel.pending:
            break
        threading.Event().wait(0.01)
    channel.cancel_all()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert result["value"] is None
