"""Slash commands the browser session handles itself rather than passing to the CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from localagent import repl  # noqa: E402

from webui.events import EventBus  # noqa: E402
from webui.session import UiSession  # noqa: E402


@pytest.fixture
def store(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setenv("LOCA_SESSIONS_DIR", str(sessions_dir))
    return sessions_dir


def _fake(workspace):
    fake = SimpleNamespace(
        bus=EventBus(), console=None, agent=SimpleNamespace(workspace=workspace), resumed=[]
    )
    fake.resume = lambda path: fake.resumed.append(path)
    return fake


def _lines(bus):
    queue, backlog = bus.subscribe(0)
    bus.unsubscribe(queue)
    return [e["text"] for e in backlog if e["kind"] == "line"]


def test_resume_by_name_redraws_through_the_session(store, tmp_path):
    """The CLI handler swapped the history in place: the page kept the old rows and
    the next autosave went to the wrong file."""
    (store / "notes.json").write_text(json.dumps({"messages": []}), encoding="utf-8")
    fake = _fake(tmp_path)

    UiSession._resume_command(fake, ["notes"])

    assert fake.resumed == [str(store / "notes.json")]


def test_resume_of_a_missing_name_says_so(store, tmp_path):
    fake = _fake(tmp_path)

    UiSession._resume_command(fake, ["nope"])

    assert fake.resumed == [] and "no saved session named 'nope'" in _lines(fake.bus)[0]


def test_resume_without_a_name_offers_the_picker(store, tmp_path, monkeypatch):
    folder = tmp_path / "proj"
    folder.mkdir()
    saved = store / "chat.json"
    saved.write_text(json.dumps({
        "workspace": str(folder), "saved_at": "2026-09-01 00:00:00",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}],
    }), encoding="utf-8")
    offered = {}

    def pick(console, title, options, default=0):
        offered["options"] = options
        return 0

    monkeypatch.setattr(repl, "select", pick)
    fake = _fake(folder)

    UiSession._resume_command(fake, [])

    assert offered["options"] and fake.resumed == [str(saved)]


def test_mcp_prompts_are_completed_like_in_the_terminal():
    from webui import catalog

    mcp = SimpleNamespace(
        prompt_names=lambda: ["review", "help"],
        prompt_arguments=lambda name: ["file"] if name == "review" else [],
    )

    found = {e["name"]: e for e in catalog.catalogue(skills=None, commands=[], mcp=mcp)}

    assert found["/review"]["kind"] == "mcp" and found["/review"]["arg"] == "[file]"
    assert found["/help"]["kind"] == "builtin"  # a built-in keeps its name
