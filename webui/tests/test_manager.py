"""The manager's rules about what may happen to the open workspace."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from localagent import session as sessions  # noqa: E402

from webui.events import EventBus  # noqa: E402
from webui.manager import Manager  # noqa: E402


class _StubSession:
    def __init__(self, workspace, busy=False, holding=None):
        self.agent = SimpleNamespace(workspace=workspace)
        self.busy = busy
        self.stopped = False
        self.holding = str(holding) if holding else ""  # the conversation it shows
        self.discarded = 0
        self.new_chats = 0

    def shutdown(self, stop_models=True):
        self.stopped = True

    def is_conversation(self, path):
        return bool(self.holding) and str(path) == self.holding

    def discard(self):
        if self.busy:
            return False
        self.discarded += 1
        self.holding = ""
        return True

    def new_chat(self):
        self.new_chats += 1
        return {"queued": self.busy}


@pytest.fixture
def store(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setenv("LOCA_SESSIONS_DIR", str(sessions_dir))
    monkeypatch.setenv("LOCA_SCRATCH_DIR", str(tmp_path / "scratch"))
    return sessions_dir


def snapshot(store, folder, workspace):
    target = store / folder
    target.mkdir(parents=True, exist_ok=True)
    (target / "latest.json").write_text(
        json.dumps({
            "workspace": str(workspace), "saved_at": "2026-09-01 00:00:00",
            "messages": [{"role": "system", "content": "s"},
                         {"role": "user", "content": "hello"}],
        }),
        encoding="utf-8",
    )


def test_forgetting_the_open_workspace_closes_it(store, tmp_path):
    """Refusing would be a dead end — it is the workspace in front of you, and
    leaving it open would let the next autosave bring it straight back."""
    folder = tmp_path / "here"
    folder.mkdir()
    snapshot(store, "p-here", folder)

    bus = EventBus()
    manager = Manager(bus)
    session = _StubSession(folder)
    manager.session = session

    result = manager.forget(path=str(folder))
    assert result["ok"] is True and result["closed"] is True
    assert session.stopped is True
    assert manager.session is None
    assert manager.view() == "home"
    assert [g["name"] for g in result["home"]["projects"]] == []


def test_a_running_turn_is_not_interrupted_by_forgetting(store, tmp_path):
    folder = tmp_path / "busy"
    folder.mkdir()
    snapshot(store, "p-busy", folder)

    manager = Manager(EventBus())
    manager.session = _StubSession(folder, busy=True)

    result = manager.forget(path=str(folder))
    assert result["ok"] is False
    assert "interrupt" in result["error"]
    assert manager.session is not None
    assert list(sessions.sessions_dir().glob("p-busy/*.json"))  # nothing deleted


def test_forgetting_another_workspace_leaves_the_session_alone(store, tmp_path):
    here = tmp_path / "here"
    there = tmp_path / "there"
    here.mkdir()
    there.mkdir()
    snapshot(store, "p-here", here)
    snapshot(store, "p-there", there)

    manager = Manager(EventBus())
    session = _StubSession(here)
    manager.session = session

    result = manager.forget(path=str(there))
    assert result["ok"] is True and result["closed"] is False
    assert manager.session is session and session.stopped is False
    assert [g["name"] for g in result["home"]["projects"]] == ["here"]


# ── deleting a conversation ────────────────────────────────────────────────
def test_deleting_the_conversation_on_screen_closes_it_too(store, tmp_path):
    """Only removing the file left the session holding the chat: the next
    autosave wrote it back, and a reload showed a conversation the sidebar said
    did not exist."""
    folder = tmp_path / "here"
    folder.mkdir()
    snapshot(store, "p-here", folder)
    saved = store / "p-here" / "latest.json"

    manager = Manager(EventBus())
    session = _StubSession(folder, holding=saved)
    manager.session = session

    result = manager.forget(conversation=str(saved))
    assert result["ok"] is True and result["closed"] is True
    assert session.discarded == 1
    assert not saved.exists()
    assert manager.session is session and session.stopped is False  # workspace stays open


def test_deleting_the_open_conversation_mid_turn_is_refused(store, tmp_path):
    folder = tmp_path / "busy"
    folder.mkdir()
    snapshot(store, "p-busy", folder)
    saved = store / "p-busy" / "latest.json"

    manager = Manager(EventBus())
    manager.session = _StubSession(folder, busy=True, holding=saved)

    result = manager.forget(conversation=str(saved))
    assert result["ok"] is False and "interrupt" in result["error"]
    assert saved.exists()  # nothing deleted either


def test_deleting_another_conversation_leaves_the_open_one_alone(store, tmp_path):
    folder = tmp_path / "here"
    folder.mkdir()
    snapshot(store, "p-here", folder)
    other = store / "p-here" / "chat-old.json"
    other.write_text(json.dumps({
        "workspace": str(folder), "saved_at": "2026-08-01 00:00:00",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "older"}],
    }), encoding="utf-8")

    manager = Manager(EventBus())
    session = _StubSession(folder, holding=store / "p-here" / "latest.json")
    manager.session = session

    result = manager.forget(conversation=str(other))
    assert result["ok"] is True and result["closed"] is False
    assert session.discarded == 0
    assert not other.exists() and (store / "p-here" / "latest.json").exists()


def test_a_new_conversation_goes_through_the_session(store, tmp_path):
    """The session archives and clears when the request actually runs, so a
    turn still in flight is kept whole; the manager only forwards."""
    folder = tmp_path / "here"
    folder.mkdir()
    manager = Manager(EventBus())
    session = _StubSession(folder, busy=True)
    manager.session = session
    result = manager.new_conversation()
    assert result == {"ok": True, "queued": True}
    assert session.new_chats == 1


# ── @mentions that name nothing ────────────────────────────────────────────
def test_mentions_that_look_like_paths_but_matched_nothing_are_reported():
    from webui.session import _unresolved_mentions

    text = 'compare @src/app.py with @"My Notes/todo.md" and @old.py, cc @alice.'
    assert _unresolved_mentions(text, {"src/app.py"}) == ["My Notes/todo.md", "old.py"]
    # a bare handle is a name, not a file; it is left alone
    assert _unresolved_mentions("ask @alice", set()) == []


# ── which model a session starts on ────────────────────────────────────────
@pytest.fixture
def two_tiers(monkeypatch):
    """A machine with a small and a large tier, without touching real config."""
    from webui import manager as manager_module

    monkeypatch.setattr(Manager, "_tiers", lambda self: ("small", "large"))
    return manager_module


def test_a_quick_chat_gets_the_small_model(store, two_tiers):
    manager = Manager(EventBus())
    assert manager.tier_for(scratch=True) == "small"


def test_opening_a_folder_gets_the_large_model(store, two_tiers):
    manager = Manager(EventBus())
    assert manager.tier_for(scratch=False) == "large"


def test_resuming_picks_up_the_model_that_conversation_used(store, tmp_path, two_tiers):
    folder = tmp_path / "proj"
    folder.mkdir()
    target = store / "p-x"
    target.mkdir(parents=True)
    saved = target / "latest.json"
    saved.write_text(json.dumps({
        "workspace": str(folder), "tier": "small",
        "messages": [{"role": "system", "content": "s"},
                     {"role": "user", "content": "hi"}],
    }), encoding="utf-8")

    manager = Manager(EventBus())
    # a folder would normally get the large model; the conversation's own wins
    assert manager.tier_for(scratch=False, resume=str(saved)) == "small"


def test_an_unknown_saved_tier_falls_back_to_the_policy(store, tmp_path, two_tiers):
    saved = store / "odd.json"
    saved.write_text(json.dumps({"workspace": "/x", "tier": "enormous"}), encoding="utf-8")
    manager = Manager(EventBus())
    assert manager.tier_for(scratch=True, resume=str(saved)) == "small"


def test_choosing_a_model_in_settings_beats_the_policy(store, two_tiers, monkeypatch):
    manager = Manager(EventBus())
    monkeypatch.setattr(
        Manager, "pending_settings",
        lambda self: {"tiers": [{"name": "small"}, {"name": "large"}]},
    )
    manager.set_pending("tier", "large")
    assert manager.tier_pinned is True
    assert manager.tier_for(scratch=True) is None  # no override: their choice stands


def test_a_command_line_model_is_already_a_choice(store, two_tiers):
    manager = Manager(EventBus(), {"default_tier": "large"})
    assert manager.tier_pinned is True
    assert manager.tier_for(scratch=True) is None
