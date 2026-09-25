"""A conversation must survive a crash, a Ctrl-C, or just quitting.

Nothing was saved unless the user typed /save, so Ctrl-C — the reflex for "stop this" —
destroyed an entire session, and there was no `--continue`. Every turn now writes an
atomic per-project snapshot, and resume restores the state that made edits possible
(seen_files) rather than blocking every edit until each file was read again.
"""

import json
from types import SimpleNamespace

import pytest

from localagent import session as sessions


@pytest.fixture(autouse=True)
def _isolated_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCA_SESSIONS_DIR", str(tmp_path / "sessions"))


class Scripted:
    max_tokens = 8192

    def __init__(self, answer="done"):
        self.answer = answer

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        return SimpleNamespace(content=self.answer, tool_calls=None, reasoning_content=None,
                               finish_reason=None, usage=None)


def _talk(agent, text="hello"):
    agent.models._clients[agent.models.default_tier()] = Scripted()
    agent.run_turn(text)


def test_autosave_writes_a_snapshot_for_this_project(make_agent):
    agent = make_agent()
    _talk(agent, "fix the parser")

    path = sessions.autosave(agent)

    assert path is not None and path.name == sessions.AUTOSAVE_NAME
    data = json.loads(path.read_text())
    assert data["schema"] == sessions.SCHEMA
    assert any("fix the parser" in str(m.get("content")) for m in data["messages"])


def test_two_projects_do_not_share_a_snapshot(tmp_path):
    """Resuming the wrong conversation in the wrong directory is worse than not
    resuming at all."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()

    assert sessions.project_dir(tmp_path / "a") != sessions.project_dir(tmp_path / "b")
    assert sessions.project_dir(tmp_path / "a") == sessions.project_dir(tmp_path / "a")


def test_an_empty_conversation_is_not_snapshotted(make_agent):
    assert sessions.autosave(make_agent()) is None


def test_autosave_never_raises_even_when_it_cannot_write(make_agent, monkeypatch):
    agent = make_agent()
    _talk(agent)
    monkeypatch.setattr(
        sessions, "_write_atomic", lambda *a: (_ for _ in ()).throw(OSError("disk full"))
    )

    assert sessions.autosave(agent) is None  # the session survives the failed save


def test_continue_restores_the_conversation(make_agent):
    first = make_agent()
    _talk(first, "refactor the router")
    sessions.autosave(first)

    second = make_agent()
    message = sessions.load_latest(second)

    assert message and "Resumed" in message
    assert any("refactor the router" in str(m.get("content")) for m in second.messages)


def test_continue_with_no_snapshot_says_so(make_agent):
    assert sessions.load_latest(make_agent()) is None


def test_resume_restores_the_read_before_edit_state(make_agent, tmp_path):
    """Without this, every edit after a resume was blocked until the file was re-read."""
    target = tmp_path / "code.py"
    target.write_text("v = 1\n")
    first = make_agent()
    first.registry.execute("read_file", {"path": "code.py"})
    _talk(first)
    sessions.autosave(first)

    second = make_agent()
    sessions.load_latest(second)

    out = second.registry.execute(
        "edit_file", {"path": "code.py", "old_string": "v = 1", "new_string": "v = 2"}
    )
    assert "Edited" in out


def test_resume_restores_todos_and_modes(make_agent):
    first = make_agent(permission_mode="allowlist")
    first.todos = [{"content": "write the test", "status": "in_progress"}]
    first.config.effort = "high"
    _talk(first)
    name = sessions.save(first, "named-session")

    second = make_agent(permission_mode="ask")
    sessions.resume(second, name)

    assert second.todos == [{"content": "write the test", "status": "in_progress"}]
    assert second.config.effort == "high"
    assert second.permissions.mode == "allowlist"


def test_resume_refreshes_the_system_prompt_instead_of_pinning_the_saved_one(make_agent):
    """Skills, memory and the tier list may have changed since the save."""
    first = make_agent()
    _talk(first)
    first.main.messages[0] = {"role": "system", "content": "STALE SAVED PROMPT"}
    name = sessions.save(first, "stale")

    second = make_agent()
    sessions.resume(second, name)

    assert second.messages[0]["content"] != "STALE SAVED PROMPT"
    assert "Loca" in second.messages[0]["content"]


def test_resume_ignores_an_invalid_effort_instead_of_crashing_later(make_agent):
    agent = make_agent()
    _talk(agent)
    name = sessions.save(agent, "bad-effort")
    path = sessions._path(name)
    data = json.loads(path.read_text())
    data["effort"] = "turbo"  # hand-edited or from an older Loca
    path.write_text(json.dumps(data))

    fresh = make_agent()
    sessions.resume(fresh, name)

    assert fresh.config.effort in ("low", "medium", "high", "max")


def test_saving_is_atomic(make_agent):
    agent = make_agent()
    _talk(agent)

    sessions.save(agent, "atomic")

    directory = sessions.sessions_dir()
    assert not list(directory.glob("*.tmp"))  # no half-written file left behind


def test_a_resume_in_a_different_workspace_is_flagged(make_agent, tmp_path):
    first = make_agent()
    _talk(first)
    name = sessions.save(first, "elsewhere")
    path = sessions._path(name)
    data = json.loads(path.read_text())
    data["workspace"] = "/somewhere/else"
    path.write_text(json.dumps(data))

    message = sessions.resume(make_agent(), name)

    assert "/somewhere/else" in message and "you are now in" in message


def test_entries_are_newest_first_with_a_preview(make_agent):
    agent = make_agent()
    _talk(agent, "the first question")
    sessions.save(agent, "one")
    _talk(agent, "the second question")
    sessions.save(agent, "two")
    sessions.autosave(agent)

    found = sessions.entries(agent.workspace)

    assert found, "no resumable sessions listed"
    assert {"path", "name", "saved_at", "messages", "preview"} <= set(found[0])
    assert any(e["preview"].startswith("the first question") for e in found)
    assert any(e["name"] == "last session" for e in found)  # the project snapshot
    assert found == sorted(found, key=lambda e: e["mtime"], reverse=True)


def test_a_corrupt_session_file_is_skipped_not_fatal(make_agent):
    agent = make_agent()
    _talk(agent)
    sessions.save(agent, "good")
    (sessions.sessions_dir() / "broken.json").write_text("{not json")

    found = sessions.entries(agent.workspace)

    assert [e["name"] for e in found if e["name"] == "good"]
