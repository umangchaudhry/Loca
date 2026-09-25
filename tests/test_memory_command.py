"""/memory: every layer the model follows is visible, and each is editable."""

import io
import subprocess

from rich.console import Console

from localagent import cli, memory


def _capture(monkeypatch):
    out = Console(file=io.StringIO(), force_terminal=False, width=200)
    monkeypatch.setattr(cli, "console", out)
    return out


def test_memory_shows_the_global_layer_too(make_agent, tmp_path, monkeypatch):
    """Showing only the project file hid rules the model was following anyway."""
    agent = make_agent()
    global_file = tmp_path / "global-agents.md"
    global_file.write_text("always use tabs", encoding="utf-8")
    monkeypatch.setattr(memory, "USER_MEMORY", global_file)
    (tmp_path / "AGENTS.md").write_text("project rule", encoding="utf-8")
    out = _capture(monkeypatch)

    cli._slash(agent, "/memory")

    text = out.file.getvalue()
    assert "always use tabs" in text and "project rule" in text


def test_memory_edit_opens_the_editor_and_reloads(make_agent, tmp_path, monkeypatch):
    agent = make_agent()
    _capture(monkeypatch)
    monkeypatch.setenv("EDITOR", "my-editor --wait")
    ran = []

    def fake_run(argv, check=False):
        ran.append(argv)
        (tmp_path / "AGENTS.md").write_text("new rule from the editor", encoding="utf-8")

    monkeypatch.setattr(subprocess, "run", fake_run)

    cli._slash(agent, "/memory edit")

    assert ran == [["my-editor", "--wait", str(tmp_path / "AGENTS.md")]]
    assert "new rule from the editor" in agent.main.messages[0]["content"]


def test_memory_edit_global_targets_the_user_file(make_agent, tmp_path, monkeypatch):
    agent = make_agent()
    _capture(monkeypatch)
    monkeypatch.setenv("VISUAL", "ed")
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check=False: ran.append(argv))

    cli._slash(agent, "/memory edit global")

    assert ran == [["ed", str(memory.USER_MEMORY)]]
