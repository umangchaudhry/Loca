"""The standing-instruction files (Loca's AGENTS.md layers)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from webui import instructions  # noqa: E402


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(instructions, "USER_MEMORY", tmp_path / "home" / ".loca" / "AGENTS.md")
    return tmp_path


def test_a_missing_file_reads_as_empty_rather_than_failing(home, tmp_path):
    workspace = tmp_path / "proj"
    workspace.mkdir()
    layers = instructions.read_all(workspace)
    assert layers["global"]["exists"] is False and layers["global"]["text"] == ""
    assert layers["project"]["exists"] is False
    assert layers["global"]["help"] and layers["project"]["help"]


def test_there_is_no_project_layer_without_a_workspace(home):
    assert "project" not in instructions.read_all(None)


def test_writing_creates_the_file_and_its_parent(home, tmp_path):
    result = instructions.write("global", "always run pytest -q\n")
    assert result["ok"] is True
    assert Path(result["path"]).read_text(encoding="utf-8") == "always run pytest -q\n"
    assert instructions.read_all(None)["global"]["text"] == "always run pytest -q\n"


def test_the_project_layer_honours_a_renamed_memory_file(home, tmp_path):
    workspace = tmp_path / "proj"
    workspace.mkdir()
    instructions.write("project", "house style", workspace, memory_file="LOCA.md")
    assert (workspace / "LOCA.md").read_text(encoding="utf-8") == "house style"
    layers = instructions.read_all(workspace, memory_file="LOCA.md")
    assert layers["project"]["text"] == "house style"


def test_the_scope_picks_the_path_not_the_request(home, tmp_path):
    """The text comes from a browser; the path it lands in never does."""
    assert instructions.write("../../etc/passwd", "x")["ok"] is False
    assert instructions.write("project", "x", workspace=None)["ok"] is False


def test_an_oversized_file_is_refused(home):
    assert instructions.write("global", "x" * (instructions.MAX_BYTES + 1))["ok"] is False
    assert instructions.read_all(None)["global"]["exists"] is False


def test_a_half_written_file_never_replaces_a_good_one(home):
    """Saving is atomic: the next system prompt loads whatever is there."""
    instructions.write("global", "first")
    path = Path(instructions.read_all(None)["global"]["path"])
    instructions.write("global", "second")
    assert path.read_text(encoding="utf-8") == "second"
    assert not list(path.parent.glob("*.tmp"))
