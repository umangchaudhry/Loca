import localagent.memory as memory
from localagent.memory import load_memory


def test_hierarchy_and_import(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "USER_MEMORY", tmp_path / "no-user-memory.md")
    proj = tmp_path / "proj"
    proj.mkdir()
    (tmp_path / "AGENTS.md").write_text("parent notes")
    (proj / "AGENTS.md").write_text("proj notes\n@sub.md")
    (proj / "sub.md").write_text("imported bit")

    out = load_memory(proj, "AGENTS.md")
    assert "parent notes" in out
    assert "proj notes" in out
    assert "imported bit" in out  # @import inlined
    # root -> workspace order: ancestor (parent) appears before the project's own
    assert out.index("parent notes") < out.index("proj notes")


def test_import_cycle_terminates(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "USER_MEMORY", tmp_path / "no-user-memory.md")
    (tmp_path / "AGENTS.md").write_text("@a.md")
    (tmp_path / "a.md").write_text("AA\n@b.md")
    (tmp_path / "b.md").write_text("BB\n@a.md")  # cycles back to a.md

    out = load_memory(tmp_path, "AGENTS.md")  # must not loop forever
    assert "AA" in out and "BB" in out
