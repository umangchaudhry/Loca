"""Per-turn checkpoints and /undo.

A weaker local model gets edits wrong more often, and the only way back used to be
git — which does not help with uncommitted work, the state a session is normally in.
Every turn that touches files now snapshots what it found there first.

The properties that matter:

* a snapshot is taken BEFORE the first change to a path, once per turn, so a
  checkpoint holds the state as the turn began rather than an intermediate one;
* bytes round-trip, so binary files and odd encodings survive;
* undo is sequential — rewinding to before turn N also undoes N+1, N+2, …, because
  restoring N alone would produce a tree that never existed;
* a turn that changes nothing leaves no checkpoint to step over;
* what it does NOT cover (files written by a shell command) is stated, not implied.
"""

import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _no_tty(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))


def _reg(make_agent, **kw):
    agent = make_agent(permission_mode="auto", **kw)
    return agent, agent.registry


def _turn(agent, prompt="do the thing"):
    """Open and close a checkpoint around a block of tool calls, as run_turn does."""

    class _Turn:
        def __enter__(self):
            agent.checkpoints.begin(prompt)
            return self

        def __exit__(self, *exc):
            agent.checkpoints.finish()
            return False

    return _Turn()


# -- what each file tool records ----------------------------------------------

def test_undo_removes_a_file_the_turn_created(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    new = tmp_path / "created.py"

    with _turn(agent):
        reg.execute("write_file", {"path": str(new), "content": "print('hi')\n"})
    assert new.is_file()

    agent.undo()

    assert not new.exists()


def test_undo_restores_an_overwritten_file_exactly(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    target = tmp_path / "app.py"
    original = "def parse(x):\n    return x\n"
    target.write_text(original, encoding="utf-8")

    with _turn(agent):
        reg.execute("read_file", {"path": str(target)})
        reg.execute("write_file", {"path": str(target), "content": "ruined\n"})
    assert target.read_text() == "ruined\n"

    agent.undo()

    assert target.read_text(encoding="utf-8") == original


def test_undo_restores_an_edit(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    target = tmp_path / "store.py"
    original = 'total += it["price"] * it.get("qty", 1)\n'
    target.write_text(original, encoding="utf-8")

    with _turn(agent):
        reg.execute("read_file", {"path": str(target)})
        reg.execute("edit_file", {"path": str(target), "old_string": 'get("qty", 1)',
                                  "new_string": 'get("qty", 0)'})
    assert 'get("qty", 0)' in target.read_text()

    agent.undo()

    assert target.read_text(encoding="utf-8") == original


def test_undo_restores_an_appended_file(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    target = tmp_path / "notes.md"
    target.write_text("# Notes\n", encoding="utf-8")

    with _turn(agent):
        reg.execute("write_file", {"path": str(target), "content": "junk\n", "append": True})
    assert "junk" in target.read_text()

    agent.undo()

    assert target.read_text(encoding="utf-8") == "# Notes\n"


def test_undo_brings_back_a_deleted_file(make_agent, tmp_path, monkeypatch):
    agent, reg = _reg(make_agent)
    victim = tmp_path / "important.py"
    victim.write_text("real work\n", encoding="utf-8")
    # delete_path always prompts, in every mode; approve it.
    monkeypatch.setattr(agent.permissions, "_decide", lambda *a, **k: (True, None))

    with _turn(agent):
        reg.execute("delete_path", {"path": str(victim)})
    assert not victim.exists()

    agent.undo()

    assert victim.read_text(encoding="utf-8") == "real work\n"


def test_undo_brings_back_a_deleted_directory_tree(make_agent, tmp_path, monkeypatch):
    agent, reg = _reg(make_agent)
    tree = tmp_path / "pkg"
    (tree / "sub").mkdir(parents=True)
    (tree / "a.py").write_text("a\n", encoding="utf-8")
    (tree / "sub" / "b.py").write_text("b\n", encoding="utf-8")
    monkeypatch.setattr(agent.permissions, "_decide", lambda *a, **k: (True, None))

    with _turn(agent):
        reg.execute("delete_path", {"path": str(tree)})
    assert not tree.exists()

    agent.undo()

    assert (tree / "a.py").read_text() == "a\n"
    assert (tree / "sub" / "b.py").read_text() == "b\n"


def test_undo_reverses_a_move_at_both_ends(make_agent, tmp_path, monkeypatch):
    agent, reg = _reg(make_agent)
    src = tmp_path / "old.py"
    dst = tmp_path / "new.py"
    src.write_text("moved content\n", encoding="utf-8")
    dst.write_text("clobbered\n", encoding="utf-8")
    monkeypatch.setattr(agent.permissions, "_decide", lambda *a, **k: (True, None))

    with _turn(agent):
        reg.execute("move_path", {"src": str(src), "dst": str(dst)})
    assert not src.exists() and dst.read_text() == "moved content\n"

    agent.undo()

    assert src.read_text(encoding="utf-8") == "moved content\n"
    assert dst.read_text(encoding="utf-8") == "clobbered\n"


def test_undo_removes_a_directory_the_turn_created(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    made = tmp_path / "brand" / "new"

    with _turn(agent):
        reg.execute("make_dir", {"path": str(made)})
    assert made.is_dir()

    agent.undo()

    assert not made.exists()


def test_undo_restores_a_notebook(make_agent, tmp_path):
    import json

    agent, reg = _reg(make_agent)
    nb = tmp_path / "analysis.ipynb"
    original = {"cells": [{"cell_type": "code", "metadata": {}, "source": ["x = 1\n"],
                           "outputs": [], "execution_count": None}],
                "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    nb.write_text(json.dumps(original), encoding="utf-8")

    with _turn(agent):
        reg.execute("edit_notebook", {"path": str(nb), "cell": 0, "mode": "replace",
                                      "source": "x = 999\n"})
    assert "999" in nb.read_text()

    agent.undo()

    assert json.loads(nb.read_text())["cells"][0]["source"] == ["x = 1\n"]


def test_binary_content_round_trips(make_agent, tmp_path, monkeypatch):
    """Snapshots are byte copies, so an image or an odd encoding comes back exactly.
    (A deleted PNG is the realistic case: overwriting one is blocked by the
    read-before-edit guard long before a checkpoint matters.)"""
    agent, reg = _reg(make_agent)
    blob = tmp_path / "logo.png"
    original = bytes(range(256)) * 4
    blob.write_bytes(original)
    monkeypatch.setattr(agent.permissions, "_decide", lambda *a, **k: (True, None))

    with _turn(agent):
        reg.execute("delete_path", {"path": str(blob)})
    assert not blob.exists()

    agent.undo()

    assert blob.read_bytes() == original


# -- turn semantics ------------------------------------------------------------

def test_two_changes_to_one_file_in_a_turn_rewind_to_the_pre_turn_state(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    target = tmp_path / "a.txt"
    target.write_text("v0\n", encoding="utf-8")

    with _turn(agent):
        reg.execute("read_file", {"path": str(target)})
        reg.execute("write_file", {"path": str(target), "content": "v1\n"})
        reg.execute("write_file", {"path": str(target), "content": "v2\n"})
    assert target.read_text() == "v2\n"

    agent.undo()

    assert target.read_text(encoding="utf-8") == "v0\n"  # not v1


def test_a_turn_that_changes_nothing_leaves_no_checkpoint(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    (tmp_path / "x.py").write_text("read only\n", encoding="utf-8")

    with _turn(agent):
        reg.execute("read_file", {"path": str(tmp_path / "x.py")})
        reg.execute("grep", {"pattern": "read"})

    assert agent.checkpoints.all() == []
    assert "Nothing to undo" in agent.undo()


def test_undo_reverts_only_the_last_turn(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"

    with _turn(agent, "turn one"):
        reg.execute("write_file", {"path": str(first), "content": "one\n"})
    with _turn(agent, "turn two"):
        reg.execute("write_file", {"path": str(second), "content": "two\n"})

    agent.undo()

    assert first.read_text() == "one\n"   # earlier turn untouched
    assert not second.exists()


def test_undoing_an_earlier_turn_also_undoes_the_later_ones(make_agent, tmp_path):
    """Restoring turn 1 alone would leave turn 2's edits in place — a tree that
    never existed."""
    agent, reg = _reg(make_agent)
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"

    with _turn(agent, "turn one"):
        reg.execute("write_file", {"path": str(a), "content": "a\n"})
    with _turn(agent, "turn two"):
        reg.execute("write_file", {"path": str(b), "content": "b\n"})

    out = agent.undo(1)

    assert not a.exists() and not b.exists()
    assert "2 turn(s)" in out
    assert agent.checkpoints.all() == []


def test_a_turn_number_that_does_not_exist_is_reported(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    with _turn(agent):
        reg.execute("write_file", {"path": str(tmp_path / "f.txt"), "content": "x\n"})

    out = agent.undo(99)

    assert "No checkpoint for turn 99" in out and "Available: 1" in out


def test_only_the_configured_number_of_turns_stay_undoable(make_agent, tmp_path):
    agent, reg = _reg(make_agent, checkpoint_keep=3)

    for i in range(6):
        with _turn(agent, f"turn {i}"):
            reg.execute("write_file", {"path": str(tmp_path / f"f{i}.txt"), "content": "x\n"})

    kept = agent.checkpoints.all()
    assert len(kept) == 3
    assert [cp.turn for cp in kept] == [4, 5, 6]  # the newest three


def test_a_file_too_large_to_snapshot_is_named_not_silently_skipped(make_agent, tmp_path):
    agent, reg = _reg(make_agent, checkpoint_max_mb=0.000001)  # ~1 byte
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * 5000)

    with _turn(agent):
        reg.execute("read_file", {"path": str(big)})
        reg.execute("write_file", {"path": str(big), "content": "small\n"})

    report = agent.checkpoint_report()
    assert "not snapshotted" in report
    out = agent.undo()
    assert "Could not restore" in out and "exceeds the limit" in out
    assert big.read_text() == "small\n"  # honest: it was not put back


def test_checkpoints_can_be_turned_off(make_agent, tmp_path):
    agent, reg = _reg(make_agent, checkpoints=False)
    target = tmp_path / "a.txt"
    target.write_text("v0\n", encoding="utf-8")

    with _turn(agent):
        reg.execute("read_file", {"path": str(target)})
        reg.execute("write_file", {"path": str(target), "content": "v1\n"})

    assert agent.checkpoints.all() == []
    assert "turned off" in agent.undo()
    assert target.read_text() == "v1\n"


# -- what undo tells the model and the user ------------------------------------

def test_the_model_is_told_its_edits_are_gone(make_agent, tmp_path):
    """Leaving the conversation intact but silent would have the model building on
    edits that no longer exist."""
    agent, reg = _reg(make_agent)
    target = tmp_path / "a.txt"
    target.write_text("v0\n", encoding="utf-8")

    with _turn(agent):
        reg.execute("read_file", {"path": str(target)})
        reg.execute("write_file", {"path": str(target), "content": "v1\n"})
    agent.undo()

    last = agent.main.messages[-1]
    assert last["role"] == "user"
    assert "/undo" in last["content"] and "do not assume your edits are present" in last["content"]


def test_a_restored_file_must_be_read_again_before_editing(make_agent, tmp_path):
    """The grounding state has to go with the file: after a restore the model's
    picture of it is stale."""
    agent, reg = _reg(make_agent, require_read_before_edit=True)
    target = tmp_path / "a.py"
    target.write_text("first = 1\n", encoding="utf-8")

    with _turn(agent):
        reg.execute("read_file", {"path": str(target)})
        reg.execute("edit_file", {"path": str(target), "old_string": "first = 1",
                                  "new_string": "first = 2"})
    agent.undo()

    blocked = reg.execute("edit_file", {"path": str(target), "old_string": "first = 1",
                                        "new_string": "first = 3"})

    assert "Blocked" in blocked and "read_file" in blocked
    assert target.read_text() == "first = 1\n"


def test_undo_says_that_shell_writes_are_not_covered(make_agent, tmp_path):
    """`sed -i` and `>` go through run_shell, which is not tracked. Undo must not
    imply more coverage than it has."""
    agent, reg = _reg(make_agent)
    target = tmp_path / "shell.txt"
    target.write_text("original\n", encoding="utf-8")

    with _turn(agent):
        reg.execute("run_shell", {"command": f"echo rewritten > {target}"})
        reg.execute("write_file", {"path": str(tmp_path / "tracked.txt"), "content": "x\n"})

    out = agent.undo()

    assert "shell commands are not checkpointed" in out
    assert target.read_text() == "rewritten\n"  # unchanged by the undo


def test_the_report_lists_turns_newest_last(make_agent, tmp_path):
    agent, reg = _reg(make_agent)
    with _turn(agent, "fix the parser"):
        reg.execute("write_file", {"path": str(tmp_path / "p.py"), "content": "x\n"})
    with _turn(agent, "add a test"):
        reg.execute("write_file", {"path": str(tmp_path / "t.py"), "content": "y\n"})

    report = agent.checkpoint_report()

    assert report.index("fix the parser") < report.index("add a test")
    assert "turn 1" in report and "turn 2" in report


# -- the turn lifecycle --------------------------------------------------------

class _EditingClient:
    """Writes a file through a tool call, then answers."""

    max_tokens = 8192

    def __init__(self, path, content):
        self.path, self.content, self.i = path, content, 0

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.i += 1
        if self.i == 1:
            import json as _json

            return SimpleNamespace(
                content=None, reasoning_content=None, finish_reason=None,
                tool_calls=[SimpleNamespace(
                    id="c1", type="function",
                    function=SimpleNamespace(
                        name="write_file",
                        arguments=_json.dumps({"path": str(self.path), "content": self.content}),
                    ))],
            )
        return SimpleNamespace(content="done", tool_calls=None, reasoning_content=None,
                               finish_reason=None)


def test_run_turn_opens_and_closes_a_checkpoint(make_agent, tmp_path):
    agent = make_agent(permission_mode="auto")
    target = tmp_path / "written.py"
    agent.models._clients[agent.models.default_tier()] = _EditingClient(target, "generated\n")

    assert agent.run_turn("write the file") == "done"

    saved = agent.checkpoints.all()
    assert len(saved) == 1
    assert saved[0].prompt == "write the file"
    agent.undo()
    assert not target.exists()


def test_an_interrupted_turn_is_still_undoable(make_agent, tmp_path):
    """The turn that gets interrupted is exactly the one you want back."""
    agent = make_agent(permission_mode="auto")
    target = tmp_path / "half-done.py"

    class Interrupting(_EditingClient):
        def chat(self, messages, **kw):
            if self.i == 0:
                return super().chat(messages, **kw)
            raise KeyboardInterrupt

    agent.models._clients[agent.models.default_tier()] = Interrupting(target, "partial\n")

    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("start writing")

    assert target.is_file()
    assert len(agent.checkpoints.all()) == 1
    agent.undo()
    assert not target.exists()


def test_the_undo_message_renders_as_plain_text(make_agent, tmp_path):
    """It is printed with markup disabled, so it must carry no style tags: escaping
    a marked-up string and then printing it raw showed a literal "\\[dim]" on screen."""
    import io

    from rich.console import Console

    agent, reg = _reg(make_agent)
    with _turn(agent):
        reg.execute("write_file", {"path": str(tmp_path / "f.txt"), "content": "x\n"})

    message = agent.undo()
    console = Console(file=io.StringIO(), force_terminal=False, width=120)
    console.print(message, markup=False, highlight=False)
    shown = console.file.getvalue()

    assert "[dim]" not in shown and "\\[" not in shown
    assert "shell commands are not checkpointed" in shown


def test_the_checkpoint_report_survives_a_path_that_looks_like_markup(make_agent, tmp_path):
    """Paths and prompts are untrusted text; the report is printed WITH markup, so
    they go through display.safe (the repo-wide rule in AGENTS.md)."""
    import io

    from rich.console import Console

    agent, reg = _reg(make_agent)
    tricky = tmp_path / "note[/INST].txt"
    with _turn(agent, "handle [/INST] carefully"):
        reg.execute("write_file", {"path": str(tricky), "content": "x\n"})

    console = Console(file=io.StringIO(), force_terminal=False, width=200)
    console.print(agent.checkpoint_report())  # must not raise MarkupError
    shown = console.file.getvalue()

    assert "[/INST]" in shown
