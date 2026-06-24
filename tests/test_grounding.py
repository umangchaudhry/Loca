"""Read-before-edit grounding: the model can't edit/overwrite a file it hasn't read
this session, so it can't blindly change a file it only imagined. Plus the planning
and verification scaffolding the system prompt is supposed to carry.
"""


def test_edit_requires_a_prior_read(make_agent, tmp_path):
    f = tmp_path / "code.py"
    f.write_text("x = 1\n")
    reg = make_agent().registry

    blocked = reg.execute("edit_file", {"path": "code.py", "old_string": "x = 1", "new_string": "x = 2"})
    assert "read" in blocked.lower() and "before editing" in blocked.lower()
    assert f.read_text() == "x = 1\n"  # untouched

    reg.execute("read_file", {"path": "code.py"})  # now grounded
    ok = reg.execute("edit_file", {"path": "code.py", "old_string": "x = 1", "new_string": "x = 2"})
    assert "Edited" in ok
    assert f.read_text() == "x = 2\n"


def test_overwrite_needs_read_but_new_files_are_fine(make_agent, tmp_path):
    reg = make_agent().registry

    # Creating a brand-new file needs no prior read.
    assert "Wrote" in reg.execute("write_file", {"path": "new.txt", "content": "hello"})
    # Overwriting an existing, unread file is blocked.
    (tmp_path / "existing.txt").write_text("old")
    blocked = reg.execute("write_file", {"path": "existing.txt", "content": "new"})
    assert "read" in blocked.lower()
    assert (tmp_path / "existing.txt").read_text() == "old"
    # The file we just wrote counts as seen, so overwriting it is allowed.
    assert "Wrote" in reg.execute("write_file", {"path": "new.txt", "content": "again"})


def test_grounding_can_be_disabled(make_agent, tmp_path):
    (tmp_path / "f.txt").write_text("a\n")
    reg = make_agent(require_read_before_edit=False).registry
    ok = reg.execute("edit_file", {"path": "f.txt", "old_string": "a", "new_string": "b"})
    assert "Edited" in ok


def test_mentioned_files_count_as_seen(make_agent, tmp_path):
    f = tmp_path / "m.py"
    f.write_text("v = 1\n")
    agent = make_agent()
    agent.note_seen_paths(["m.py"])  # what cli does for @mentions
    ok = agent.registry.execute("edit_file", {"path": "m.py", "old_string": "v = 1", "new_string": "v = 2"})
    assert "Edited" in ok


def test_system_prompt_carries_planning_and_verification(make_agent):
    sp = make_agent()._system()
    assert "update_todos" in sp  # planning / todo discipline
    assert "Verify before claiming done" in sp  # definition of done
