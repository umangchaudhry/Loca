"""Files must not be silently corrupted, and "I read this file" must stay true.

Three ways the old code lied to itself:
* `write_file(append=true)` re-read the whole file as text with errors="replace" and
  rewrote it — so appending to a file with any non-UTF-8 byte or CRLF line endings
  quietly rewrote content it was only supposed to grow past.
* `read_file(start_line=999)` answered "(file is empty)" and marked the file fully
  read, which then authorized overwriting content never shown.
* "seen" was permanent: a file the user edited in their editor mid-session still
  counted as read, so an overwrite clobbered their work from a stale picture.
"""

from localagent.mentions import build_turn_content


def test_append_preserves_bytes_it_did_not_write(make_agent, tmp_path):
    f = tmp_path / "log.txt"
    original = b"line1\r\n\xe9\r\n"  # CRLF endings and a latin-1 byte
    f.write_bytes(original)
    reg = make_agent().registry

    out = reg.execute("write_file", {"path": "log.txt", "content": "line2\n", "append": True})

    assert "Appended" in out
    assert f.read_bytes() == original + b"line2\n"


def test_append_refuses_a_binary_target(make_agent, tmp_path):
    f = tmp_path / "blob.bin"
    f.write_bytes(b"\x00\x01\x02binary")
    reg = make_agent().registry

    out = reg.execute("write_file", {"path": "blob.bin", "content": "text", "append": True})

    assert "binary" in out.lower()
    assert f.read_bytes() == b"\x00\x01\x02binary"


def test_appending_does_not_license_a_later_overwrite(make_agent, tmp_path):
    """The model never saw the head of the file, so it may not replace the whole thing."""
    f = tmp_path / "notes.md"
    f.write_text("existing content\n")
    reg = make_agent().registry

    reg.execute("write_file", {"path": "notes.md", "content": "appended\n", "append": True})
    blocked = reg.execute("write_file", {"path": "notes.md", "content": "REPLACED"})

    assert "Blocked" in blocked and "only saw part of" in blocked
    assert "existing content" in f.read_text()


def test_read_past_the_end_is_an_error_not_an_empty_file(make_agent, tmp_path):
    f = tmp_path / "code.py"
    f.write_text("a = 1\nb = 2\n")
    reg = make_agent().registry

    out = reg.execute("read_file", {"path": "code.py", "start_line": 999})

    assert "past the end" in out and "2 lines" in out
    assert "(file is empty)" not in out
    # And it did not count as having read the file.
    blocked = reg.execute("write_file", {"path": "code.py", "content": "wiped"})
    assert "Blocked" in blocked
    assert f.read_text() == "a = 1\nb = 2\n"


def test_partial_read_allows_precise_edits_but_not_overwrites(make_agent, tmp_path):
    f = tmp_path / "big.py"
    f.write_text("\n".join(f"line{i}" for i in range(1, 51)) + "\n")
    reg = make_agent().registry

    out = reg.execute("read_file", {"path": "big.py", "start_line": 10, "end_line": 12})
    assert "showed lines 10-12 of 50" in out

    # An exact-string edit is still grounded in the real bytes.
    assert "Edited" in reg.execute(
        "edit_file", {"path": "big.py", "old_string": "line11", "new_string": "LINE11"}
    )
    # Replacing the whole file is not.
    assert "Blocked" in reg.execute("write_file", {"path": "big.py", "content": "tiny"})


def test_a_file_changed_on_disk_must_be_re_read(make_agent, tmp_path):
    f = tmp_path / "shared.py"
    f.write_text("v = 1\n")
    reg = make_agent().registry
    reg.execute("read_file", {"path": "shared.py"})

    # The user edits it in their editor while the agent is thinking.
    import os
    import time

    f.write_text("v = 2  # edited by the user\n")
    os.utime(f, (time.time() + 1, time.time() + 1))

    blocked = reg.execute("write_file", {"path": "shared.py", "content": "v = 99\n"})
    assert "changed on disk" in blocked
    assert "edited by the user" in f.read_text()

    reg.execute("read_file", {"path": "shared.py"})  # re-read: now grounded again
    assert "Wrote" in reg.execute("write_file", {"path": "shared.py", "content": "v = 99\n"})


def test_clear_forgets_which_files_were_read(make_agent, tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("content\n")
    agent = make_agent()
    agent.registry.execute("read_file", {"path": "x.txt"})

    agent.clear()

    blocked = agent.registry.execute("write_file", {"path": "x.txt", "content": "new"})
    assert "Blocked" in blocked


# --- @mentions ---------------------------------------------------------------

def test_a_truncated_mention_says_so_and_counts_as_partial(make_agent, tmp_path):
    big = tmp_path / "huge.txt"
    big.write_text("x" * 30_000)
    agent = make_agent()

    content, attached = build_turn_content("look at @huge.txt", tmp_path)

    assert "truncated" in content and "read_file with start_line" in content
    assert [a.partial for a in attached] == [True]

    agent.note_seen_paths(attached)
    blocked = agent.registry.execute("write_file", {"path": "huge.txt", "content": "tiny"})
    assert "Blocked" in blocked and "only saw part of" in blocked


def test_a_whole_mentioned_file_is_fully_seen(make_agent, tmp_path):
    small = tmp_path / "small.py"
    small.write_text("v = 1\n")
    agent = make_agent()

    _, attached = build_turn_content("check @small.py", tmp_path)

    assert [a.partial for a in attached] == [False]
    agent.note_seen_paths(attached)
    assert "Wrote" in agent.registry.execute(
        "write_file", {"path": "small.py", "content": "v = 2\n"}
    )


def test_binary_mentions_are_described_not_inlined(tmp_path):
    blob = tmp_path / "image.dat"
    blob.write_bytes(b"\x00\xff" * 5000)

    content, attached = build_turn_content("what is @image.dat", tmp_path)

    assert "binary file" in content
    assert "�" not in content  # no mojibake dumped into the prompt
    assert attached[0].partial is True


def test_note_seen_paths_still_accepts_plain_strings(make_agent, tmp_path):
    """Back-compat: the guard is also fed bare path strings."""
    f = tmp_path / "m.py"
    f.write_text("v = 1\n")
    agent = make_agent()

    agent.note_seen_paths(["m.py"])

    assert "Edited" in agent.registry.execute(
        "edit_file", {"path": "m.py", "old_string": "v = 1", "new_string": "v = 2"}
    )
