"""Recent projects and the folder picker.

Past workspaces are read back out of Loca's own session store rather than kept
in a second list, so these tests pin that reading against the real snapshot
format.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from localagent import session as sessions  # noqa: E402

from webui import projects  # noqa: E402


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A private session store, so tests never see the developer's own history."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setenv("LOCA_SESSIONS_DIR", str(sessions))
    monkeypatch.setenv("LOCA_SCRATCH_DIR", str(tmp_path / "scratch"))
    return sessions


def write_snapshot(store, folder, workspace, saved_at, messages, name="latest.json"):
    target = store / folder
    target.mkdir(parents=True, exist_ok=True)
    (target / name).write_text(
        json.dumps({"workspace": str(workspace), "saved_at": saved_at, "messages": messages}),
        encoding="utf-8",
    )
    return target / name


def test_recent_projects_come_from_the_session_snapshots(store, tmp_path):
    alpha = tmp_path / "alpha"
    alpha.mkdir()
    write_snapshot(
        store, "p-aaa", alpha, "2026-09-20 10:00:00",
        [{"role": "user", "content": "fix the parser"}, {"role": "assistant", "content": "ok"}],
    )
    recents = projects.recent_projects()
    assert len(recents) == 1
    assert recents[0]["path"] == str(alpha)
    assert recents[0]["name"] == "alpha"
    assert recents[0]["preview"] == "fix the parser"
    assert recents[0]["exists"] is True


def test_a_deleted_folder_drops_out_of_the_list(store, tmp_path):
    """A folder that no longer exists cannot be opened, so listing it is clutter
    rather than history."""
    write_snapshot(store, "p-bbb", tmp_path / "gone", "2026-09-20 10:00:00", [])
    assert projects.project_tree() == []
    assert projects.project_tree(include_missing=True)[0]["exists"] is False


def test_one_entry_per_workspace_newest_wins(store, tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    old = write_snapshot(
        store, "p-ccc", folder, "2026-01-01 00:00:00",
        [{"role": "user", "content": "old question"}],
    )
    new = write_snapshot(
        store, "p-ccc", folder, "2026-09-01 00:00:00",
        [{"role": "user", "content": "new question"}], name="named.json",
    )
    import os

    os.utime(old, (1_000_000, 1_000_000))
    os.utime(new, (2_000_000, 2_000_000))

    recents = projects.recent_projects()
    assert len(recents) == 1
    assert recents[0]["preview"] == "new question"


def test_snapshots_without_a_workspace_are_skipped(store):
    (store / "junk.json").write_text('{"messages": []}', encoding="utf-8")
    (store / "broken.json").write_text("not json", encoding="utf-8")
    assert projects.recent_projects() == []


def test_browse_lists_only_directories_and_marks_repos(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / ".git").mkdir()
    (tmp_path / "node_modules").mkdir()  # noisy, always skipped
    (tmp_path / ".cache").mkdir()
    (tmp_path / "readme.md").write_text("x")

    listing = projects.browse(tmp_path)
    by_name = {d["name"]: d for d in listing["dirs"]}
    assert set(by_name) == {"src", "proj"}
    assert by_name["proj"]["git"] is True
    assert by_name["src"]["git"] is False
    assert listing["parent"] == str(tmp_path.parent)


def test_browse_falls_back_instead_of_failing(tmp_path):
    """A path that is gone (a recent project deleted since) must not 500."""
    listing = projects.browse(tmp_path / "does-not-exist")
    assert Path(listing["path"]).is_dir()


def test_scratch_dir_is_created_on_demand(store, tmp_path):
    target = tmp_path / "scratch"
    assert not target.exists()
    assert projects.scratch_dir() == target
    assert target.is_dir()


# ── slash-command catalogue ────────────────────────────────────────────────
from webui import catalog  # noqa: E402


def test_builtins_are_read_from_the_cli_help_not_a_second_list():
    names = {c["name"] for c in catalog.builtins()}
    # If the CLI adds or renames a command, the completion menu follows.
    assert {"/help", "/mode", "/effort", "/tier", "/undo", "/compact"} <= names
    assert all(c["name"].startswith("/") for c in catalog.builtins())
    assert {"/context", "/cost"} <= names  # a "/a, /b" help line yields both


def test_arguments_are_kept_without_the_helps_escaping():
    by_name = {c["name"]: c for c in catalog.builtins()}
    assert by_name["/mode"]["arg"] == "[m]"  # help writes "\\[m]" for Rich
    assert by_name["/help"]["arg"] == ""


def test_the_catalogue_works_with_no_session():
    """The home prompt completes commands before any agent exists."""
    found = catalog.catalogue()
    assert len(found) >= len(catalog.builtins())


def test_a_sessions_own_skills_and_commands_are_included():
    class _Item:
        def __init__(self, name, description):
            self.name = name
            self.description = description

    class _Manager:
        def __init__(self, items):
            self._items = items

        def all(self):
            return self._items

    found = catalog.catalogue(
        skills=_Manager([_Item("deploy", "ship it")]),
        commands=_Manager([_Item("standup", "daily note")]),
    )
    by_name = {c["name"]: c for c in found}
    assert by_name["/deploy"]["kind"] == "skill"
    assert by_name["/standup"]["kind"] == "command"


def test_a_broken_skill_layer_does_not_cost_the_prompt_its_completion():
    class _Broken:
        def all(self):
            raise RuntimeError("unreadable SKILL.md")

    assert len(catalog.catalogue(skills=_Broken(), commands=None)) >= 20


def test_project_tree_groups_conversations_under_their_workspace(store, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    write_snapshot(store, "p-aaa", repo, "2026-09-01 00:00:00",
                   [{"role": "user", "content": "first thread"}])
    write_snapshot(store, "p-aaa", repo, "2026-09-02 00:00:00",
                   [{"role": "user", "content": "second thread"}], name="named.json")
    write_snapshot(store, "p-bbb", other, "2026-08-01 00:00:00",
                   [{"role": "user", "content": "elsewhere"}])

    import os

    os.utime(store / "p-aaa" / "latest.json", (1_000_000, 1_000_000))
    os.utime(store / "p-aaa" / "named.json", (2_000_000, 2_000_000))
    os.utime(store / "p-bbb" / "latest.json", (500_000, 500_000))

    tree = projects.project_tree()
    assert [g["name"] for g in tree] == ["repo", "other"]  # newest project first
    repo_group = tree[0]
    assert [c["preview"] for c in repo_group["conversations"]] == [
        "second thread", "first thread",
    ]
    assert repo_group["preview"] == "second thread"  # the group shows its newest
    assert repo_group["conversations"][0]["autosave"] is False
    assert repo_group["conversations"][1]["name"] == "last session"


def test_recent_projects_is_the_tree_without_the_conversations(store, tmp_path):
    folder = tmp_path / "solo"
    folder.mkdir()
    write_snapshot(store, "p-ccc", folder, "2026-09-01 00:00:00",
                   [{"role": "user", "content": "hello"}])
    recents = projects.recent_projects()
    assert recents[0]["name"] == "solo"
    assert "conversations" not in recents[0]



def test_starting_a_new_conversation_keeps_the_old_one(store, tmp_path):
    """Loca autosaves one file per project, so without this the second chat in a
    folder would erase the first."""
    folder = tmp_path / "repo"
    folder.mkdir()
    autosave = sessions.project_dir(folder) / sessions.AUTOSAVE_NAME
    # A real snapshot leads with the system prompt — that is what makes
    # "one message" mean "nothing said yet".
    autosave.write_text(json.dumps({
        "workspace": str(folder), "saved_at": "2026-09-01 10:00:00",
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "the first chat"},
        ],
    }), encoding="utf-8")

    archived = projects.archive_autosave(folder)
    assert archived is not None and archived.is_file()
    assert archived.name.startswith("chat-")

    # the autosave can now be overwritten without losing anything
    autosave.write_text(json.dumps({
        "workspace": str(folder), "saved_at": "2026-09-02 10:00:00",
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "the second chat"},
        ],
    }), encoding="utf-8")

    previews = [c["preview"] for c in projects.project_tree()[0]["conversations"]]
    assert sorted(previews) == ["the first chat", "the second chat"]


def test_the_archive_and_its_autosave_are_one_conversation(store, tmp_path):
    """The same chat on disk twice must not show up in the sidebar twice."""
    folder = tmp_path / "dup"
    folder.mkdir()
    autosave = sessions.project_dir(folder) / sessions.AUTOSAVE_NAME
    autosave.write_text(json.dumps({
        "workspace": str(folder), "saved_at": "2026-09-01 10:00:00",
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "only once please"},
        ],
    }), encoding="utf-8")
    projects.archive_autosave(folder)

    conversations = projects.project_tree()[0]["conversations"]
    assert [c["preview"] for c in conversations] == ["only once please"]
    assert conversations[0]["autosave"] is True  # the live one wins


def test_archiving_skips_an_empty_or_missing_conversation(store, tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    assert projects.archive_autosave(folder) is None  # nothing saved yet
    autosave = sessions.project_dir(folder) / sessions.AUTOSAVE_NAME
    autosave.write_text(json.dumps({"workspace": str(folder), "messages": []}), encoding="utf-8")
    assert projects.archive_autosave(folder) is None
    # The system prompt alone is not a conversation either.
    autosave.write_text(json.dumps({
        "workspace": str(folder), "messages": [{"role": "system", "content": "..."}],
    }), encoding="utf-8")
    assert projects.archive_autosave(folder) is None


def test_archiving_twice_does_not_duplicate(store, tmp_path):
    folder = tmp_path / "twice"
    folder.mkdir()
    autosave = sessions.project_dir(folder) / sessions.AUTOSAVE_NAME
    autosave.write_text(json.dumps({
        "workspace": str(folder),
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "one"},
        ],
    }), encoding="utf-8")
    first = projects.archive_autosave(folder)
    second = projects.archive_autosave(folder)
    assert first == second
    assert len(list(first.parent.glob("chat-*.json"))) == 1


# ── forgetting ─────────────────────────────────────────────────────────────
def test_forgetting_a_project_removes_its_conversations_only(store, tmp_path):
    keep = tmp_path / "keep"
    drop = tmp_path / "drop"
    keep.mkdir()
    drop.mkdir()
    write_snapshot(store, "p-keep", keep, "2026-09-01 00:00:00",
                   [{"role": "user", "content": "stay"}])
    write_snapshot(store, "p-drop", drop, "2026-09-01 00:00:00",
                   [{"role": "user", "content": "go"}])
    write_snapshot(store, "p-drop", drop, "2026-09-02 00:00:00",
                   [{"role": "user", "content": "go too"}], name="named.json")

    assert projects.forget_project(drop) == 2
    assert [g["name"] for g in projects.project_tree()] == ["keep"]
    assert drop.is_dir()  # the folder itself is never touched


def test_forgetting_one_conversation_leaves_the_others(store, tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    write_snapshot(store, "p-a", folder, "2026-09-01 00:00:00",
                   [{"role": "user", "content": "first"}])
    second = write_snapshot(store, "p-a", folder, "2026-09-02 00:00:00",
                            [{"role": "user", "content": "second"}], name="two.json")

    assert projects.forget_conversation(second) is True
    previews = [c["preview"] for c in projects.project_tree()[0]["conversations"]]
    assert previews == ["first"]


def test_forgetting_a_conversation_removes_its_archived_copies_too(store, tmp_path):
    """The sidebar shows the autosave and its archive as one row. Deleting only
    the file the row named left the copy, and the conversation came back on
    the next refresh."""
    folder = tmp_path / "proj"
    folder.mkdir()
    messages = [{"role": "user", "content": "same chat"}, {"role": "assistant", "content": "yes"}]
    autosave = write_snapshot(store, "p-x", folder, "2026-09-01 10:00:00", messages)
    copy = write_snapshot(store, "p-x", folder, "2026-09-01 10:00:05", messages,
                          name="chat-20260901-100000.json")
    unrelated = write_snapshot(store, "p-x", folder, "2026-08-01 10:00:00",
                               [{"role": "user", "content": "different"}],
                               name="chat-20260801-100000.json")

    assert projects.forget_conversation(autosave) is True
    assert not autosave.exists() and not copy.exists()
    assert unrelated.exists()


def test_a_path_outside_the_session_store_is_never_deleted(store, tmp_path):
    """The path comes from a browser, so it is checked against the one directory
    this is allowed to touch."""
    outsider = tmp_path / "precious.json"
    outsider.write_text("{}", encoding="utf-8")
    assert projects.forget_conversation(outsider) is False
    assert outsider.is_file()

    escape = store / ".." / "precious.json"
    assert projects.forget_conversation(escape) is False
    assert outsider.is_file()


def test_forgetting_something_that_is_gone_is_not_an_error(store):
    assert projects.forget_conversation(store / "nope.json") is False
    assert projects.forget_project("/no/such/workspace") == 0


def test_re_opening_the_live_conversation_does_not_archive_a_copy_of_itself(store, tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    autosave = sessions.project_dir(folder) / sessions.AUTOSAVE_NAME
    payload = json.dumps({
        "workspace": str(folder), "saved_at": "2026-09-01 10:00:00",
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "same chat"},
        ],
    })
    autosave.write_text(payload, encoding="utf-8")
    twin = autosave.with_name("chat-20260901-100000.json")
    twin.write_text(payload, encoding="utf-8")

    # Clicking the conversation that is already open must not pile up copies.
    assert projects.archive_autosave(folder, skip_if_same_as=twin) is None
    assert len(list(autosave.parent.glob("chat-*.json"))) == 1



def test_copies_written_at_different_moments_are_still_one_conversation(store, tmp_path):
    """The autosave restamps `saved_at` every turn, so two files of one chat are
    only ever equal for a moment. Identity has to come from the messages."""
    folder = tmp_path / "repo"
    folder.mkdir()
    messages = [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "one conversation"},
        {"role": "assistant", "content": "ok"},
    ]
    target = sessions.project_dir(folder)
    for stamp in ("10:00:00", "10:05:00", "10:09:00"):
        (target / f"chat-{stamp.replace(':', '')}.json").write_text(
            json.dumps({"workspace": str(folder), "saved_at": f"2026-09-01 {stamp}",
                        "messages": messages}),
            encoding="utf-8",
        )
    conversations = projects.project_tree()[0]["conversations"]
    assert [c["preview"] for c in conversations] == ["one conversation"]


def test_conversations_that_differ_are_kept_apart(store, tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    target = sessions.project_dir(folder)
    for n, body in enumerate(["first thing", "second thing"]):
        (target / f"chat-{n}.json").write_text(
            json.dumps({"workspace": str(folder), "saved_at": "2026-09-01 10:00:00",
                        "messages": [{"role": "system", "content": "..."},
                                     {"role": "user", "content": body}]}),
            encoding="utf-8",
        )
    previews = {c["preview"] for c in projects.project_tree()[0]["conversations"]}
    assert previews == {"first thing", "second thing"}


# ── attaching files: the search behind @ ────────────────────────────────────
def _tree(tmp_path):
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "node_modules" / "pkg").mkdir(parents=True)
    (ws / ".git").mkdir()
    (ws / "src" / "main.py").write_text("x", encoding="utf-8")
    (ws / "domain.py").write_text("yy", encoding="utf-8")
    (ws / "README.md").write_text("r", encoding="utf-8")
    (ws / "shot.png").write_bytes(b"\x89PNG")
    (ws / "node_modules" / "pkg" / "main.py").write_text("z", encoding="utf-8")
    (ws / ".git" / "main").write_text("", encoding="utf-8")
    return ws


def test_file_search_ranks_names_over_paths_and_skips_noise(tmp_path):
    """The file you mean should come first: a name that starts with the query
    beats one that merely contains it, and dependency or VCS folders never
    appear at all."""
    ws = _tree(tmp_path)
    hits = projects.files(ws, "main")["items"]
    assert [h["path"] for h in hits] == ["src/main.py", "domain.py"]
    assert hits[0] == {"path": "src/main.py", "name": "main.py", "dir": False, "size": 1,
                       "kind": "file"}


def test_file_search_with_nothing_typed_lists_the_top_level(tmp_path):
    ws = _tree(tmp_path)
    hits = projects.files(ws, "")["items"]
    assert [h["path"] for h in hits] == ["src", "domain.py", "README.md", "shot.png"]
    assert hits[0]["dir"] is True and hits[0]["kind"] == "dir"
    assert hits[-1]["kind"] == "image"


def test_file_search_follows_a_folder(tmp_path):
    ws = _tree(tmp_path)
    assert [h["path"] for h in projects.files(ws, "src/")["items"]] == ["src/main.py"]


def test_file_search_browses_an_absolute_path(tmp_path):
    """A path typed from the root points anywhere on disk, not just inside the
    workspace; the completion narrows on what follows the last slash."""
    ws = _tree(tmp_path)
    result = projects.files(tmp_path / "elsewhere", str(ws) + "/RE")
    assert result["scope"] == "absolute"
    assert [h["path"] for h in result["items"]] == [str(ws / "README.md")]
    listing = projects.files(tmp_path / "elsewhere", str(ws) + "/")["items"]
    assert [h["name"] for h in listing] == ["src", "domain.py", "README.md", "shot.png"]


def test_file_search_strips_a_leading_at(tmp_path):
    ws = _tree(tmp_path)
    assert projects.files(ws, "@dom")["items"][0]["path"] == "domain.py"


def test_browse_lists_files_only_when_asked(tmp_path):
    ws = _tree(tmp_path)
    assert "files" not in projects.browse(ws)
    listed = projects.browse(ws, files=True)["files"]
    assert [f["name"] for f in listed] == ["domain.py", "README.md", "shot.png"]
    assert listed[2]["kind"] == "image" and listed[0]["size"] == 2
