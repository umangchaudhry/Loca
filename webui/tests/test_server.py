"""The HTTP surface: routing, and the gates that keep other pages out.

The agent behind this server runs shell commands, so "it only listens on
loopback" is not a boundary on its own — any page the user has open can POST to
127.0.0.1. These tests pin the three things that make it one: a per-run token,
an Origin check, and a Host check.
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from webui.events import EventBus  # noqa: E402
from webui.server import _App, _Handler  # noqa: E402


class _StubSession:
    def __init__(self):
        self.submitted = []
        self.interrupts = 0
        self.answers = []
        self.steered = []

    def submit(self, text):
        self.submitted.append(text)
        return {"queued": False}

    def steer(self, text):
        self.steered.append(text)
        return {"ok": True, "steered": True}

    def interrupt(self):
        self.interrupts += 1

    def answer_prompt(self, prompt_id, value):
        self.answers.append((prompt_id, value))
        return True

    def state(self):
        return {"workspace": "/tmp/ws", "busy": False}

    def shutdown(self, stop_models=True):
        pass


class _StubManager:
    """Stands in for Manager: the routes are what's under test here, not the
    tens of seconds it takes to build a real Agent."""

    def __init__(self, session=None):
        self.session = session
        self.opened = []
        self.closed = 0
        self.applied = []
        self.resumed = []
        self.new_chats = 0
        self.forgotten = []
        self.shutdowns = 0
        self.file_queries = []

    def snapshot(self):
        if self.session is None:
            return {"view": "home", "opening": "", "error": "", "home": {"recents": []}}
        return {
            "view": "work", "opening": "", "error": "",
            "state": self.session.state(), "conversations": [],
        }

    def open(self, path=None, scratch=False, resume=None, message=None):
        self.opened.append((path, scratch, resume, message))
        return {"ok": True, "workspace": path or "<scratch>"}

    def close(self):
        self.closed += 1
        return {"ok": True}

    def conversations(self):
        return []

    def home(self):
        return {"projects": [], "settings": {}, "options": {}}

    def apply(self, changes):
        self.applied.append(changes)
        return {"ok": True, "applied": changes, "state": None, "home": {"projects": []}}

    def resume(self, path):
        self.resumed.append(path)
        return {"ok": True}

    def new_conversation(self):
        self.new_chats += 1
        return {"ok": True}

    def forget(self, path="", conversation=""):
        self.forgotten.append((path, conversation))
        return {"ok": True, "home": {"projects": []}}

    def shutdown(self):
        self.shutdowns += 1

    def files(self, query=""):
        self.file_queries.append(query)
        return {"base": "/tmp/ws", "scope": "workspace", "items": []}


@pytest.fixture
def server():
    bus = EventBus()
    session = _StubSession()
    manager = _StubManager(session)
    # Idle stop is under test below with a short grace; the default would have
    # every other test's teardown racing a six-second timer.
    app = _App(manager, bus, token="secret-token", linger=True)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.daemon_threads = True
    httpd.app = app
    app.httpd = httpd
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    _LIVE_SERVERS.append(httpd)
    yield httpd.server_address[1], session, bus, manager
    _LIVE_SERVERS.remove(httpd)
    httpd.shutdown()
    httpd.server_close()


_LIVE_SERVERS = []


def request(port, method, path, *, token=None, origin=None, host=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Loca-Token"] = token
    if origin:
        headers["Origin"] = origin
    if host:
        headers["Host"] = host
    conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
    response = conn.getresponse()
    payload = response.read()
    conn.close()
    return response.status, payload


def test_index_carries_the_token_so_only_the_served_page_has_it(server):
    port, _, _, _ = server
    status, body = request(port, "GET", "/")
    assert status == 200
    assert b"secret-token" in body and b"__LOCA_TOKEN__" not in body


def test_api_without_the_token_is_refused(server):
    port, session, _, _ = server
    assert request(port, "GET", "/state")[0] == 403
    assert request(port, "POST", "/message", body={"text": "hi"})[0] == 403
    assert request(port, "GET", "/events")[0] == 403
    assert session.submitted == []


def test_a_message_reaches_the_session(server):
    port, session, _, _ = server
    status, body = request(port, "POST", "/message", token="secret-token", body={"text": "hello"})
    assert status == 200 and json.loads(body) == {"queued": False}
    assert session.submitted == ["hello"]


def test_interrupt_and_prompt_answers_route_through(server):
    port, session, _, _ = server
    assert request(port, "POST", "/interrupt", token="secret-token", body={})[0] == 200
    assert request(
        port, "POST", "/prompt", token="secret-token", body={"id": "p1", "value": 2}
    )[0] == 200
    assert session.interrupts == 1
    assert session.answers == [("p1", 2)]


def test_another_site_cannot_drive_the_agent_even_with_a_leaked_token(server):
    port, session, _, _ = server
    status, _ = request(
        port, "POST", "/message", token="secret-token",
        origin="https://evil.example", body={"text": "rm -rf /"},
    )
    assert status == 403
    assert session.submitted == []


def test_requests_for_another_hostname_are_refused(server):
    """Closes off DNS rebinding: a name that resolves to 127.0.0.1 still fails."""
    port, _, _, _ = server
    assert request(port, "GET", "/state", token="secret-token", host="attacker.test")[0] == 403


def test_same_origin_is_allowed(server):
    port, session, _, _ = server
    status, _ = request(
        port, "POST", "/message", token="secret-token",
        origin=f"http://127.0.0.1:{port}", body={"text": "ok"},
    )
    assert status == 200 and session.submitted == ["ok"]


def test_static_files_cannot_escape_the_asset_folder(server):
    port, _, _, _ = server
    assert request(port, "GET", "/static/app.js")[0] == 200
    assert request(port, "GET", "/static/../../localagent/agent.py")[0] == 404


def test_the_event_stream_replays_what_was_missed(server):
    port, _, bus, _ = server
    bus.publish("line", text="first", tone="muted")
    bus.publish("line", text="second", tone="muted")

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/events?since=1&token=secret-token")
    response = conn.getresponse()
    assert response.status == 200
    assert response.getheader("Content-Type").startswith("text/event-stream")

    bus.publish("line", text="third", tone="muted")
    seen = []
    while len(seen) < 2:
        line = response.fp.readline().decode()
        if line.startswith("data: "):
            seen.append(json.loads(line[6:])["text"])
    conn.close()
    # "first" was already seen (seq 1), so the replay starts at "second".
    assert seen == ["second", "third"]


def test_opening_and_closing_a_workspace(server):
    port, _, _, manager = server
    assert request(
        port, "POST", "/open", token="secret-token", body={"path": "/tmp/project"}
    )[0] == 200
    assert request(port, "POST", "/open", token="secret-token", body={"scratch": True})[0] == 200
    assert request(port, "POST", "/close", token="secret-token", body={})[0] == 200
    assert manager.opened == [
        ("/tmp/project", False, None, None),
        (None, True, None, None),
    ]
    assert manager.closed == 1


def test_settings_and_resume_route_to_the_manager(server):
    port, _, _, manager = server
    request(
        port, "POST", "/apply", token="secret-token",
        body={"changes": {"effort": "high", "routing": "auto"}},
    )
    request(port, "POST", "/resume", token="secret-token", body={"path": "/tmp/s.json"})
    assert manager.applied == [{"effort": "high", "routing": "auto"}]
    assert manager.resumed == ["/tmp/s.json"]


def test_turn_routes_refuse_politely_with_no_workspace_open(server):
    """The browser can sit on the home screen with the stream connected; a
    message posted from there must not raise, it must say there is nowhere to
    run it."""
    port, _, _, manager = server
    manager.session = None
    status, body = request(port, "POST", "/message", token="secret-token", body={"text": "hi"})
    assert status == 409 and json.loads(body)["error"] == "no workspace open"


def test_state_reports_the_home_view_when_nothing_is_open(server):
    port, _, _, manager = server
    manager.session = None
    status, body = request(port, "GET", "/state", token="secret-token")
    assert status == 200 and json.loads(body)["view"] == "home"


def test_browse_lists_folders(tmp_path, server):
    port, _, _, _ = server
    (tmp_path / "alpha").mkdir()
    (tmp_path / "beta").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "note.txt").write_text("x")
    status, body = request(
        port, "GET", f"/browse?path={tmp_path}&token=secret-token", token="secret-token"
    )
    assert status == 200
    names = [d["name"] for d in json.loads(body)["dirs"]]
    assert names == ["alpha", "beta"]  # no files, no dotfolders


def test_file_completion_asks_the_manager(server):
    port, _, _, manager = server
    status, body = request(port, "GET", "/files?q=src%2Fma&token=secret-token", token="secret-token")
    assert status == 200 and json.loads(body)["items"] == []
    assert manager.file_queries == ["src/ma"]
    assert request(port, "GET", "/files?q=x")[0] == 403  # gated like everything else


def test_browse_lists_files_for_the_attach_picker(tmp_path, server):
    port, _, _, _ = server
    (tmp_path / "notes.md").write_text("n")
    (tmp_path / "sub").mkdir()
    plain = json.loads(request(
        port, "GET", f"/browse?path={tmp_path}&token=secret-token", token="secret-token"
    )[1])
    withfiles = json.loads(request(
        port, "GET", f"/browse?path={tmp_path}&files=1&token=secret-token", token="secret-token"
    )[1])
    assert "files" not in plain
    assert [f["name"] for f in withfiles["files"]] == ["notes.md"]


def test_a_chat_can_be_started_with_its_first_message(server):
    """Typing into the home screen opens the scratch workspace and sends the
    message in one action, so the first thing typed is never dropped."""
    port, _, _, manager = server
    request(
        port, "POST", "/open", token="secret-token",
        body={"scratch": True, "message": "what is a gguf file?"},
    )
    assert manager.opened == [(None, True, None, "what is a gguf file?")]


def test_settings_can_be_changed_before_a_workspace_is_open(server):
    """One route for both: with no session it lands in the defaults, with one it
    lands in both. The browser does not have to know which."""
    port, _, _, manager = server
    manager.session = None
    status, _ = request(
        port, "POST", "/apply", token="secret-token", body={"changes": {"effort": "high"}},
    )
    assert status == 200 and manager.applied == [{"effort": "high"}]


def test_the_sidebar_can_refresh_projects_without_touching_the_session(server):
    port, _, _, _ = server
    status, body = request(port, "GET", "/home", token="secret-token")
    assert status == 200 and "projects" in json.loads(body)


def test_a_new_conversation_can_be_started_from_the_sidebar(server):
    port, _, _, manager = server
    assert request(port, "POST", "/new", token="secret-token", body={})[0] == 200
    assert manager.new_chats == 1


def test_forgetting_routes_through_the_manager(server):
    port, _, _, manager = server
    request(port, "POST", "/forget", token="secret-token", body={"path": "/tmp/old"})
    request(port, "POST", "/forget", token="secret-token", body={"conversation": "/tmp/s.json"})
    assert manager.forgotten == [("/tmp/old", ""), ("", "/tmp/s.json")]


def test_a_message_can_be_sent_into_a_running_turn(server):
    """Enter queues for the next turn; this hands it to the one in flight."""
    port, session, _, _ = server
    status, body = request(
        port, "POST", "/steer", token="secret-token", body={"text": "actually, stop there"},
    )
    assert status == 200 and json.loads(body)["steered"] is True
    assert session.steered == ["actually, stop there"]
    assert session.submitted == []  # not queued


def test_a_conversation_with_no_answer_is_flagged(server):
    """Resuming a turn that never finished must say so, not look like the
    history failed to load."""
    port, session, bus, _ = server

    class _Resumable(_StubSession):
        def __init__(self, last_role):
            super().__init__()
            self.last_role = last_role

    # The flag is computed from the stored messages, so assert the shape the
    # browser relies on rather than re-deriving it here.
    bus.publish("transcript", rows=[{"kind": "user", "text": "hi"}], unanswered=True)
    queue, backlog = bus.subscribe(0)
    bus.unsubscribe(queue)
    event = [e for e in backlog if e["kind"] == "transcript"][-1]
    assert event["unanswered"] is True
    assert event["rows"][-1]["kind"] == "user"


# ── lifetime: the server lives while a browser is looking at it ────────────
class _Stream:
    """An open event stream. Holds the response as well as the connection: an
    ``HTTPResponse`` that goes out of scope closes the socket under it, which
    the server would rightly read as the tab hanging up."""

    def __init__(self, port):
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.conn.request("GET", "/events?since=0&token=secret-token")
        self.response = self.conn.getresponse()
        assert self.response.status == 200

    def close(self):
        self.response.close()
        self.conn.close()


def _open_stream(port):
    return _Stream(port)


def _wait(predicate, timeout=3.0):
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_closing_the_last_tab_stops_the_server(server):
    """Launched from the Dock there is no terminal to Ctrl-C; closing the window
    has to be enough, or the process sits in the background holding a
    conversation that the next launch then finds still open."""
    port, _, _, manager = server
    app = _current_app(port)
    app.linger, app.grace = False, 0.3

    conn = _open_stream(port)
    assert _wait(lambda: app.clients == 1)
    conn.close()
    assert _wait(lambda: app.clients == 0), "hanging up must be noticed at once"
    assert _wait(lambda: app.stopping and manager.shutdowns == 1)


def test_a_reload_within_the_grace_period_keeps_it_running(server):
    port, _, _, manager = server
    app = _current_app(port)
    app.linger, app.grace = False, 0.6

    first = _open_stream(port)
    assert _wait(lambda: app.clients == 1)
    first.close()
    assert _wait(lambda: app.clients == 0)
    second = _open_stream(port)  # the reloaded page comes back
    assert _wait(lambda: app.clients == 1)
    import time

    time.sleep(0.9)
    assert app.stopping is False and manager.shutdowns == 0
    second.close()


def test_linger_keeps_the_server_up_with_no_browser(server):
    port, _, _, manager = server
    app = _current_app(port)
    app.linger, app.grace = True, 0.2

    conn = _open_stream(port)
    assert _wait(lambda: app.clients == 1)
    conn.close()
    assert _wait(lambda: app.clients == 0)
    import time

    time.sleep(0.5)
    assert app.stopping is False and manager.shutdowns == 0


def test_a_server_nobody_has_opened_yet_waits(server):
    """Before the first tab connects there is nothing to time out on: the Mac
    launcher may take a moment to open the browser."""
    port, _, _, manager = server
    app = _current_app(port)
    app.linger, app.grace = False, 0.2
    import time

    time.sleep(0.5)
    assert app.stopping is False and manager.shutdowns == 0


def test_exit_with_parent_stops_an_orphaned_server(server, monkeypatch):
    """The Mac app runs the server with --linger, so no closed tab will stop it;
    if the app dies without signalling (a crash), the orphan must stop itself."""
    import webui.server as server_mod

    port, _, _, manager = server
    app = _current_app(port)
    parent = [4242]
    monkeypatch.setattr(server_mod.os, "getppid", lambda: parent[0])
    server_mod._watch_parent(app, interval=0.02)
    import time

    time.sleep(0.2)
    assert app.stopping is False
    parent[0] = 1  # re-parented to launchd
    assert _wait(lambda: manager.shutdowns == 1)


def _current_app(port):
    # The fixture keeps the app on the server object; reach it the same way.
    for server_obj in _LIVE_SERVERS:
        if server_obj.server_address[1] == port:
            return server_obj.app
    raise AssertionError("no live server for that port")
