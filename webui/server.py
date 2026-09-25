"""A local HTTP server for the Loca web UI.

Standard library only — no FastAPI, no websockets, no npm. Server-to-browser is
one Server-Sent Events stream; browser-to-server is a handful of JSON POSTs.
That keeps the UI as installable as the CLI: if ``loca`` runs, this runs.

Binding to loopback is not on its own enough of a boundary for a process that
runs shell commands, because any page in the browser can POST to
``127.0.0.1``. So every request carries a per-run token that only the page this
server served ever learns, cross-origin requests are refused, and the ``Host``
header is checked to close off DNS rebinding.

The server lives as long as a browser is looking at it. Launched from the Dock
there is no terminal to Ctrl-C, so once the last tab closes and nothing
reconnects within a few seconds it stops itself — models and all — rather than
sit in the background holding a conversation the next launch will find still
open.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import secrets
import signal
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import projects
from .events import EventBus
from .manager import Manager

STATIC = Path(__file__).resolve().parent / "static"
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}

# How long the last browser may be gone before the server stops. A reload
# reconnects within a second; this leaves room for a slow one, and for closing
# a tab by mistake, without leaving an orphaned process for long.
IDLE_GRACE = 6.0

# Put on a stream's queue when its browser hangs up.
_GONE = object()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "loca-ui"

    # -- plumbing --------------------------------------------------------
    def log_message(self, *args: Any) -> None:
        pass  # the UI shows the transcript; request logs are noise

    @property
    def app(self) -> "_App":
        return self.server.app  # type: ignore[attr-defined]

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ALLOWED_HOSTS or host == ""

    def _origin_ok(self) -> bool:
        """Refuse a request another site made on the user's behalf."""
        origin = self.headers.get("Origin")
        if not origin:
            return True  # same-origin fetches and address-bar loads send none
        try:
            host = origin.split("//", 1)[1].rsplit(":", 1)[0]
        except IndexError:
            return False
        return host in ALLOWED_HOSTS

    def _token_ok(self) -> bool:
        supplied = self.headers.get("X-Loca-Token") or self._query().get("token", "")
        return secrets.compare_digest(str(supplied), self.app.token)

    def _query(self) -> dict[str, str]:
        if "?" not in self.path:
            return {}
        from urllib.parse import parse_qs

        raw = parse_qs(self.path.split("?", 1)[1])
        return {k: v[0] for k, v in raw.items()}

    def _route(self) -> str:
        return self.path.split("?", 1)[0]

    def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # The page loads nothing from anywhere else; say so, so a stray absolute
        # URL in the UI can never phone home with the transcript.
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'",
        )
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, payload: Any, code: int = 200) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8")) or {}
        except Exception:
            return {}

    # -- routes ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        if not self._host_ok():
            self._json({"error": "bad host"}, 403)
            return
        route = self._route()
        if route in ("/", "/index.html"):
            self._serve_index()
        elif route.startswith("/static/"):
            self._serve_static(route[len("/static/") :])
        elif route == "/events":
            self._serve_events()
        elif route in ("/state", "/browse", "/conversations", "/home",
                       "/instructions", "/models", "/files"):
            if not (self._token_ok() and self._origin_ok()):
                self._json({"error": "forbidden"}, 403)
                return
            manager = self.app.manager
            if route == "/state":
                self._json({**manager.snapshot(), "seq": self.app.bus.last_seq})
            elif route == "/home":
                # The sidebar refreshes its project list without disturbing the
                # session, so it asks for just this.
                self._json(manager.home())
            elif route == "/models":
                self._json(manager.models())
            elif route == "/instructions":
                self._json({"layers": manager.instructions()})
            elif route == "/browse":
                query = self._query()
                self._json(projects.browse(
                    query.get("path") or None, files=query.get("files") == "1"
                ))
            elif route == "/files":
                self._json(manager.files(self._query().get("q", "")))
            else:
                self._json({"conversations": manager.conversations()})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if not self._host_ok() or not self._origin_ok() or not self._token_ok():
            self._json({"error": "forbidden"}, 403)
            return
        route = self._route()
        body = self._body()
        manager = self.app.manager

        if route == "/open":
            self._json(manager.open(
                path=body.get("path"),
                scratch=bool(body.get("scratch")),
                resume=body.get("resume"),
                message=body.get("message"),
            ))
            return
        if route == "/close":
            self._json(manager.close())
            return
        if route == "/forget":
            self._json(manager.forget(
                path=str(body.get("path") or ""),
                conversation=str(body.get("conversation") or ""),
            ))
            return
        if route in ("/model-search", "/model-download", "/model-cancel",
                     "/model-assign", "/model-remove"):
            if route == "/model-search":
                self._json(manager.search_models(str(body.get("repo", ""))))
            elif route == "/model-download":
                self._json(manager.download_model(
                    str(body.get("repo", "")), str(body.get("file", "") or "")
                ))
            elif route == "/model-cancel":
                self._json(manager.cancel_download())
            elif route == "/model-remove":
                self._json(manager.remove_model(str(body.get("path", ""))))
            else:
                self._json(manager.assign_model(
                    str(body.get("tier", "")), str(body.get("path", "") or "")
                ))
            return
        if route == "/instructions":
            self._json(manager.save_instructions(
                str(body.get("scope", "")), str(body.get("text", ""))
            ))
            return
        if route == "/apply":
            changes = body.get("changes")
            self._json(manager.apply(changes if isinstance(changes, dict) else {}))
            return
        if route == "/shutdown":
            self._json({"ok": True})
            threading.Thread(target=self.app.stop, daemon=True).start()
            return

        session = manager.session
        if session is None:
            self._json({"error": "no workspace open"}, 409)
            return
        if route == "/message":
            self._json(session.submit(str(body.get("text", ""))))
        elif route == "/steer":
            self._json(session.steer(str(body.get("text", ""))))
        elif route == "/interrupt":
            session.interrupt()
            self._json({"ok": True})
        elif route == "/prompt":
            ok = session.answer_prompt(str(body.get("id", "")), body.get("value"))
            self._json({"ok": ok})
        elif route == "/resume":
            self._json(manager.resume(str(body.get("path", ""))))
        elif route == "/new":
            self._json(manager.new_conversation())
        else:
            self._json({"error": "not found"}, 404)

    def do_OPTIONS(self) -> None:  # noqa: N802
        # No CORS headers: a cross-origin preflight gets nothing it can use.
        self._send(204, b"", "text/plain")

    # -- payloads --------------------------------------------------------
    def _serve_index(self) -> None:
        try:
            html = (STATIC / "index.html").read_text(encoding="utf-8")
        except OSError as exc:
            self._send(500, f"missing UI assets: {exc}".encode(), "text/plain; charset=utf-8")
            return
        # The token reaches the page only by being served with it; a script on
        # another origin can neither read this document nor guess the value.
        html = html.replace("__LOCA_TOKEN__", self.app.token)
        self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")

    def _serve_static(self, name: str) -> None:
        target = (STATIC / name).resolve()
        if not str(target).startswith(str(STATIC)) or not target.is_file():
            self._json({"error": "not found"}, 404)
            return
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    def _serve_events(self) -> None:
        if not (self._token_ok() and self._origin_ok()):
            self._json({"error": "forbidden"}, 403)
            return
        try:
            since = int(self._query().get("since", "0"))
        except ValueError:
            since = 0
        queue, backlog = self.app.bus.subscribe(since)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        # Body runs until the socket closes, so this response cannot be kept alive.
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.app.client_joined()
        # The browser never sends anything more on this connection, so the one
        # thing a read can return is end-of-stream: the tab closed. Waiting for
        # a keepalive write to fail instead took two intervals — half a minute.
        threading.Thread(target=self._watch_hangup, args=(queue,), daemon=True).start()
        try:
            for event in backlog:
                self._write_event(event)
            for event in self.app.bus.stream(queue):
                if self.app.stopping or event is _GONE:
                    break
                if event is None:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                else:
                    self._write_event(event)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.app.bus.unsubscribe(queue)
            self.app.client_left()
            try:
                self.connection.shutdown(socket.SHUT_RDWR)  # wakes the watcher
            except OSError:
                pass

    def _watch_hangup(self, queue: Any) -> None:
        try:
            while self.connection.recv(1024):
                pass
        except OSError:
            pass
        queue.put(_GONE)

    def _write_event(self, event: dict[str, Any]) -> None:
        payload = json.dumps(event, default=str)
        self.wfile.write(f"id: {event['seq']}\ndata: {payload}\n\n".encode("utf-8"))
        self.wfile.flush()


class _App:
    def __init__(
        self,
        manager: Manager,
        bus: EventBus,
        token: str,
        linger: bool = False,
        grace: float = IDLE_GRACE,
    ):
        self.manager = manager
        self.bus = bus
        self.token = token
        self.stopping = False
        self.httpd: ThreadingHTTPServer | None = None
        # Lifetime: how many browsers hold the event stream open, and the timer
        # that stops the server once the last one has been gone for `grace`.
        self.linger = linger
        self.grace = grace
        self.clients = 0
        self._idle: threading.Timer | None = None
        self._lock = threading.Lock()

    def client_joined(self) -> None:
        with self._lock:
            self.clients += 1
            if self._idle is not None:
                self._idle.cancel()
                self._idle = None

    def client_left(self) -> None:
        with self._lock:
            self.clients = max(0, self.clients - 1)
            if self.clients or self.linger or self.stopping:
                return
            if self._idle is not None:
                self._idle.cancel()
            self._idle = threading.Timer(self.grace, self._stop_if_idle)
            self._idle.daemon = True
            self._idle.start()

    def _stop_if_idle(self) -> None:
        with self._lock:
            if self.clients or self.stopping:
                return
        print(f"browser closed — no tab reconnected in {self.grace:g}s, stopping.", flush=True)
        self.stop()

    def stop(self) -> None:
        with self._lock:
            if self.stopping:
                return
            self.stopping = True
            if self._idle is not None:
                self._idle.cancel()
        self.manager.shutdown()
        if self.httpd is not None:
            self.httpd.shutdown()


def _free_port(host: str, preferred: int) -> int:
    for port in (preferred, 0):
        try:
            with socket.socket() as probe:
                # The same option HTTPServer binds with. Without it a socket left
                # in TIME_WAIT by the previous run reads as "busy", and every
                # restart within a couple of minutes moved to a random port.
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind((host, port))
                return probe.getsockname()[1]
        except OSError:
            continue
    return preferred


def _watch_parent(app: _App, interval: float = 2.0) -> None:
    """Stop the server once its parent exits.

    An orphan is re-parented (to launchd, on macOS), so a changed ppid means the
    parent is gone however it went — including a crash, which sends no signal.
    """
    parent = os.getppid()

    def watch() -> None:
        while not app.stopping:
            if os.getppid() != parent:
                print("parent process exited, stopping.", flush=True)
                app.stop()
                return
            time.sleep(interval)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loca-ui", description="Loca, in a browser instead of a terminal."
    )
    parser.add_argument("--port", type=int, default=8777, help="port to serve on (default 8777)")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default loopback)")
    parser.add_argument("--workspace", help="open this folder at startup (default: ask)")
    parser.add_argument("--model", help="override the default model")
    parser.add_argument("--models-dir", help="folder to look for .gguf files in")
    parser.add_argument("--mode", choices=["ask", "allowlist", "auto"], help="permission mode")
    parser.add_argument("--effort", choices=["low", "medium", "high"], help="reasoning effort")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser")
    parser.add_argument(
        "--linger",
        action="store_true",
        help="keep serving after the last browser tab closes (default: stop a few "
        "seconds after it, so closing the window quits Loca)",
    )
    parser.add_argument(
        "--url-file",
        help="write the real URL here once listening (the Mac app reads it, since "
        "a busy port means the URL is not known until then)",
    )
    parser.add_argument(
        "--exit-with-parent",
        action="store_true",
        help="stop when the process that started this one goes away (the Mac app "
        "passes it with --linger, so a crashed app cannot strand loaded models)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bus = EventBus()
    overrides = {
        "workspace": args.workspace,
        "model": args.model,
        "models_dir": args.models_dir,
        "permission_mode": args.mode,
        "effort": args.effort,
    }
    workspace = overrides.pop("workspace", None)
    manager = Manager(bus, overrides)

    token = secrets.token_urlsafe(24)
    app = _App(manager, bus, token, linger=args.linger)
    port = _free_port(args.host, args.port)
    httpd = ThreadingHTTPServer((args.host, port), _Handler)
    httpd.daemon_threads = True
    httpd.app = app  # type: ignore[attr-defined]
    app.httpd = httpd

    url = f"http://{args.host}:{port}/"
    url_file = Path(args.url_file).expanduser() if args.url_file else None
    if url_file is not None:
        try:
            url_file.parent.mkdir(parents=True, exist_ok=True)
            url_file.write_text(url, encoding="utf-8")
        except OSError as exc:
            print(f"could not write {url_file}: {exc}", flush=True)
    # flush: these are the only signs of life until the browser opens, and a
    # redirected stdout would otherwise hold them in the buffer.
    print(f"Loca UI  →  {url}", flush=True)
    if workspace:
        # An explicit --workspace is the user having already chosen; without one
        # the UI opens on its home screen and asks, rather than quietly starting
        # work in whatever directory the launcher was run from.
        print(f"opening: {workspace}", flush=True)
        manager.open(path=workspace)
    print(
        "Ctrl-C to stop." if args.linger else "Ctrl-C to stop, or close the browser tab.",
        flush=True,
    )
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    # `kill <pid>` should be a clean stop too — models unloaded, URL file gone.
    # The Mac launcher starts the server in the background from a script, and a
    # shell leaves SIGINT ignored for background jobs, so Ctrl-C's handler was
    # never installed there; SIGTERM is the signal that reaches it.
    signal.signal(
        signal.SIGTERM,
        lambda *_: threading.Thread(target=app.stop, daemon=True).start(),
    )
    if args.exit_with_parent:
        _watch_parent(app)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping…")
    finally:
        app.stop()
        httpd.server_close()
        if url_file is not None:
            # The launcher treats this file as "a server is up"; a stale one
            # would send the next double-click to a dead port.
            try:
                url_file.unlink()
            except OSError:
                pass
    return 0
