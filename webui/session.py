"""The agent, on a worker thread, driven by the browser.

This is the UI's answer to ``cli._interactive``: the same sequence — slash command
or turn, live status, interrupt, autosave after every turn — with the terminal's
input area replaced by a queue fed over HTTP.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from localagent import cli as loca_cli
from localagent import repl, session as sessions
from localagent.agent import Agent
from localagent.config import VALID_EFFORT, VALID_MODES, VALID_ROUTING, load_config
from localagent.localmodels import resolve_models_dir
from localagent import mentions
from localagent.mentions import build_turn_content

from . import catalog, projects
from .bridge import EventConsole, LaneTracker, PromptChannel, install_patches, wrap_registry


def _resume_label(count: int, tier: str, effort: str) -> str:
    unit = "message" if count == 1 else "messages"
    return f"resumed · {count} {unit} · {tier} · effort {effort}"


def _unresolved_mentions(text: str, attached: set[str]) -> list[str]:
    """``@`` tokens that look like paths but matched no file.

    Only tokens with a slash or a dot in them: ``@alice`` in prose is a name,
    not a file, and warning about it would be noise."""
    missed = []
    for match in mentions._MENTION.finditer(text):
        token = match.group(1) if match.group(1) is not None else match.group(2).rstrip(".,;:)")
        if token in attached or token in missed:
            continue
        if "/" in token or "." in token:
            missed.append(token)
    return missed


def _text_of(content: Any) -> str:
    """Message text, whether it is a plain string or multimodal parts."""
    if isinstance(content, list):
        return " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
    return str(content or "").strip()


class UiSession:
    """One Loca session, owned by the web server."""

    def __init__(self, bus: Any, overrides: dict[str, Any] | None = None):
        self.bus = bus
        self.console = EventConsole(bus)
        self.prompts = PromptChannel(bus)
        install_patches(self.prompts)
        # Slash commands print through cli's module-level console, not the agent's.
        loca_cli.console = self.console

        config = load_config({k: v for k, v in (overrides or {}).items() if v is not None})
        # The browser renders Markdown itself, so the agent must stream raw text
        # rather than hand Rich finished blocks: with render_markdown on, the
        # answer arrives as pre-rendered terminal layout that no longer has
        # headings, code fences or list structure in it.
        config.render_markdown = False
        config.stream = True
        # The CLI hides reasoning by default because a terminal has nowhere to
        # put it. A browser does: it arrives collapsed and expands on click, so
        # there is no reason not to capture it.
        config.show_reasoning = True
        self.config = config

        self.agent = Agent(config, console=self.console)
        self.lanes = LaneTracker()
        wrap_registry(self.agent, bus, self.console, on_call=self._note_call, lanes=self.lanes)

        self._queue: deque[str] = deque()
        self._wake = threading.Event()
        self._busy = False
        self._turn_started = 0.0
        self._stopping = False
        self._files: dict[str, int] = {}  # path -> times touched, for the rail
        self._commands: list[dict[str, str]] = []
        # The saved conversation this session is continuing, if it was resumed
        # from one. Autosave always writes the project's single `latest.json`;
        # this is mirrored to so a resumed chat stays the same chat.
        self._chat_path: Path | None = None
        # Re-entrant: discard() holds it while clearing, and the clear
        # publishes state(), which takes it again.
        self._lock = threading.RLock()

        self._worker = threading.Thread(target=self._loop, name="loca-turn", daemon=True)
        self._ticker = threading.Thread(target=self._tick, name="loca-tick", daemon=True)

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        try:
            self.agent.llama.reap_or_adopt()
        except Exception as exc:
            self.console.print(f"[dim](could not check for existing model servers: {exc})[/dim]")
        preloaded = []
        try:
            preloaded = self.agent.preload_local_models()
        except Exception as exc:
            self.console.print(f"[yellow](model preload failed: {exc})[/yellow]")
        if not self.agent.models.tiers() or self._needs_setup():
            self.console.print(
                "[yellow]No models yet — run [cyan]/init[/cyan], [cyan]loca --pull <name>[/cyan], "
                f"or drop a .gguf in {resolve_models_dir(self.config.models_dir)}.[/yellow]"
            )
        start = self.agent.hooks.run(
            "SessionStart", payload={"workspace": str(self.agent.workspace)}
        )
        if start.output:
            self.console.print(f"[dim][SessionStart hook]\n{start.output}[/dim]")
        self.refresh_commands()
        try:
            warm = self.agent.llama.resident_tiers()
        except Exception:
            warm = []
        self.bus.publish(
            "ready", state=self.state(), preloaded=list(preloaded), warm=list(warm)
        )
        self._worker.start()
        self._ticker.start()

    def _needs_setup(self) -> bool:
        try:
            spec = self.agent.models.spec(self.agent.models.default_tier())
        except Exception:
            return True
        return not (spec.gguf or spec.model or self.config.model)

    def shutdown(self, stop_models: bool = True) -> None:
        """Stop this session.

        ``stop_models`` is False when switching workspace: reloading a 20GB model
        to change folder would be the slowest thing the app ever does, and the
        next session's server manager adopts the running one instead."""
        self._stopping = True
        self.prompts.cancel_all()
        self._wake.set()
        try:
            self.agent.request_cancel()
        except Exception:
            pass
        if self._busy:
            self._raise_in_worker()
        for thread in (self._worker, self._ticker):
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=3)
        for stop in (self.agent.mcp.stop_all, self.agent.background.stop_all):
            try:
                stop()
            except Exception:
                pass
        if stop_models:
            try:
                self.agent.llama.stop_all()
            except Exception:
                pass

    def resume(self, path: str) -> str:
        """Load a saved conversation into this session, and redraw it."""
        target = Path(path)
        try:
            if self._chat_path is None:
                # This conversation has never been saved under its own name, so
                # it lives only in the project's single autosave — which the
                # first turn after the switch would overwrite. Archiving once is
                # what keeps it. A conversation that already owns a file has
                # been mirrored into it and needs nothing: archiving it again on
                # every switch is what turned two chats into ten files.
                sessions.autosave(self.agent)
                projects.archive_autosave(self.agent.workspace, skip_if_same_as=target)
        except Exception:
            pass
        message = sessions.resume_path(self.agent, target)
        self._chat_path = target
        # The events for those turns happened in another process, or before this
        # page was open, so replaying the event log cannot show them. The
        # messages themselves are the only record — turn them back into rows.
        self.bus.publish(
            "transcript",
            rows=self.transcript(),
            label=_resume_label(
                len(self.agent.main.messages) - 1,  # the system prompt is not a message
                self.agent.main.tier,
                self.config.effort,
            ),
            path=str(target),
            detail=message,
            # A conversation whose last word is the user's never got an answer:
            # the turn was interrupted, or the session ended mid-flight. Without
            # saying so, resuming it looks like the history failed to load.
            unanswered=(self.agent.main.messages[-1:] or [{}])[-1].get("role") == "user",
        )
        self.bus.publish("state", state=self.state())
        return message

    def _resume_command(self, rest: list[str]) -> None:
        """``/resume`` typed in the browser. The CLI's handler swaps the history in
        place, which here left the old rows on screen and the next autosave aimed
        at the wrong file — so it resolves the target and goes through resume()."""
        arg = rest[0].strip() if rest else ""
        if arg:
            target = sessions._path(arg)
            if not target.is_file():
                self.bus.publish(
                    "line", text=f"Resume failed: no saved session named {arg!r}.", tone="error"
                )
                return
        else:
            found = sessions.entries(self.agent.workspace)
            if not found:
                self.bus.publish("line", text="No saved conversations yet.", tone="muted")
                return
            labels = [
                f"{e['saved_at'] or '?'} · {e['messages']} msgs · {e['preview']}" for e in found[:20]
            ]
            choice = repl.select(self.console, "Resume which conversation?", labels)
            if choice is None:
                return
            target = Path(found[choice]["path"])
        try:
            self.resume(str(target))
        except Exception as exc:
            self.bus.publish("line", text=f"Resume failed: {exc}", tone="error")

    def transcript(self, limit: int = 500) -> list[dict[str, Any]]:
        """The stored conversation, as the browser draws it."""
        rows: list[dict[str, Any]] = []
        pending: dict[str, dict[str, Any]] = {}
        for message in self.agent.main.messages[1:]:  # [0] is the system prompt
            role = message.get("role")
            text = _text_of(message.get("content"))
            if role == "user":
                # Loca injects its own user-role notes (nudges, hook output);
                # they are protocol, not something the person said.
                if text.startswith("[Loca]") or text.startswith("[context from"):
                    continue
                rows.append({"kind": "user", "text": text})
            elif role == "assistant":
                if text:
                    rows.append({"kind": "answer", "text": text})
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    raw = function.get("arguments") or "{}"
                    try:
                        args = json.loads(raw)
                    except Exception:
                        args = {"arguments": str(raw)[:400]}
                    row = {
                        "kind": "tool", "id": call.get("id"),
                        "name": function.get("name") or "tool",
                        "args": args if isinstance(args, dict) else {"value": str(args)[:400]},
                        "result": "",
                    }
                    rows.append(row)
                    if call.get("id"):
                        pending[call["id"]] = row
            elif role == "tool":
                result = text[:4000]
                row = pending.get(message.get("tool_call_id") or "")
                if row is not None:
                    row["result"] = result
                else:
                    rows.append({
                        "kind": "tool", "name": message.get("name") or "tool",
                        "args": {}, "result": result,
                    })
        return rows[-limit:]

    @property
    def chat_path(self) -> str:
        """The file this conversation is being written to, if it owns one."""
        return str(self._chat_path) if self._chat_path else ""

    def begin_new_chat(self) -> None:
        """Stop mirroring: the next turns belong to a new conversation."""
        self._chat_path = None

    @property
    def live_path(self) -> str:
        """The sidebar row this conversation is: the file it was resumed from,
        else the project's autosave once it has something in it, else nothing.

        The browser used to guess ("the autosave row, unless resumed"), which
        kept highlighting a conversation that had just been cleared or deleted."""
        if self._chat_path is not None:
            return str(self._chat_path)
        if len(self.agent.main.messages) > 1:
            return str(
                sessions.project_dir(self.agent.workspace, create=False) / sessions.AUTOSAVE_NAME
            )
        return ""

    def is_conversation(self, path: str) -> bool:
        """Is ``path`` a saved copy of the conversation this session holds?

        Deleting it from the sidebar must then also close it here, or the next
        autosave brings it straight back and a reload shows a chat the list
        says does not exist."""
        try:
            target = Path(path).expanduser().resolve()
        except OSError:
            return False
        for own in (self._chat_path, Path(self.live_path) if self.live_path else None):
            try:
                if own is not None and own.resolve() == target:
                    return True
            except OSError:
                continue
        data = projects._read(target)
        if not data or len(self.agent.main.messages) <= 1:
            return False
        return projects._same(data, {"messages": self.agent.main.messages})

    def new_chat(self) -> dict[str, Any]:
        """Leave this conversation for a fresh one, keeping the old one.

        Goes through the queue as ``/clear`` so it waits its turn rather than
        cutting into one; the transcript is not echoed, since the button is not
        something the user typed."""
        return self.submit("/clear", echo=False)

    def discard(self) -> bool:
        """Drop this conversation without keeping it — its file was just deleted.

        Refuses while a turn runs or is queued, because clearing under a running
        turn would hand the model a conversation with no head. Holding the lock
        keeps the worker from starting one midway."""
        with self._lock:
            if self._busy or self._queue:
                return False
            self._clear(archive=False)
        return True

    def _clear(self, archive: bool) -> None:
        """Start a fresh conversation in this workspace and redraw the view.

        ``archive`` keeps the old conversation: a chat with no file of its own
        exists only in the shared autosave, which the next turn overwrites."""
        if archive and self._chat_path is None:
            try:
                sessions.autosave(self.agent)
                projects.archive_autosave(self.agent.workspace)
            except Exception:
                pass
        with self.agent.io_lock:
            self.agent.clear()
        self.begin_new_chat()
        with self._lock:
            self._files.clear()
        # The old transcript is a different conversation now: the browser drops
        # it, and a reload must not replay it either.
        self.bus.clear()
        self.bus.publish(
            "cleared",
            state=self.state(),
            label=f"new chat · {self.agent.main.tier} · effort {self.config.effort}",
        )

    def _mirror_chat(self, saved: Path | None) -> None:
        """Write the autosave back to the conversation it was resumed from.

        Loca autosaves one file per project. Without this, continuing a chat
        picked from the sidebar would land in `latest.json` and appear as a
        second, separate conversation beside the one being read."""
        target = self._chat_path
        if saved is None or target is None:
            return
        try:
            if Path(saved).resolve() == target.resolve():
                return
            shutil.copy2(saved, target)
        except OSError:
            pass

    @property
    def busy(self) -> bool:
        return self._busy

    # -- input -----------------------------------------------------------
    def submit(self, text: str, echo: bool = True) -> dict[str, Any]:
        text = (text or "").strip()
        if not text:
            return {"queued": False}
        with self._lock:
            self._queue.append(text)
            queued = self._busy
        self._wake.set()
        if echo:
            self.bus.publish("user", text=text, queued=queued)
        return {"queued": queued}

    def steer(self, text: str) -> dict[str, Any]:
        """Hand a message to the turn already running (Ctrl/Cmd-S).

        Falls back to the queue when nothing is running, so the key does the
        obvious thing either way."""
        text = (text or "").strip()
        if not text:
            return {"ok": False}
        if not self._busy:
            return {**self.submit(text), "ok": True, "steered": False}
        if not self.agent.steer(text):
            return {"ok": False}
        self.bus.publish("user", text=text, steered=True)
        return {"ok": True, "steered": True}

    def interrupt(self) -> None:
        # Cancel a pending question first: a turn parked on a permission ask is
        # blocked on an answer, not on a step boundary, so the cancel flag alone
        # would never be reached.
        self.prompts.cancel_all()
        if not self._busy:
            return
        self.agent.request_cancel()
        self._raise_in_worker()
        self.bus.publish("line", text="(interrupting…)", tone="warn")

    def _raise_in_worker(self) -> None:
        """Raise KeyboardInterrupt inside the turn thread.

        ``request_cancel`` only sets a flag, and the runner reads it between
        steps — so a turn already midway through a long generation would keep
        streaming to the end, which is exactly the moment the user reaches for
        Esc. This is the same mechanism the CLI's live turn uses: it lands at the
        next bytecode boundary, so a blocking read defers it until the next token
        arrives."""
        import ctypes

        worker = self._worker
        if worker is not None and worker.ident is not None and worker.is_alive():
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_long(worker.ident), ctypes.py_object(KeyboardInterrupt)
            )

    def answer_prompt(self, prompt_id: str, value: Any) -> bool:
        return self.prompts.answer(prompt_id, value)

    # -- the turn loop ---------------------------------------------------
    def _loop(self) -> None:
        while not self._stopping:
            try:
                self._pump()
            except BaseException as exc:
                # This thread is the session: an interrupt that lands between
                # turns, or any other escape, must not leave the UI accepting
                # messages that nothing will ever run.
                if not self._stopping:
                    self.bus.publish(
                        "line", text=f"{type(exc).__name__}: {exc}", tone="error"
                    )

    def _pump(self) -> None:
        """One pass: run the next queued message, or wait for one."""
        with self._lock:
            line = self._queue.popleft() if self._queue else None
            self._busy = line is not None
        if line is None:
            self._wake.wait(0.2)
            self._wake.clear()
            return
        try:
            self._run_one(line)
        except KeyboardInterrupt:
            self.bus.publish("line", text="(turn cancelled)", tone="warn")
        except Exception as exc:
            self.bus.publish("line", text=f"{type(exc).__name__}: {exc}", tone="error")
        finally:
            with self._lock:
                self._busy = False
            try:
                self._mirror_chat(sessions.autosave(self.agent))
            except Exception:
                pass
            self.refresh_commands()  # a turn may have added a skill or command
            self.bus.publish("turn_end", state=self.state())
            # As in the terminal: a local turn can take minutes, so a finished one
            # is announced (the page flashes its tab title) for a user who looked away.
            started, self._turn_started = self._turn_started, 0.0
            if getattr(self.config, "bell", True) and started and time.monotonic() - started > 3:
                self.console.bell()

    def _run_one(self, line: str) -> None:
        run = None
        if line.split(maxsplit=1)[0].lower() == "/clear":
            # In an app, clearing is closing this chat and opening a new one:
            # the old one is kept, and the view starts over rather than growing
            # a "Conversation cleared." line under the chat it did not clear.
            self._clear(archive=True)
            return
        words = line.split()
        if words[0].lower() == "/memory" and words[1:2] == ["edit"]:
            # The terminal opens $EDITOR; here that would be an editor on the
            # server's terminal, so the browser's own instructions sheet opens.
            scope = "global" if "global" in words[2:] else "project"
            self.bus.publish("open_instructions", scope=scope)
            return
        if line.split(maxsplit=1)[0].lower() == "/resume":
            self._resume_command(line.split(maxsplit=1)[1:])
            return
        if line.startswith("/"):
            outcome = loca_cli._slash(self.agent, line)
            if outcome is False:
                self.bus.publish("line", text="(/exit closes the session)", tone="muted")
                return
            if not isinstance(outcome, loca_cli.PendingTurn):
                return
            run = outcome.run
        else:
            content, attached = build_turn_content(line, self.agent.workspace)
            if attached:
                names = ", ".join(a.describe() for a in attached)
                self.console.print(f"[dim](attached: {names})[/dim]")
                self.agent.note_seen_paths(attached)
            missed = _unresolved_mentions(line, {a.token for a in attached})
            if missed:
                # A typo in a path fails silently otherwise: the model sees the
                # bare @token and either guesses or asks.
                self.console.print(
                    "[yellow](no such file: "
                    + ", ".join(f"@{m}" for m in missed)
                    + " — sent as plain text)[/yellow]"
                )
            run = lambda: self.agent.run_turn(content)  # noqa: E731

        self._turn_started = time.monotonic()
        repl.turn_begin()
        self.bus.publish("turn_begin")
        try:
            run()
        except KeyboardInterrupt:
            # How agent.request_cancel() unwinds the main runner.
            self.bus.publish("line", text="(turn cancelled)", tone="warn")
        finally:
            repl.turn_phase("")

    # -- slash-command catalogue -----------------------------------------
    def refresh_commands(self) -> None:
        found = catalog.catalogue(
            self.agent.skills, self.agent.commands, getattr(self.agent, "mcp", None)
        )
        with self._lock:
            self._commands = found

    # -- state for the rail ----------------------------------------------
    # Argument names the file tools use for their target, in the order a tool is
    # most likely to mean "the file this touched".
    _PATH_KEYS = ("path", "file_path", "file", "notebook_path", "target")

    def _note_call(self, name: str, args: dict[str, Any]) -> None:
        """Remember which files a turn touched, for the rail's FILES list."""
        if not isinstance(args, dict):
            return
        for key in self._PATH_KEYS:
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                try:
                    path = Path(value).expanduser()
                    shown = str(
                        path.relative_to(self.agent.workspace)
                        if path.is_absolute() and path.is_relative_to(self.agent.workspace)
                        else value
                    )
                except Exception:
                    shown = value
                with self._lock:
                    self._files[shown] = self._files.get(shown, 0) + 1
                return

    def memory(self) -> dict[str, Any]:
        """What the machine and the model servers are using.

        Reads the server manager's own records (private, hence the guard): the
        public surface is a formatted report, and parsing that back would be a
        worse dependency than reading the fields it formats."""
        try:
            from localagent import hardware

            llama = self.agent.llama
            with llama._lock:
                items = list(llama._servers.items())
            servers = []
            for tier, server in items:
                alive = server.alive()
                servers.append({
                    "tier": tier,
                    "state": "ready" if alive and server.ready.is_set()
                    else "loading" if alive else "dead",
                    "pid": server.pid,
                    "bytes": server.est_bytes,
                    "ctx": server.effective_ctx or (server.spec.ctx if server.spec else 0),
                    "adopted": bool(server.adopted),
                    "restarts": llama.restarts(tier),
                    "port": server.port,
                })
            return {
                "total": hardware.total_ram_bytes(),
                "budget": hardware.gpu_budget_bytes(),
                "used": sum(s["bytes"] for s in servers if s["state"] != "dead"),
                "servers": servers,
            }
        except Exception:
            return {}

    def state(self) -> dict[str, Any]:
        agent = self.agent
        try:
            resident = set(agent.llama.resident_tiers())
        except Exception:
            resident = set()
        tiers = []
        for name in agent.models.tiers():
            try:
                spec = agent.models.spec(name)
            except Exception:
                continue
            label = Path(spec.gguf).stem if spec.gguf else (spec.model or "—")
            tiers.append(
                {
                    "name": name,
                    "label": label,
                    "warm": name in resident,
                    "managed": bool(spec.gguf),
                    "ctx": spec.ctx or 0,
                    "current": name == agent.main.tier,
                }
            )
        try:
            used = agent.context_chars()
        except Exception:
            used = 0
        budget = max(1, self.config.max_context_chars)
        with self._lock:
            files = sorted(self._files.items(), key=lambda kv: -kv[1])[:12]
            commands = list(self._commands)
        return {
            "workspace": str(agent.workspace),
            "tier": agent.main.tier,
            "tiers": tiers,
            "effort": self.config.effort,
            "mode": repl.current_mode_label(agent),
            "plan": agent.plan_mode,
            "context_pct": round(100 * used / budget, 1),
            "context_chars": used,
            "usage": dict(agent.usage),
            "todos": list(agent.todos),
            "files": [{"path": p, "hits": n} for p, n in files],
            "busy": self._busy,
            "queued": len(self._queue),
            "messages": len(agent.main.messages) - 1,
            "phase": repl.TURN.phase,
            # The CLI toolbar's wording, so both front ends tell the same story.
            "label": repl.turn_label() if self._busy else "",
            "prefill": list(repl.TURN.prefill) if repl.TURN.prefill else None,
            "tool": repl.TURN.tool,
            "tool_chars": repl.TURN.tool_chars,
            "gen_tps": repl.TURN.gen_tps,
            "prompt_tps": repl.TURN.prompt_tps,
            "elapsed": round(max(0.0, time.monotonic() - repl.TURN.started), 1)
            if repl.TURN.started and self._busy
            else 0.0,
            "tokens": repl.TURN.tokens,
            "models_dir": str(resolve_models_dir(self.config.models_dir)),
            "commands": commands,
            # The settings sheet builds its controls from these rather than
            # hard-coding a list that would drift from config.VALID_*.
            "options": {
                "mode": list(VALID_MODES),
                "effort": list(VALID_EFFORT),
                "routing": list(VALID_ROUTING),
            },
            "routing": self.config.routing_mode,
            "chat_path": self.chat_path,
            "live_path": self.live_path,
            "memory": self.memory(),
            "lanes": self.lanes.snapshot(),
        }

    def _tick(self) -> None:
        """Heartbeat for the status rail: fast while a turn runs, slow when idle."""
        last = None
        while not self._stopping:
            state = self.state()
            digest = (
                state["busy"], state["label"], int(state["elapsed"]), state["tokens"],
                state["context_pct"], state["mode"], state["effort"], state["tier"],
                len(state["todos"]), tuple(t["warm"] for t in state["tiers"]),
                len(state["files"]), len(state["lanes"]),
                tuple((lane.get("tool"), lane.get("busy")) for lane in state["lanes"]),
                tuple(s["state"] for s in state.get("memory", {}).get("servers", [])),
            )
            if digest != last:
                last = digest
                self.bus.publish("state", state=state)
            time.sleep(0.5 if state["busy"] else 2.0)
