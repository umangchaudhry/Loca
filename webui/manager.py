"""The one live session, and the home screen you get without one.

The CLI decides its workspace once, from the directory it was launched in. A
window that stays open all day cannot: you open a folder, finish with it, and
open another. So the server starts with no agent at all and builds one when a
folder is picked — which also means launching the UI never silently starts work
in whatever directory the launcher happened to sit in.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from localagent import __version__
from localagent import cli as loca_cli
from localagent.config import VALID_EFFORT, VALID_MODES, VALID_ROUTING, load_config
from localagent.llm import ModelRegistry

from . import catalog, instructions, models as model_admin, projects
from .session import UiSession

# Slash commands the settings controls are allowed to run directly, outside the
# message queue. Everything else a browser sends goes through the queue as an
# ordinary turn, so this list is the whole of what a click can do.
SETTING_COMMANDS = ("/mode", "/effort", "/tier", "/route", "/plan", "/model")


class Manager:
    def __init__(self, bus: Any, defaults: dict[str, Any] | None = None):
        self.bus = bus
        # Settings for the session that has not started yet. Seeded from the
        # command line, then edited from the home screen; passed to load_config
        # when a workspace opens.
        self.defaults = {k: v for k, v in (defaults or {}).items() if v}
        # True once someone picks a model in Settings: after that, their choice
        # wins over the per-situation policy below.
        self.tier_pinned = bool(self.defaults.get("default_tier"))
        if "routing_mode" not in self.defaults:
            chosen = self._routing_default()
            if chosen:
                self.defaults["routing_mode"] = chosen
        self.session: UiSession | None = None
        self.downloads = model_admin.Downloader(bus)
        self.opening: str = ""  # workspace being opened, while it loads
        self.error: str = ""
        self._lock = threading.RLock()

    # -- what the browser sees -------------------------------------------
    def view(self) -> str:
        if self.opening:
            return "opening"
        return "work" if self.session is not None else "home"

    def home(self) -> dict[str, Any]:
        return {
            "projects": projects.project_tree(),
            "roots": projects.roots(),
            "scratch": str(projects.scratch_dir(create=False)),
            "cwd": str(Path.cwd()),
            "home": str(Path.home()),
            "version": __version__,
            "settings": self.pending_settings(),
            "memory": self.machine_memory(),
            # The home prompt completes slash commands too, so it needs the
            # catalogue before there is a session to ask.
            "commands": catalog.catalogue(),
            "options": {
                "mode": list(VALID_MODES),
                "effort": list(VALID_EFFORT),
                "routing": list(VALID_ROUTING),
            },
        }

    def machine_memory(self) -> dict[str, Any]:
        """RAM and GPU budget, with no session needed — mission control should
        not be blank just because nothing is open yet."""
        try:
            from localagent import hardware

            return {
                "total": hardware.total_ram_bytes(),
                "budget": hardware.gpu_budget_bytes(),
                "used": 0,
                "servers": [],
            }
        except Exception:
            return {}

    def _routing_default(self) -> str | None:
        """Auto routing is the better default here: with more than one tier, a
        UI should pick the right model per message rather than make the user do
        it. But only when nothing has already chosen — a ``routing_mode`` in
        loca.toml (or on the command line) is an answer, and wins."""
        from localagent import config as config_module

        for path in (
            config_module.USER_CONFIG_PATH,
            Path.cwd() / config_module.PROJECT_CONFIG_NAME,
        ):
            try:
                if "routing_mode" in (config_module._load_toml(path) or {}):
                    return None
            except Exception:
                return None
        try:
            if len(ModelRegistry(load_config()).tiers()) < 2:
                return None  # auto routing needs somewhere to route
        except Exception:
            return None
        return "auto"

    def _tiers(self) -> tuple[str, str] | None:
        """(small, large) for this machine, read without our own overrides."""
        try:
            clean = load_config()
            registry = ModelRegistry(clean)
            names = registry.tiers()
            if len(names) < 2:
                return None
            return registry.cheapest(), registry.most_powerful()
        except Exception:
            return None

    def tier_for(self, *, scratch: bool = False, resume: str | None = None) -> str | None:
        """Which model a session should start on, when nobody has said.

        A quick chat gets the small model: it is the one worth having warm in a
        second, and most chats do not need the big one. Opening a folder is real
        work, so that gets the large one. Resuming picks up whatever that
        conversation was already using. A model chosen in Settings wins over all
        of it."""
        if self.tier_pinned:
            return None
        pair = self._tiers()
        if pair is None:
            return None
        small, large = pair
        if resume:
            saved = projects.snapshot_tier(resume)
            if saved in (small, large):
                return saved
        return small if scratch else large

    def pending_settings(self) -> dict[str, Any]:
        """What the next session will start with.

        Read back through ``load_config`` rather than from ``self.defaults``, so
        the home screen shows what loca.toml actually resolves to for the keys
        nobody has overridden — not a blank."""
        try:
            config = load_config(self.defaults)
            registry = ModelRegistry(config)
            tiers = [
                {
                    "name": name,
                    "label": Path(registry.spec(name).gguf).stem
                    or registry.spec(name).model
                    or "—",
                }
                for name in registry.tiers()
            ]
            shown = config.default_tier
            if not self.tier_pinned:
                shown = self.tier_for(scratch=True) or shown
            return {
                "tier": shown or (tiers[0]["name"] if tiers else ""),
                "effort": config.effort,
                "mode": "plan" if config.plan_mode else config.permission_mode,
                "routing": config.routing_mode,
                "tiers": tiers,
                "models_dir": config.models_dir,
            }
        except Exception as exc:
            # A broken loca.toml must still leave a usable home screen.
            return {"tier": "", "effort": "", "mode": "", "routing": "", "tiers": [],
                    "error": f"{type(exc).__name__}: {exc}"}

    def set_pending(self, key: str, value: str) -> dict[str, Any]:
        """Change a setting before any workspace is open."""
        settings = self.pending_settings()
        if key == "mode":
            if value == "plan":
                self.defaults["plan_mode"] = True
            elif value in VALID_MODES:
                self.defaults["plan_mode"] = False
                self.defaults["permission_mode"] = value
            else:
                return {"ok": False, "error": f"unknown mode {value!r}"}
        elif key == "effort":
            if value not in VALID_EFFORT:
                return {"ok": False, "error": f"unknown effort {value!r}"}
            self.defaults["effort"] = value
        elif key == "routing":
            if value not in VALID_ROUTING:
                return {"ok": False, "error": f"unknown routing {value!r}"}
            self.defaults["routing_mode"] = value
        elif key == "tier":
            if value not in [t["name"] for t in settings.get("tiers", [])]:
                return {"ok": False, "error": f"unknown tier {value!r}"}
            self.defaults["default_tier"] = value
            self.tier_pinned = True
        else:
            return {"ok": False, "error": f"unknown setting {key!r}"}
        return {"ok": True, "home": self.home()}

    def snapshot(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"view": self.view(), "opening": self.opening, "error": self.error}
        if self.session is not None:
            payload["state"] = self.session.state()
            payload["conversations"] = projects.conversations(self.session.agent.workspace)
        else:
            payload["home"] = self.home()
        return payload

    # -- opening and closing ---------------------------------------------
    def open(
        self,
        path: str | None = None,
        scratch: bool = False,
        resume: str | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        """Start a session for a folder. Returns as soon as the work is queued.

        Building an Agent takes tens of seconds (model preload, MCP servers), so
        it happens on a worker thread and the browser follows the `opening` →
        `ready` events rather than holding a request open."""
        target = projects.scratch_dir() if scratch else Path(str(path or "")).expanduser()
        if not scratch:
            try:
                target = target.resolve()
            except OSError as exc:
                return {"ok": False, "error": f"Bad path: {exc}"}
            if not target.is_dir():
                return {"ok": False, "error": f"Not a folder: {target}"}
        with self._lock:
            if self.opening:
                return {"ok": False, "error": f"Already opening {self.opening}."}
            self.opening = str(target)
            self.error = ""
        self.bus.clear()  # the new workspace starts with a clean transcript
        self.bus.publish("opening", workspace=str(target), scratch=scratch)
        threading.Thread(
            target=self._open_worker, args=(target, resume, scratch, message), daemon=True
        ).start()
        return {"ok": True, "workspace": str(target)}

    def _open_worker(
        self, target: Path, resume: str | None, scratch: bool, message: str | None = None
    ) -> None:
        try:
            previous = self.session
            if previous is not None:
                # Keep the models loaded: the next agent adopts the running server.
                previous.shutdown(stop_models=False)
            if not resume:
                # A fresh session will autosave over this folder's snapshot, so
                # put the previous conversation somewhere it survives.
                projects.archive_autosave(target)
            overrides = dict(self.defaults, workspace=str(target))
            tier = self.tier_for(scratch=scratch, resume=resume)
            if tier:
                overrides["default_tier"] = tier
            session = UiSession(self.bus, overrides)
            session.start()
            with self._lock:
                self.session = session
                self.opening = ""
            if resume:
                try:
                    session.resume(resume)
                except Exception as exc:
                    self.bus.publish(
                        "line", text=f"Could not resume: {exc}", tone="error"
                    )
            self.bus.publish("opened", scratch=scratch, **self.snapshot())
            if message:
                # Typed on the home screen before there was anywhere to run it.
                # Submitted after `opened` so the browser is already showing the
                # transcript when the message lands in it.
                session.submit(message)
        except Exception as exc:
            with self._lock:
                self.opening = ""
                self.session = None
                self.error = f"{type(exc).__name__}: {exc}"
            self.bus.publish("open_failed", error=self.error, home=self.home())

    def close(self) -> dict[str, Any]:
        """Leave the workspace and go back to the home screen."""
        with self._lock:
            session = self.session
            self.session = None
        if session is not None:
            session.shutdown(stop_models=False)
        self.bus.clear()
        self.bus.publish("home", home=self.home())
        return {"ok": True}

    def shutdown(self) -> None:
        session = self.session
        self.session = None
        if session is not None:
            session.shutdown(stop_models=True)

    # -- settings ---------------------------------------------------------
    # The slash command each setting is expressed as, in the order they must run
    # (leaving plan mode before setting a permission mode).
    def _commands_for(self, changes: dict[str, str]) -> list[str]:
        commands: list[str] = []
        mode = changes.get("mode")
        if mode == "plan":
            commands.append("/plan on")
        elif mode:
            commands += ["/plan off", f"/mode {mode}"]
        if changes.get("effort"):
            commands.append(f"/effort {changes['effort']}")
        if changes.get("tier"):
            commands.append(f"/tier {changes['tier']}")
        if changes.get("routing"):
            commands.append(f"/route {changes['routing']}")
        return commands

    def apply(self, changes: dict[str, str]) -> dict[str, Any]:
        """Apply settings to the open session *and* to what opens next.

        One call for both, because the two drifting apart is exactly the
        confusion this replaces: a change made in a session used to vanish the
        next time one started, and a change made without a session never reached
        the one already running."""
        clean: dict[str, str] = {}
        for key, value in (changes or {}).items():
            if not value:
                continue
            result = self.set_pending(str(key), str(value))
            if not result.get("ok"):
                return result
            clean[str(key)] = str(value)
        if not clean:
            return {"ok": False, "error": "nothing to apply"}

        state = None
        session = self.session
        if session is not None:
            with session.agent.io_lock:
                for command in self._commands_for(clean):
                    loca_cli._slash(session.agent, command)
            state = session.state()
            self.bus.publish("state", state=state)
        return {"ok": True, "applied": clean, "state": state, "home": self.home()}

    # -- models -----------------------------------------------------------
    def _config(self) -> Any:
        """The config the model panel should describe: the open session's, or
        what the next one would be built with."""
        if self.session is not None:
            return self.session.config
        return load_config(self.defaults)

    def models(self) -> dict[str, Any]:
        payload = model_admin.catalogue(self._config())
        payload["download"] = self.downloads.state()
        return payload

    def search_models(self, repo: str) -> dict[str, Any]:
        return model_admin.search(repo)

    def download_model(self, repo: str, file: str = "") -> dict[str, Any]:
        return self.downloads.start(repo, file, self._config().models_dir)

    def cancel_download(self) -> dict[str, Any]:
        return self.downloads.cancel()

    def remove_model(self, path: str) -> dict[str, Any]:
        result = model_admin.remove(path, self._config().models_dir)
        if result.get("ok"):
            result["models"] = self.models()
            self.bus.publish("models_changed")
        return result

    def assign_model(self, tier: str, path: str) -> dict[str, Any]:
        result = model_admin.assign(tier, path, self._config().models_dir)
        if not result.get("ok"):
            return result
        session = self.session
        if session is not None and path:
            # Take effect now rather than at the next launch: point the tier at
            # the file and start loading it.
            try:
                from localagent.localmodels import discover

                wanted = str(Path(path).expanduser().resolve())
                for local in discover(session.config.models_dir):
                    if str(Path(local.path).resolve()) == wanted:
                        with session.agent.io_lock:
                            session.agent.use_local_model(local, tier)
                        break
            except Exception as exc:
                result["warning"] = f"pinned, but could not load it now: {exc}"
            self.bus.publish("state", state=session.state())
        result["models"] = self.models()
        self.bus.publish("models_changed")
        return result

    # -- standing instructions --------------------------------------------
    def instructions(self) -> dict[str, Any]:
        session = self.session
        workspace = str(session.agent.workspace) if session else ""
        memory_file = session.config.memory_file if session else "AGENTS.md"
        return instructions.read_all(workspace or None, memory_file)

    def save_instructions(self, scope: str, text: str) -> dict[str, Any]:
        session = self.session
        workspace = str(session.agent.workspace) if session else ""
        memory_file = session.config.memory_file if session else "AGENTS.md"
        result = instructions.write(scope, text, workspace or None, memory_file)
        if result.get("ok") and session is not None:
            # The memory is read when the system prompt is built, so a live
            # session needs it rebuilt or the edit only lands on the next one.
            try:
                with session.agent.io_lock:
                    session.agent.refresh_system()
                session.console.print(
                    f"[dim](reloaded instructions from {result['path']})[/dim]"
                )
            except Exception as exc:
                result["warning"] = f"saved, but could not reload: {exc}"
        result["layers"] = self.instructions()
        return result

    # -- attaching files ----------------------------------------------------
    def files(self, query: str = "") -> dict[str, Any]:
        """Candidates for an ``@`` mention, relative to where the message will
        run: the open workspace, or the scratch space a first message opens."""
        session = self.session
        base = session.agent.workspace if session else projects.scratch_dir(create=False)
        return projects.files(base, query)

    # -- conversations ----------------------------------------------------
    def new_conversation(self) -> dict[str, Any]:
        """Start a fresh conversation in the open workspace, keeping this one.

        ``/clear`` on its own would lose the thread: the autosave is per project
        and the next turn overwrites it. So the current conversation is flushed
        and archived first, then cleared through the normal queue — which also
        means it waits its turn rather than cutting into one."""
        session = self.session
        if session is None:
            return {"ok": False, "error": "No workspace is open."}
        # The archiving happens when the clear actually runs, on the worker: done
        # here, ahead of a turn still in flight, the copy would miss that turn.
        return {"ok": True, **session.new_chat()}

    def conversations(self) -> list[dict[str, Any]]:
        if self.session is None:
            return []
        return projects.conversations(self.session.agent.workspace)

    def forget(self, path: str = "", conversation: str = "") -> dict[str, Any]:
        """Remove a project or a single conversation from the sidebar."""
        if conversation:
            # Deleting the conversation on screen must also close it, or the next
            # autosave writes it straight back and a reload shows a chat the
            # sidebar says does not exist.
            session = self.session
            live = session is not None and session.is_conversation(conversation)
            if live and not session.discard():
                return {"ok": False, "error": "A turn is running — interrupt it first."}
            ok = projects.forget_conversation(conversation)
            if not ok and not live:
                return {"ok": False, "error": "not found"}
            return {"ok": True, "closed": live, "home": self.home()}
        if not path:
            return {"ok": False, "error": "nothing to forget"}
        # Forgetting the workspace you are in is the ordinary case — it is the
        # one in front of you. Close it rather than refusing, since the session
        # would otherwise write a fresh snapshot and bring it straight back.
        open_here = self.session is not None and str(self.session.agent.workspace) == path
        if open_here and self.session.busy:
            return {"ok": False, "error": "A turn is running — interrupt it first."}
        removed = projects.forget_project(path)
        if open_here:
            self.close()
        return {"ok": True, "removed": removed, "closed": open_here, "home": self.home()}

    def resume(self, path: str) -> dict[str, Any]:
        if self.session is None:
            return {"ok": False, "error": "No workspace is open."}
        try:
            message = self.session.resume(path)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"ok": True, "message": message}
