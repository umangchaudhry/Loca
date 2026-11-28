"""Managed local inference servers.

When a model tier sets ``gguf`` (a path to a .gguf file), Loca launches a
``llama-server`` (llama.cpp) subprocess for that tier, waits for it to finish
loading, and points the tier's client at it — so you can run Loca straight off
local model files with no separate server to start. Servers are started at
session startup for the tiers that fit in memory together (the model loads in
the background while the user types); any remaining tier starts lazily on
first use. All are stopped on exit.

Resilience responsibilities that live here:

* **Crash detection + bounded restart** — ``ensure()`` re-checks process
  liveness on every call; a server that died after becoming ready (usually the
  OS reclaiming memory) is restarted with backoff, and a crash loop stops with
  a message that names the likely cause.
* **The memory arbiter** — every spawn, from any path, passes through
  ``start()``, which sums the estimated bytes of live servers against the GPU
  budget and evicts an idle tier / shrinks the incoming context / refuses,
  in that order. The default tier always loads (it would on first use anyway).
* **Diagnosability** — each server logs to ``~/.loca/logs/<tier>.log``; errors
  carry the log tail; ``diagnostics()`` reports the full picture.
* **Orphan control** — servers are spawned in their own session and recorded
  under ``~/.loca/run/<port>.json``; ``reap_or_adopt()`` kills stale orphans
  and adopts healthy leftovers so a new Loca process pays no cold load.
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import httpx
from rich.console import Console

from . import hardware
from .config import Config, ModelSpec

_GB = 1024**3
_MIN_CTX = 8192          # refuse to shrink a context below this
_CTX_STEP = 4096         # shrunken contexts are rounded down to this
_DEFAULT_CTX = 4096      # llama-server's own default when -c is not passed
_LOG_TAIL_LINES = 30

LOG_DIR = Path.home() / ".loca" / "logs"
RUN_DIR = Path.home() / ".loca" / "run"


def _free_port() -> int:
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by someone else
        return True
    except Exception:
        return False


@dataclass
class _Server:
    proc: subprocess.Popen | None  # None for adopted servers we didn't spawn
    base_url: str
    port: int
    pid: int = 0
    # Set once the health check passes (the model finished loading). A spawned-
    # but-not-ready server is one still loading its model in the background.
    ready: threading.Event = field(default_factory=threading.Event)
    spec: ModelSpec | None = None       # the spec actually served (post-arbiter)
    effective_ctx: int = 0              # the -c we really passed (0 = server default)
    est_bytes: int = 0                  # the arbiter's cost estimate
    last_used: float = field(default_factory=time.monotonic)
    started: float = field(default_factory=time.time)
    adopted: bool = False               # found running, not spawned by us
    owned: bool = True                  # False => never stop it on exit

    def alive(self) -> bool:
        if self.proc is not None:
            return self.proc.poll() is None
        return bool(self.pid) and _pid_alive(self.pid)


class LlamaServerManager:
    # Bounded-restart policy: give up after this many post-ready crashes within
    # the window. Tests may shrink restart_backoff to keep themselves fast.
    max_crashes = 3
    crash_window = 600.0     # seconds
    restart_backoff = 1.0    # base seconds; doubles per recent crash
    idle_evict_seconds = 60.0  # a non-default tier idle this long may be evicted

    def __init__(self, config: Config, console: Console):
        self.config = config
        self.console = console
        self._servers: dict[str, _Server] = {}
        self._lock = threading.RLock()
        self._crashes: dict[str, list[float]] = {}   # tier -> post-ready crash times
        self._restarts: dict[str, int] = {}          # tier -> successful restarts
        self.log_dir = LOG_DIR
        self.run_dir = RUN_DIR
        self._atexit_registered = False

    # -- command construction ---------------------------------------------
    def _effective_cache_type(self) -> str:
        """The KV-cache type servers will actually run with. ``flash_attn="off"``
        cannot coexist with a quantized cache (llama.cpp refuses the combination),
        so that pairing falls back to f16."""
        kv = (self.config.kv_cache_type or "f16").lower()
        fa = (self.config.flash_attn or "auto").lower()
        if fa == "off" and kv != "f16":
            return "f16"
        return kv

    def build_command(self, spec: ModelSpec, port: int) -> list[str]:
        gguf = str(Path(spec.gguf).expanduser())
        # Resolve the binary: explicit path -> PATH -> ~/.loca/bin (auto-downloaded).
        from .provision import find_llama_server

        binary = find_llama_server(self.config.llama_server_bin) or self.config.llama_server_bin
        # --jinja enables OpenAI tool-calling; -ngl 99 offloads all layers to the
        # Apple GPU (Metal) — essential for usable speed on a 30B model. Both are
        # overridable via llama_server_args / server_args (llama.cpp takes the last).
        cmd = [binary, "-m", gguf,
               "--host", "127.0.0.1", "--port", str(port), "--jinja", "-ngl", "99"]
        if spec.ctx:
            cmd += ["-c", str(spec.ctx)]
        # Quantize the KV cache (default q8_0) to fit more context in memory, and turn
        # on flash attention (required for a quantized cache; "auto" => on when the cache
        # is quantized). Together these let a 30B+ model reach 128k on a Mac. Anything
        # appended later via llama_server_args / server_args still wins (llama.cpp takes
        # the last flag), so users can override.
        kv = (self.config.kv_cache_type or "f16").lower()
        fa = (self.config.flash_attn or "auto").lower()
        if fa == "off" and kv != "f16":
            # llama.cpp refuses a quantized KV cache without flash attention: that
            # command would never start. Honor the flash_attn choice, drop the quant.
            self.console.print(
                f"[yellow]kv_cache_type={kv!r} requires flash attention; "
                "flash_attn=\"off\" forces an f16 KV cache for this server "
                "(less context will fit).[/yellow]"
            )
            kv = "f16"
        if kv and kv != "f16":
            cmd += ["-ctk", kv, "-ctv", kv]
        if fa == "auto":
            fa = "on" if (kv and kv != "f16") else ""
        if fa in ("on", "off"):
            cmd += ["-fa", fa]
        if spec.mmproj:
            cmd += ["--mmproj", str(Path(spec.mmproj).expanduser())]
        # Models whose attention takes llama.cpp's dense-bias path (Inkling 2) build
        # a compute buffer of n_ctx x n_ubatch x n_head floats; a smaller micro-batch
        # is what keeps it in memory (hardware.dense_bias_bytes_per_token).
        from . import ggufmeta

        ub = hardware.dense_bias_ubatch(ggufmeta.model_meta(gguf))
        if ub:
            cmd += ["-ub", str(ub)]
        cmd += list(self.config.llama_server_args) + list(spec.server_args or [])
        return cmd

    # -- memory arbiter -----------------------------------------------------
    def _default_tier(self) -> str:
        return self.config.default_tier or "default"

    def _swa_full(self, spec: ModelSpec) -> bool:
        """Will this server run with a full-size sliding-window cache? Loca never
        passes ``--swa-full``, but a user can through ``llama_server_args`` or a
        tier's ``server_args`` — and then a gpt-oss/Gemma model costs about twice
        what the sliding-window-aware estimate says."""
        return hardware.swa_full_requested(
            list(self.config.llama_server_args) + list(spec.server_args or [])
        )

    def _ubatch(self, spec: ModelSpec) -> int | None:
        """A ``-ub`` the user passes for this server, which overrides Loca's own and
        changes what a dense-bias model costs (hardware.ubatch_requested)."""
        return hardware.ubatch_requested(
            list(self.config.llama_server_args) + list(spec.server_args or [])
        )

    def _cost_of(self, spec: ModelSpec, ctx: int) -> int:
        gguf = Path(spec.gguf).expanduser()
        try:
            model_bytes = gguf.stat().st_size
        except OSError:
            model_bytes = 0
        bpt, _native = hardware.model_kv_profile(
            gguf, self._effective_cache_type(), self._swa_full(spec), self._ubatch(spec)
        )
        return hardware.server_bytes(model_bytes, ctx or _DEFAULT_CTX, bpt)

    def estimate_bytes(self, spec: ModelSpec) -> int:
        """What a server for ``spec`` will cost in GPU memory (weights + KV cache
        at its configured context + compute buffers), priced exactly as the
        arbiter prices it. Startup preloading uses this so the two never
        disagree about what fits."""
        return self._cost_of(spec, spec.ctx or _DEFAULT_CTX)

    def _used_bytes_locked(self, excluding: str) -> int:
        return sum(
            s.est_bytes
            for t, s in self._servers.items()
            if t != excluding and s.alive()
        )

    def _stop_server(self, s: _Server) -> None:
        """Terminate one server process (no bookkeeping). Never raises."""
        if not s.owned:
            return  # adopted from a still-living owner: not ours to kill
        try:
            if s.proc is not None:
                s.proc.terminate()
                s.proc.wait(timeout=5)
            elif s.pid:
                os.kill(s.pid, signal.SIGTERM)
        except Exception:
            try:
                if s.proc is not None:
                    s.proc.kill()
                elif s.pid:
                    os.kill(s.pid, signal.SIGKILL)
            except Exception:
                pass

    def _evict_locked(self, tier: str, s: _Server, reason: str = "idle") -> None:
        """Unload a resident model to free memory. It reloads on its next use."""
        self._servers.pop(tier, None)
        self._remove_run_file(s.port)
        self._stop_server(s)
        self.console.print(
            f"[dim](unloaded the '{tier}' model to free memory — {reason}; "
            "it reloads when next used)[/dim]"
        )

    def _admit_locked(self, tier: str, spec: ModelSpec) -> tuple[ModelSpec, int]:
        """The memory arbiter. Decide, BEFORE any spawn, whether this server fits
        beside what is already resident: (a) evict an idle non-default tier (LRU),
        (b) shrink the incoming context to what fits, (c) refuse with a clear
        error. Servers we don't own (another live Loca's) are never victims:
        "evicting" one would only forget it while its memory stayed in use, and
        the spawn that follows would run the GPU out of memory. The default tier always proceeds — it would load on first use
        anyway. Returns (possibly ctx-reduced copy of spec, estimated bytes)."""
        budget = hardware.gpu_budget_bytes()
        ctx = spec.ctx or _DEFAULT_CTX
        cost = self._cost_of(spec, ctx)
        default = self._default_tier()

        def fits() -> bool:
            return self._used_bytes_locked(tier) + cost <= budget

        if fits():
            return spec, cost

        # (a) Evict idle non-default tiers, least-recently-used first.
        now = time.monotonic()
        victims = sorted(
            (
                (t, s)
                for t, s in self._servers.items()
                if t not in (tier, default)
                and s.owned
                and s.alive()
                and s.ready.is_set()
                and now - s.last_used > self.idle_evict_seconds
            ),
            key=lambda item: item[1].last_used,
        )
        for t, s in victims:
            self._evict_locked(t, s, reason=f"unused for over {self.idle_evict_seconds:.0f}s")
            if fits():
                return spec, cost

        # (a2) Still short: evict a non-default tier even if it was used recently.
        # Two large models often cannot co-reside at all on a memory-bound Mac, and a
        # reload (~15s) is a far better answer than failing the turn the user asked for.
        for t, s in sorted(
            (
                (t, s)
                for t, s in self._servers.items()
                if t not in (tier, default) and s.owned and s.alive()
            ),
            key=lambda item: item[1].last_used,
        ):
            self._evict_locked(t, s, reason=f"'{tier}' is needed and they do not co-fit")
            if fits():
                return spec, cost

        # The default tier loads whatever happens — it would load on first use
        # anyway, and refusing it makes the session unusable. But it gets here only
        # after every OTHER tier has been evicted: the bypass used to sit above
        # (a2), so a resident small tier plus the default tier could both stay
        # loaded far over the budget (/doctor showed ~17.5 GB + ~33.6 GB against a
        # ~33.6 GB budget, both "ready"), which is exactly the thrash the arbiter
        # exists to prevent.
        if tier == default:
            return spec, cost

        # (b) Shrink the incoming context to what actually fits.
        if fits():
            return spec, cost
        gguf = Path(spec.gguf).expanduser()
        bpt, _native = hardware.model_kv_profile(
            gguf, self._effective_cache_type(), self._swa_full(spec), self._ubatch(spec)
        )
        base_cost = self._cost_of(spec, 0) - _DEFAULT_CTX * bpt  # weights + buffers
        headroom = budget - self._used_bytes_locked(tier) - base_cost
        fit_ctx = (int(headroom // bpt) // _CTX_STEP) * _CTX_STEP if headroom > 0 else 0
        if _MIN_CTX <= fit_ctx < ctx:
            self.console.print(
                f"[yellow]Model server '{tier}' starts with a reduced context "
                f"({fit_ctx:,} instead of {ctx:,} tokens) so it fits beside the "
                f"already-loaded model(s).[/yellow]"
            )
            shrunk = replace(spec, ctx=fit_ctx)
            return shrunk, self._cost_of(shrunk, fit_ctx)

        # (c) Last resort: make room by evicting the DEFAULT tier. It is the only
        # thing left, and it reloads on its next use — where refusing would leave the
        # requested tier permanently unreachable on this machine.
        for t, s in list(self._servers.items()):
            if t == tier or not s.owned or not s.alive():
                continue
            self._evict_locked(
                t, s, reason=f"'{tier}' was requested and nothing else can be freed"
            )
            if fits():
                return spec, cost
            headroom = budget - self._used_bytes_locked(tier) - base_cost
            fit_ctx = (int(headroom // bpt) // _CTX_STEP) * _CTX_STEP if headroom > 0 else 0
            if fit_ctx >= _MIN_CTX:
                shrunk = replace(spec, ctx=min(ctx, fit_ctx))
                return shrunk, self._cost_of(shrunk, shrunk.ctx)

        # (d) Refuse, naming what is in the way and by how much.
        resident = ", ".join(
            f"'{t}' (~{s.est_bytes / _GB:.1f} GB)"
            for t, s in self._servers.items()
            if t != tier and s.alive()
        ) or "(nothing)"
        shortfall = self._used_bytes_locked(tier) + cost - budget
        raise RuntimeError(
            f"Not enough memory to start the model server for tier '{tier}' "
            f"(~{cost / _GB:.1f} GB needed, ~{shortfall / _GB:.1f} GB over the "
            f"~{budget / _GB:.1f} GB GPU budget). Resident: {resident}. "
            f"Lower `ctx` for one of these tiers in loca.toml, or switch models "
            f"with /model to free the resident one."
        )

    # -- per-tier logs -------------------------------------------------------
    def _log_path(self, tier: str) -> Path:
        return self.log_dir / f"{tier}.log"

    def _rotate_log(self, tier: str) -> None:
        path = self._log_path(tier)
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            if path.exists():
                path.replace(path.with_suffix(".log.1"))
        except OSError:
            pass

    def _log_tail(self, tier: str, lines: int = _LOG_TAIL_LINES) -> str:
        try:
            text = self._log_path(tier).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        tail = text.splitlines()[-lines:]
        return "\n".join(tail)

    # -- run-file registry (orphan control) -----------------------------------
    def _run_file(self, port: int) -> Path:
        return self.run_dir / f"{port}.json"

    def _write_run_file(self, tier: str, server: _Server, spec: ModelSpec) -> None:
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._run_file(server.port).write_text(
                json.dumps(
                    {
                        "pid": server.pid,
                        "port": server.port,
                        "tier": tier,
                        "gguf": str(Path(spec.gguf).expanduser()),
                        "ctx": server.effective_ctx,
                        "owner": os.getpid(),
                        "started": server.started,
                    }
                ),
                encoding="utf-8",
            )
        except OSError:
            pass  # bookkeeping must never block a model from starting

    def _remove_run_file(self, port: int) -> None:
        try:
            self._run_file(port).unlink(missing_ok=True)
        except OSError:
            pass

    def _process_command(self, pid: int) -> str:
        """The command line of a live process (via ps). Used to guard against
        pid recycling before touching a process we think we know."""
        try:
            out = subprocess.run(
                ["ps", "-p", str(pid), "-o", "command="],
                capture_output=True, text=True, timeout=5,
            )
            return (out.stdout or "").strip()
        except Exception:
            return ""

    def _props(self, port: int) -> dict:
        try:
            resp = httpx.get(f"http://127.0.0.1:{port}/props", timeout=2)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
        return {}

    def _healthy(self, port: int) -> bool:
        try:
            return httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200
        except Exception:
            return False

    def reap_or_adopt(self) -> list[str]:
        """Reconcile leftover servers from previous Loca processes (crashed,
        `kill -9`-ed, or still running in another terminal).

        * stale run files (dead pid) are deleted
        * a live pid that is no longer a llama-server (pid recycled) — file deleted
        * a live llama-server that is HEALTHY and serving a configured tier's
          gguf is ADOPTED: marked ready so this session pays no cold load. We
          only take ownership (stop it on exit) if its original owner is gone.
        * anything else alive with a dead owner is an orphan burning memory: killed.

        Returns the tiers adopted.
        """
        adopted: list[str] = []
        try:
            run_files = sorted(self.run_dir.glob("*.json"))
        except OSError:
            return adopted
        specs = {
            t: s for t, s in (self.config.models or {}).items() if s.gguf
        }
        for f in run_files:
            try:
                info = json.loads(f.read_text(encoding="utf-8"))
                pid = int(info.get("pid") or 0)
                port = int(info.get("port") or 0)
            except (OSError, ValueError, TypeError):
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            if not pid or not port or not _pid_alive(pid):
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            cmdline = self._process_command(pid)
            if "llama-server" not in cmdline and str(info.get("gguf", "\0")) not in cmdline:
                # The pid was recycled by an unrelated process: never touch it.
                self._remove_run_file(port)
                continue
            owner = int(info.get("owner") or 0)
            owner_alive = bool(owner) and _pid_alive(owner)
            # A server this same process started (the web UI's previous session,
            # kept loaded across a workspace switch) is handed over, not borrowed:
            # its old manager is gone, so if we don't own it nobody can unload it.
            handed_over = owner == os.getpid()
            if self._healthy(port):
                model_path = str(self._props(port).get("model_path") or "")
                tier = next(
                    (
                        t
                        for t, s in specs.items()
                        if model_path
                        and Path(model_path) == Path(s.gguf).expanduser()
                    ),
                    None,
                )
                if tier and tier not in self._servers:
                    server = _Server(
                        proc=None,
                        base_url=f"http://127.0.0.1:{port}/v1",
                        port=port,
                        pid=pid,
                        spec=specs[tier],
                        effective_ctx=int(info.get("ctx") or 0),
                        est_bytes=self._cost_of(specs[tier], int(info.get("ctx") or 0)),
                        adopted=True,
                        owned=handed_over or not owner_alive,
                    )
                    server.ready.set()
                    with self._lock:
                        self._servers[tier] = server
                    if server.owned:
                        self._register_atexit()
                        self._write_run_file(tier, server, specs[tier])  # new owner
                    adopted.append(tier)
                    self.console.print(
                        f"[dim](adopted running model server for '{tier}' on "
                        f"port {port} — no reload needed)[/dim]"
                    )
                    continue
            if owner_alive and not handed_over:
                continue  # another Loca is (still) responsible for it; leave it be
            # A confirmed llama-server with no living owner and no use to us: reap.
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass
            self._remove_run_file(port)
        return adopted

    # -- lifecycle -------------------------------------------------------------
    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            self._atexit_registered = True
            atexit.register(self.stop_all)

    def start(self, tier: str, spec: ModelSpec) -> _Server:
        """Spawn (once) the llama-server for this tier WITHOUT waiting for the
        model to load — loading proceeds in the background. Used at startup so
        the model is (mostly) loaded by the time the first message arrives.

        Every spawn path funnels through here, so this is where the memory
        arbiter runs (see :meth:`_admit_locked`)."""
        with self._lock:
            existing = self._servers.get(tier)
            if existing is not None:
                if existing.alive():
                    return existing
                # Found dead here (e.g. a preloaded server that died before first
                # use): forget it so we respawn. Post-ready deaths are counted by
                # ensure()/restart(), which call through here after bookkeeping.
                self._servers.pop(tier, None)
                self._remove_run_file(existing.port)

            gguf = Path(spec.gguf).expanduser()
            if not gguf.is_file():
                raise RuntimeError(f"gguf for tier '{tier}' not found: {gguf}")

            spec, est = self._admit_locked(tier, spec)

            if spec.port:
                attached = self._attach_fixed_port(tier, spec, est)
                if attached is not None:
                    return attached
            port = spec.port or _free_port()
            cmd = self.build_command(spec, port)
            # Log llama-server's output per tier (rotating one generation) so a
            # startup failure or crash is diagnosable; first line = exact command.
            self._rotate_log(tier)
            log_handle = None
            try:
                log_handle = open(self._log_path(tier), "w", encoding="utf-8")
                log_handle.write(
                    f"# {time.strftime('%Y-%m-%d %H:%M:%S')} loca pid={os.getpid()}\n"
                    f"# {' '.join(cmd)}\n"
                )
                log_handle.flush()
            except OSError:
                log_handle = None  # fall back to discarding output
            sink = log_handle if log_handle is not None else subprocess.DEVNULL
            try:
                # start_new_session detaches the server from our terminal's
                # process group, so a Ctrl-C aimed at Loca doesn't kill a model
                # mid-load; the run file + reap_or_adopt() handle our own death.
                proc = subprocess.Popen(
                    cmd,
                    stdout=sink,
                    stderr=subprocess.STDOUT if log_handle is not None else subprocess.DEVNULL,
                    start_new_session=True,
                )
            except FileNotFoundError:
                raise RuntimeError(
                    f"'{self.config.llama_server_bin}' not found. Run `loca --setup-llama` "
                    "to download it (no Homebrew needed), or `brew install llama.cpp`, or "
                    "set llama_server_bin in loca.toml."
                )
            finally:
                if log_handle is not None:
                    log_handle.close()  # the child holds its own descriptor
            server = _Server(
                proc=proc,
                base_url=f"http://127.0.0.1:{port}/v1",
                port=port,
                pid=proc.pid,
                spec=spec,
                effective_ctx=spec.ctx or 0,
                est_bytes=est,
            )
            self._servers[tier] = server
            self._write_run_file(tier, server, spec)
            self._register_atexit()
            return server

    def _attach_fixed_port(self, tier: str, spec: ModelSpec, est: int) -> _Server | None:
        """With a user-pinned port, something may already be listening (typically
        another Loca instance's server). Never spawn on top of it: verify via
        /props that it serves OUR model and attach, or fail loudly — silently
        binding-failing while the health check greenlights a stranger's model is
        how requests end up answered by the wrong model."""
        if not self._healthy(spec.port):
            return None  # port free (or dead): spawn normally
        model_path = str(self._props(spec.port).get("model_path") or "")
        ours = Path(spec.gguf).expanduser()
        if model_path and Path(model_path) == ours:
            server = _Server(
                proc=None,
                base_url=f"http://127.0.0.1:{spec.port}/v1",
                port=spec.port,
                pid=0,
                spec=spec,
                effective_ctx=spec.ctx or 0,
                est_bytes=est,
                adopted=True,
                owned=False,  # someone else started it; never stop it on exit
            )
            server.ready.set()
            self._servers[tier] = server
            return server
        raise RuntimeError(
            f"Port {spec.port} (tier '{tier}') is already serving "
            f"{model_path or 'an unknown model'}, not {ours}. Stop that server or "
            f"change/remove `port` for this tier in loca.toml."
        )

    def ensure(self, tier: str, spec: ModelSpec) -> str:
        """Start the server for this tier if needed, wait until its model is
        loaded, and return its base_url. Re-checks liveness on every call: a
        server that died since it became ready is restarted (bounded)."""
        with self._lock:
            server = self._servers.get(tier)
        if server is not None and server.ready.is_set():
            if server.alive():
                server.last_used = time.monotonic()
                return server.base_url
            return self.restart(tier, spec, dead=server)
        server = self.start(tier, spec)
        self._wait_ready(server, tier)
        server.last_used = time.monotonic()
        return server.base_url

    def restart(self, tier: str, spec: ModelSpec, dead: _Server | None = None) -> str:
        """Bounded restart after a post-ready death. Exponential backoff between
        attempts; after ``max_crashes`` crashes inside ``crash_window`` seconds,
        stop retrying and explain the likely cause instead of thrashing."""
        now = time.monotonic()
        counted = True
        with self._lock:
            current = self._servers.get(tier)
            if current is not None and current is not dead:
                if current.alive() and current.ready.is_set():
                    return current.base_url  # another thread already restarted it
                counted = False  # a restart is underway; don't double-count the crash
            else:
                if dead is not None and self._servers.get(tier) is dead:
                    self._servers.pop(tier, None)
                    self._remove_run_file(dead.port)
                crashes = self._crashes.setdefault(tier, [])
                crashes.append(now)
                crashes[:] = [t for t in crashes if now - t <= self.crash_window]
            recent = len(self._crashes.get(tier, ()))
        if not counted:
            server = self.start(tier, spec)  # join the in-flight restart
            self._wait_ready(server, tier)
            server.last_used = time.monotonic()
            return server.base_url
        code = None
        if dead is not None and dead.proc is not None:
            code = dead.proc.poll()
        if recent >= self.max_crashes:
            tail = self._log_tail(tier)
            raise RuntimeError(
                f"The model server for tier '{tier}' has crashed {recent} times in "
                f"the last {int(self.crash_window // 60)} minutes"
                + (f" (last exit code {code})" if code is not None else "")
                + ". The most common cause is running out of memory: the model plus "
                f"its context no longer fit. Lower `ctx` for tier '{tier}' in "
                "loca.toml (or free memory by closing other apps), then retry."
                + (f"\n--- last lines of {self._log_path(tier)} ---\n{tail}" if tail else "")
            )
        self.console.print(
            f"[yellow]Model server for '{tier}' died"
            + (f" (exit code {code})" if code is not None else "")
            + f" — restarting ({recent}/{self.max_crashes} recent crashes)…[/yellow]"
        )
        delay = self.restart_backoff * (2 ** (recent - 1))
        if delay > 0:
            time.sleep(delay)
        server = self.start(tier, spec)
        self._wait_ready(server, tier)
        with self._lock:
            self._restarts[tier] = self._restarts.get(tier, 0) + 1
        server.last_used = time.monotonic()
        return server.base_url

    def mark_used(self, tier: str) -> None:
        """Record tier activity — the arbiter's LRU eviction is based on this."""
        with self._lock:
            server = self._servers.get(tier)
            if server is not None:
                server.last_used = time.monotonic()

    def resident_tiers(self) -> list[str]:
        """Tiers whose managed server is ready AND alive right now."""
        with self._lock:
            return [t for t, s in self._servers.items() if s.ready.is_set() and s.alive()]

    def restarts(self, tier: str) -> int:
        return self._restarts.get(tier, 0)

    def _wait_ready(self, server: _Server, tier: str) -> None:
        if server.ready.is_set():
            return
        deadline = time.time() + self.config.llama_server_timeout
        url = f"http://127.0.0.1:{server.port}/health"
        while time.time() < deadline:
            if server.proc is not None and server.proc.poll() is not None:
                self._drop(tier, server)  # so the next attempt respawns
                tail = self._log_tail(tier)
                raise RuntimeError(
                    f"llama-server for '{tier}' exited (code {server.proc.returncode}) before "
                    "becoming ready. Check the binary, the gguf, and the args."
                    + (f"\n--- last lines of {self._log_path(tier)} ---\n{tail}" if tail else "")
                )
            try:
                if httpx.get(url, timeout=2).status_code == 200:
                    server.ready.set()
                    return
            except Exception:
                pass
            time.sleep(0.5)
        self._drop(tier, server)
        if server.proc is not None:
            server.proc.terminate()
        tail = self._log_tail(tier)
        raise TimeoutError(
            f"llama-server for '{tier}' did not become ready within "
            f"{self.config.llama_server_timeout}s."
            + (f"\n--- last lines of {self._log_path(tier)} ---\n{tail}" if tail else "")
        )

    def _drop(self, tier: str, server: _Server) -> None:
        """Forget a failed server so a later request can respawn it."""
        with self._lock:
            if self._servers.get(tier) is server:
                del self._servers[tier]
                self._remove_run_file(server.port)

    def describe(self) -> str:
        with self._lock:
            items = list(self._servers.items())
        if not items:
            return "(no managed llama-servers running)"
        return "\n".join(
            f"- {t}: {s.base_url}" + ("" if s.ready.is_set() else " (still loading)")
            for t, s in items
        )

    def diagnostics(self) -> str:
        """A /doctor-style report: machine budget plus per-tier server state,
        with the log tail for anything that is not ready."""
        budget = hardware.gpu_budget_bytes()
        lines = [
            f"Machine: {hardware.total_ram_gb()} GB RAM · "
            f"GPU budget ~{budget / _GB:.1f} GB",
        ]
        with self._lock:
            items = list(self._servers.items())
        if not items:
            lines.append("Managed llama-servers: (none running)")
            return "\n".join(lines)
        lines.append("Managed llama-servers:")
        for tier, s in items:
            alive = s.alive()
            state = (
                "ready" if (alive and s.ready.is_set())
                else "loading" if alive
                else "DEAD"
            )
            ctx = s.effective_ctx or (s.spec.ctx if s.spec else 0)
            configured = s.spec.ctx if s.spec else 0
            ctx_note = f"{ctx or _DEFAULT_CTX:,}"
            if configured and s.effective_ctx and s.effective_ctx != configured:
                ctx_note += f" (reduced from {configured:,})"
            lines.append(
                f"- {tier}: {state} · pid {s.pid or '?'} · {s.base_url} · "
                f"ctx {ctx_note} · ~{s.est_bytes / _GB:.1f} GB · "
                f"restarts {self._restarts.get(tier, 0)}"
                + (" · adopted" if s.adopted else "")
            )
            if not (alive and s.ready.is_set()):
                tail = self._log_tail(tier, 15)
                if tail:
                    lines.append(f"  --- last lines of {self._log_path(tier)} ---")
                    lines.extend(f"  {line}" for line in tail.splitlines())
        return "\n".join(lines)

    def stop(self, tier: str) -> None:
        """Stop the managed server for one tier (e.g. when switching its model)."""
        with self._lock:
            s = self._servers.pop(tier, None)
        if s is None:
            return
        self._remove_run_file(s.port)
        self._stop_server(s)

    def stop_all(self) -> None:
        with self._lock:
            servers = dict(self._servers)
            self._servers = {}
        for s in servers.values():
            self._remove_run_file(s.port)
            self._stop_server(s)
