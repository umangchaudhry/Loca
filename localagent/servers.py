"""Managed local inference servers.

When a model tier sets ``gguf`` (a path to a .gguf file), Loca launches a
``llama-server`` (llama.cpp) subprocess for that tier, waits for it to finish
loading, and points the tier's client at it — so you can run Loca straight off
local model files with no separate server to start. Servers are started at
session startup for the tiers that fit in memory together (the model loads in
the background while the user types); any remaining tier starts lazily on
first use. All are stopped on exit.
"""

from __future__ import annotations

import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from rich.console import Console

from .config import Config, ModelSpec


def _free_port() -> int:
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


@dataclass
class _Server:
    proc: subprocess.Popen
    base_url: str
    port: int
    # Set once the health check passes (the model finished loading). A spawned-
    # but-not-ready server is one still loading its model in the background.
    ready: threading.Event = field(default_factory=threading.Event)


class LlamaServerManager:
    def __init__(self, config: Config, console: Console):
        self.config = config
        self.console = console
        self._servers: dict[str, _Server] = {}
        self._lock = threading.Lock()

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
        if kv and kv != "f16":
            cmd += ["-ctk", kv, "-ctv", kv]
        fa = (self.config.flash_attn or "auto").lower()
        if fa == "auto":
            fa = "on" if (kv and kv != "f16") else ""
        if fa in ("on", "off"):
            cmd += ["-fa", fa]
        if spec.mmproj:
            cmd += ["--mmproj", str(Path(spec.mmproj).expanduser())]
        cmd += list(self.config.llama_server_args) + list(spec.server_args or [])
        return cmd

    def start(self, tier: str, spec: ModelSpec) -> _Server:
        """Spawn (once) the llama-server for this tier WITHOUT waiting for the
        model to load — loading proceeds in the background. Used at startup so
        the model is (mostly) loaded by the time the first message arrives."""
        with self._lock:
            if tier in self._servers:
                return self._servers[tier]

            gguf = Path(spec.gguf).expanduser()
            if not gguf.is_file():
                raise RuntimeError(f"gguf for tier '{tier}' not found: {gguf}")
            port = spec.port or _free_port()
            cmd = self.build_command(spec, port)
            # Quiet by design: startup noise would fight the banner, and any
            # remaining wait happens while the "✻ Thinking…" spinner is up.
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except FileNotFoundError:
                raise RuntimeError(
                    f"'{self.config.llama_server_bin}' not found. Run `loca --setup-llama` "
                    "to download it (no Homebrew needed), or `brew install llama.cpp`, or "
                    "set llama_server_bin in loca.toml."
                )
            server = _Server(proc=proc, base_url=f"http://127.0.0.1:{port}/v1", port=port)
            self._servers[tier] = server
            return server

    def ensure(self, tier: str, spec: ModelSpec) -> str:
        """Start the server for this tier if needed, wait until its model is
        loaded, and return its base_url."""
        server = self.start(tier, spec)
        self._wait_ready(server, tier)
        return server.base_url

    def _wait_ready(self, server: _Server, tier: str) -> None:
        if server.ready.is_set():
            return
        deadline = time.time() + self.config.llama_server_timeout
        url = f"http://127.0.0.1:{server.port}/health"
        while time.time() < deadline:
            if server.proc.poll() is not None:
                self._drop(tier, server)  # so the next attempt respawns
                raise RuntimeError(
                    f"llama-server for '{tier}' exited (code {server.proc.returncode}) before "
                    "becoming ready. Check the binary, the gguf, and the args."
                )
            try:
                if httpx.get(url, timeout=2).status_code == 200:
                    server.ready.set()
                    return
            except Exception:
                pass
            time.sleep(0.5)
        self._drop(tier, server)
        server.proc.terminate()
        raise TimeoutError(
            f"llama-server for '{tier}' did not become ready within "
            f"{self.config.llama_server_timeout}s."
        )

    def _drop(self, tier: str, server: _Server) -> None:
        """Forget a failed server so a later request can respawn it."""
        with self._lock:
            if self._servers.get(tier) is server:
                del self._servers[tier]

    def describe(self) -> str:
        if not self._servers:
            return "(no managed llama-servers running)"
        return "\n".join(
            f"- {t}: {s.base_url}" + ("" if s.ready.is_set() else " (still loading)")
            for t, s in self._servers.items()
        )

    def stop(self, tier: str) -> None:
        """Stop the managed server for one tier (e.g. when switching its model)."""
        with self._lock:
            s = self._servers.pop(tier, None)
        if s is None:
            return
        try:
            s.proc.terminate()
            s.proc.wait(timeout=5)
        except Exception:
            try:
                s.proc.kill()
            except Exception:
                pass

    def stop_all(self) -> None:
        for s in self._servers.values():
            try:
                s.proc.terminate()
                s.proc.wait(timeout=5)
            except Exception:
                try:
                    s.proc.kill()
                except Exception:
                    pass
        self._servers = {}
