"""Minimal MCP (Model Context Protocol) client over stdio.

Launches configured MCP servers as subprocesses, performs the JSON-RPC
handshake, lists their tools, and exposes each as a Loca tool named
``mcp__<server>__<tool>``. MCP is an open, standard extensibility model — point
Loca at a filesystem/GitHub/Puppeteer/etc. MCP server and its tools appear in the
agent's toolbox.

Configure in loca.toml::

    [mcp_servers.filesystem]
    command = "npx"
    args = ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/dir"]

Transport: stdio (newline-delimited JSON-RPC 2.0). HTTP transport is not
implemented here.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import subprocess
import threading
from typing import Any

from rich.console import Console
from rich.markup import escape

from .tools.base import Tool, ToolContext

PROTOCOL_VERSION = "2024-11-05"


class MCPClient:
    def __init__(self, name: str, command: str, args=None, env=None, timeout: int = 30):
        self.name = name
        self.command = command
        self.args = list(args or [])
        self.env = env or {}
        self.timeout = timeout
        self.proc: subprocess.Popen | None = None
        # Set once the server is known to be gone, so later calls fail fast with a
        # useful message instead of blocking for `timeout` seconds each.
        self.dead = False
        self.tools: list[dict[str, Any]] = []
        self.resources: list[dict[str, Any]] = []
        self.prompts: list[dict[str, Any]] = []
        self._ids = itertools.count(1)
        self._pending: dict[int, tuple[threading.Event, dict]] = {}
        self._wlock = threading.Lock()

    def start(self) -> None:
        full_env = {**os.environ, **{k: str(v) for k, v in self.env.items()}}
        self.proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=full_env,
        )
        threading.Thread(target=self._read_loop, daemon=True).start()
        try:
            self._send("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "loca", "version": "0.1"},
            })
        except Exception:
            # A server that starts but fails the handshake used to leak its process
            # for the rest of the session (nothing referenced it to stop it).
            self.stop()
            raise
        self._send("notifications/initialized", {}, notify=True)
        result = self._send("tools/list", {})
        self.tools = (result or {}).get("tools", [])
        # Resources and prompts are optional capabilities — ignore if unsupported.
        try:
            self.resources = (self._send("resources/list", {}) or {}).get("resources", [])
        except Exception:
            self.resources = []
        try:
            self.prompts = (self._send("prompts/list", {}) or {}).get("prompts", [])
        except Exception:
            self.prompts = []

    def read_resource(self, uri: str) -> str:
        result = self._send("resources/read", {"uri": uri})
        parts = []
        for c in (result or {}).get("contents", []):
            if c.get("text") is not None:
                parts.append(c["text"])
            elif c.get("blob") is not None:
                parts.append(f"<binary {c.get('mimeType', 'data')} {len(c['blob'])} b64 chars>")
        return "\n".join(parts) or "(empty resource)"

    def get_prompt(self, name: str, arguments: dict | None = None) -> str:
        result = self._send("prompts/get", {"name": name, "arguments": arguments or {}})
        lines = []
        for m in (result or {}).get("messages", []):
            content = m.get("content", {})
            if isinstance(content, dict):
                text = content.get("text", "")
            elif isinstance(content, list):
                text = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            else:
                text = str(content)
            lines.append(text)
        return "\n\n".join(t for t in lines if t)

    def _read_loop(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            mid = msg.get("id")
            if mid is not None and mid in self._pending:
                event, box = self._pending[mid]
                box["resp"] = msg
                event.set()

    def _send(self, method: str, params: dict | None = None, notify: bool = False) -> Any:
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("MCP server not started")
        # Once the server is gone, stop paying its timeout on every later call: an
        # exited server used to cost the model 30s per tool call for the rest of the
        # session, silently, forever.
        if self.dead:
            raise RuntimeError(
                f"MCP server '{self.name}' is not running (it exited earlier this "
                "session). Restart Loca to reconnect it."
            )
        if self.proc.poll() is not None:
            self.dead = True
            raise RuntimeError(
                f"MCP server '{self.name}' exited (code {self.proc.returncode}). "
                "Its tools are unavailable for the rest of this session."
            )
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        event = box = mid = None
        if not notify:
            mid = next(self._ids)
            msg["id"] = mid
            event, box = threading.Event(), {}
            self._pending[mid] = (event, box)
        with self._wlock:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        if notify:
            return None
        if not event.wait(self.timeout):
            self._pending.pop(mid, None)
            if self.proc.poll() is not None:
                self.dead = True
            raise TimeoutError(f"MCP '{self.name}' {method} timed out")
        resp = box["resp"]
        self._pending.pop(mid, None)
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp.get("result")

    def call(self, tool_name: str, arguments: dict) -> str:
        result = self._send("tools/call", {"name": tool_name, "arguments": arguments})
        parts = []
        for item in (result or {}).get("content", []):
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(json.dumps(item))
        text = "\n".join(parts) or "(no content)"
        if (result or {}).get("isError"):
            return "MCP tool error: " + text
        return text

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


class MCPManager:
    def __init__(self, servers: dict[str, dict], console: Console):
        self.console = console
        self.specs = servers or {}
        self.clients: list[MCPClient] = []
        self._resources: dict[str, MCPClient] = {}  # uri -> client
        self._prompts: dict[str, tuple[MCPClient, dict]] = {}  # name -> (client, def)

    def start_all(self) -> list[Tool]:
        """Start every configured server and return proxy Tools for their tools."""
        tools: list[Tool] = []
        for name, spec in self.specs.items():
            if not isinstance(spec, dict) or not spec.get("command"):
                continue
            if spec.get("enabled", True) is False:
                continue
            client = MCPClient(name, spec["command"], spec.get("args"), spec.get("env"),
                               int(spec.get("timeout", 30)))
            try:
                client.start()
            except Exception as exc:
                self.console.print(
                    f"[red]MCP server '{escape(name)}' failed to start: "
                    f"{escape(str(exc))}[/red]"
                )
                continue
            self.clients.append(client)
            for tdef in client.tools:
                tools.append(self._make_tool(name, client, tdef, spec))
            for res in client.resources:
                if res.get("uri"):
                    self._resources.setdefault(res["uri"], client)
            for prm in client.prompts:
                if prm.get("name"):
                    self._prompts.setdefault(prm["name"], (client, prm))
            self.console.print(
                f"[dim]MCP '{name}': {len(client.tools)} tool(s), "
                f"{len(client.resources)} resource(s), {len(client.prompts)} prompt(s)[/dim]"
            )
        if self._resources:
            tools.extend(self._resource_tools())
        return tools

    # -- resources -------------------------------------------------------
    def _resource_tools(self) -> list[Tool]:
        def _list(args: dict, ctx: ToolContext) -> str:
            lines = []
            for c in self.clients:
                for r in c.resources:
                    lines.append(f"- {r.get('uri')} ({r.get('name', '?')}) — {r.get('description', '')}")
            return ctx.truncate("\n".join(lines) or "(no MCP resources)")

        def _read(args: dict, ctx: ToolContext) -> str:
            uri = args.get("uri", "")
            client = self._resources.get(uri)
            if client is None:
                for c in self.clients:  # fall back to any server that has it
                    if any(r.get("uri") == uri for r in c.resources):
                        client = c
                        break
            if client is None:
                return f"Error: no MCP resource with uri '{uri}'."
            try:
                return ctx.truncate(client.read_resource(uri))
            except Exception as exc:
                return f"Error reading resource {uri}: {exc}"

        return [
            Tool("list_mcp_resources", "List resources exposed by connected MCP servers.",
                 {"type": "object", "properties": {}}, _list),
            Tool("read_mcp_resource", "Read an MCP resource by its uri (see list_mcp_resources).",
                 {"type": "object", "properties": {"uri": {"type": "string"}}, "required": ["uri"]}, _read),
        ]

    # -- prompts ---------------------------------------------------------
    def prompt_names(self) -> list[str]:
        return list(self._prompts)

    def prompt_arguments(self, name: str) -> list[str]:
        entry = self._prompts.get(name)
        if entry is None:
            return []
        return [a.get("name") for a in entry[1].get("arguments", []) if a.get("name")]

    def render_prompt(self, name: str, arguments: dict | None = None) -> str | None:
        entry = self._prompts.get(name)
        if entry is None:
            return None
        client, _ = entry
        return client.get_prompt(name, arguments)

    def _make_tool(self, server: str, client: MCPClient, tdef: dict, spec: dict | None = None) -> Tool:
        tool_name = tdef["name"]
        full = f"mcp__{_safe(server)}__{_safe(tool_name)}"
        schema = tdef.get("inputSchema") or {"type": "object", "properties": {}}
        desc = tdef.get("description") or f"MCP tool '{tool_name}' from server '{server}'."
        # An MCP tool can do anything the server can — file changes, API writes,
        # deploys. Treat it as read-only only if the server says so (the spec's
        # readOnlyHint annotation) or the user listed it as such.
        declared = list((spec or {}).get("readonly_tools") or [])
        read_only = bool((tdef.get("annotations") or {}).get("readOnlyHint")) or (
            tool_name in declared
        )

        def run(
            args: dict, ctx: ToolContext, _client=client, _name=tool_name,
            _full=full, _ro=read_only,
        ) -> str:
            if ctx.permissions.plan_mode and not _ro:
                return (
                    f"Blocked: plan mode is read-only, and the MCP tool '{_name}' may "
                    "change state outside this machine. Use it after the plan is approved "
                    "(or mark it in readonly_tools for this server if it only reads)."
                )
            target = json.dumps(args, default=str)[:300]
            ok, reason = ctx.permissions.gate_tool(_full, target, read_only=_ro)
            if not ok:
                return reason or "Denied: the MCP tool was not called."
            try:
                return ctx.truncate(_client.call(_name, args))
            except Exception as exc:
                return f"Error calling MCP tool {_name}: {exc}"

        return Tool(name=full, description=desc, parameters=schema, run=run)

    def describe(self) -> str:
        if not self.clients:
            return "(no MCP servers connected)"
        lines = []
        for c in self.clients:
            lines.append(
                f"- {c.name}: tools=[{', '.join(t['name'] for t in c.tools)}]"
                f" resources={len(c.resources)} prompts=[{', '.join(p['name'] for p in c.prompts)}]"
            )
        return "\n".join(lines)

    def stop_all(self) -> None:
        for c in self.clients:
            c.stop()
        self.clients = []
