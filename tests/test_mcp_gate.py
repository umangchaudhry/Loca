"""MCP tools go through the permission layer like everything else.

They used to bypass it entirely — no permission check and no plan-mode check — even
though an MCP tool reaches outside the machine: issue trackers, databases, deploys.
Also covered: a dead server used to cost the model a full timeout on every later call,
forever, and a server that failed the handshake leaked its process.
"""

import sys
from types import SimpleNamespace

import pytest

from localagent.mcp import MCPManager


@pytest.fixture(autouse=True)
def _no_tty(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))


class StubClient:
    """Stands in for a running MCP server."""

    def __init__(self):
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, args))
        return "server result"


def _tool(manager, tdef, spec=None):
    return manager._make_tool("tracker", StubClient(), tdef, spec or {})


def _manager():
    from rich.console import Console
    import io

    return MCPManager({}, Console(file=io.StringIO()))


def test_a_writing_tool_is_blocked_in_plan_mode(make_agent):
    agent = make_agent(plan_mode=True, permission_mode="auto")
    tool = _tool(_manager(), {"name": "create_issue", "description": "Create an issue."})

    out = tool.run({"title": "bug"}, agent.registry.ctx)

    assert "Blocked" in out and "plan mode" in out


def test_a_read_only_tool_still_runs_in_plan_mode(make_agent):
    agent = make_agent(plan_mode=True, permission_mode="auto")
    tool = _tool(_manager(), {
        "name": "list_issues", "annotations": {"readOnlyHint": True},
    })

    out = tool.run({}, agent.registry.ctx)

    assert out == "server result"


def test_ask_mode_prompts_before_calling_an_mcp_tool(make_agent):
    agent = make_agent(permission_mode="ask")
    client = StubClient()
    tool = _manager()._make_tool("tracker", client, {"name": "create_issue"}, {})

    out = tool.run({"title": "bug"}, agent.registry.ctx)

    assert "Denied" in out  # prompt -> auto-denied, no tty
    assert client.calls == []  # and the server was never reached


def test_a_server_marked_read_only_by_config_is_allowed(make_agent):
    agent = make_agent(permission_mode="ask")
    tool = _tool(
        _manager(), {"name": "search"}, spec={"readonly_tools": ["search", "list"]}
    )

    assert tool.run({"q": "x"}, agent.registry.ctx) == "server result"


def test_a_deny_rule_blocks_an_mcp_tool(make_agent):
    agent = make_agent(permission_mode="auto", deny_rules=["mcp__tracker__*"])
    client = StubClient()
    tool = _manager()._make_tool("tracker", client, {"name": "delete_project"}, {})

    out = tool.run({}, agent.registry.ctx)

    assert "deny rule" in out
    assert client.calls == []


def test_auto_mode_allows_mcp_tools(make_agent):
    agent = make_agent(permission_mode="auto")
    tool = _tool(_manager(), {"name": "create_issue"})

    assert tool.run({"title": "bug"}, agent.registry.ctx) == "server result"


# --- dead-server handling ----------------------------------------------------

def test_a_dead_server_fails_fast_instead_of_waiting_for_the_timeout():
    from localagent.mcp import MCPClient

    client = MCPClient("tracker", "true", timeout=30)
    client.proc = SimpleNamespace(
        stdin=SimpleNamespace(write=lambda *a: None, flush=lambda: None),
        poll=lambda: 1,
        returncode=1,
    )

    with pytest.raises(RuntimeError, match="exited"):
        client.call("anything", {})
    assert client.dead is True

    # And every later call is immediate, not another timeout.
    with pytest.raises(RuntimeError, match="not running"):
        client.call("anything", {})


def test_a_failed_handshake_stops_the_process():
    from localagent.mcp import MCPClient

    stopped = []

    class Client(MCPClient):
        def _send(self, *a, **kw):
            raise TimeoutError("no response to initialize")

        def stop(self):
            stopped.append(True)

    client = Client("broken", "true")
    with pytest.raises(TimeoutError):
        client.start()

    assert stopped == [True]  # no leaked subprocess
