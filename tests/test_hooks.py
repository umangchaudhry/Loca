"""Lifecycle hooks: real shell commands, safe defaults.

Hooks run with the parent environment (so ruff/npm/virtualenv hooks work), have
their output clipped before it reaches the model's context, and — for
PreToolUse only — fail CLOSED: a guard that times out or crashes blocks the
tool instead of silently disabling itself. Other events fail open so a slow
formatter can't wedge the session.
"""

import json
import types

from localagent.hooks import MAX_HOOK_OUTPUT, HookManager


def _manager(hooks, console, workspace, timeout=60):
    return HookManager(hooks, console, workspace, timeout=timeout)


# -- environment --------------------------------------------------------------

def test_hook_inherits_parent_environment(quiet_console, tmp_path, monkeypatch):
    # Real hooks need HOME, PATH, virtualenv vars, … — not a stripped-down env.
    monkeypatch.setenv("LOCA_TEST_CANARY", "canary-value")
    mgr = _manager(
        [{"event": "PostToolUse", "command": 'echo "home=$HOME canary=$LOCA_TEST_CANARY event=$LOCA_EVENT"'}],
        quiet_console, tmp_path,
    )
    out = mgr.run("PostToolUse", tool_name="edit_file", payload={"tool": "edit_file", "args": {}})
    assert "canary=canary-value" in out.output  # inherited from os.environ
    assert "home=/" in out.output  # HOME survives (absolute path)
    assert "event=PostToolUse" in out.output  # LOCA_* still layered on top


# -- output clipping -----------------------------------------------------------

def test_hook_output_is_clipped_head_and_tail(quiet_console, tmp_path):
    # ~200KB of output must not be fed into the model's context wholesale.
    mgr = _manager(
        [{"event": "PostToolUse", "command": "head -c 200000 /dev/zero | tr '\\0' x"}],
        quiet_console, tmp_path,
    )
    out = mgr.run("PostToolUse", tool_name="t", payload={})
    assert len(out.output) < MAX_HOOK_OUTPUT + 100  # ~4000 chars + the marker
    assert "hook output truncated" in out.output
    assert out.output.startswith("xxx") and out.output.endswith("xxx")  # head + tail kept


# -- PreToolUse fails closed ----------------------------------------------------

def test_pretooluse_timeout_blocks_the_tool(quiet_console, tmp_path):
    mgr = _manager(
        [{"event": "PreToolUse", "command": "sleep 5", "timeout": 1}],
        quiet_console, tmp_path,
    )
    out = mgr.run("PreToolUse", tool_name="run_shell", payload={"tool": "run_shell", "args": {}})
    assert out.blocked
    assert "sleep 5" in out.output  # names the offending hook command
    assert "fix or remove" in out.output.lower()


def test_other_events_fail_open_on_timeout(quiet_console, tmp_path):
    mgr = _manager(
        [{"event": "Stop", "command": "sleep 5", "timeout": 1}],
        quiet_console, tmp_path,
    )
    out = mgr.run("Stop", payload={"final": "done"})
    assert not out.blocked
    assert out.output == ""
    assert "Hook error" in quiet_console.file.getvalue()  # warned, not wedged


# -- blocking reasons accumulate -------------------------------------------------

def test_two_blocking_hooks_concatenate_reasons(quiet_console, tmp_path):
    mgr = _manager(
        [
            {"event": "PreToolUse", "command": "echo first reason; exit 1"},
            {"event": "PreToolUse", "command": "echo second reason >&2; exit 2"},
        ],
        quiet_console, tmp_path,
    )
    out = mgr.run("PreToolUse", tool_name="run_shell", payload={"tool": "run_shell", "args": {}})
    assert out.blocked
    assert "first reason" in out.output
    assert "second reason" in out.output


# -- event validation -------------------------------------------------------------

def test_event_name_matches_case_insensitively(quiet_console, tmp_path):
    mgr = _manager([{"event": "pretooluse", "command": "exit 1"}], quiet_console, tmp_path)
    assert not mgr.invalid
    assert mgr.hooks[0]["event"] == "PreToolUse"  # normalized to canonical casing
    out = mgr.run("PreToolUse", tool_name="x", payload={"tool": "x", "args": {}})
    assert out.blocked


def test_unknown_event_lands_in_invalid_with_reason(quiet_console, tmp_path):
    mgr = _manager([{"event": "OnSave", "command": "echo hi"}], quiet_console, tmp_path)
    assert mgr.hooks == []
    assert len(mgr.invalid) == 1
    entry, reason = mgr.invalid[0]
    assert entry["command"] == "echo hi"
    assert "OnSave" in reason and "PreToolUse" in reason  # names the valid events
    assert "OnSave" in mgr.describe()  # /hooks surfaces it


def test_missing_command_lands_in_invalid(quiet_console, tmp_path):
    mgr = _manager([{"event": "Stop"}], quiet_console, tmp_path)
    assert mgr.hooks == []
    assert mgr.invalid[0][1] == "missing 'command'"


# -- stdin payload contract --------------------------------------------------------

def test_stdin_payload_has_claude_compatible_and_legacy_keys(quiet_console, tmp_path):
    mgr = _manager([{"event": "PostToolUse", "command": "cat"}], quiet_console, tmp_path)
    out = mgr.run(
        "PostToolUse", tool_name="edit_file",
        payload={"tool": "edit_file", "args": {"path": "a.py"}, "result": "ok"},
    )
    data = json.loads(out.output)
    assert data["hook_event_name"] == "PostToolUse"  # Claude Code names
    assert data["tool_name"] == "edit_file"
    assert data["tool_input"] == {"path": "a.py"}
    assert data["tool"] == "edit_file"  # Loca's original keys kept
    assert data["args"] == {"path": "a.py"}
    assert data["result"] == "ok"


# -- wiring through Agent -----------------------------------------------------------

class _FakeClient:
    max_tokens = 8192

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        return types.SimpleNamespace(content="done.", tool_calls=None, finish_reason="stop")


def test_agent_passes_config_hook_timeout(make_agent):
    agent = make_agent(hook_timeout=7)
    assert agent.hooks.timeout == 7


def test_stop_hook_output_is_printed(make_agent):
    agent = make_agent(hooks=[{"event": "Stop", "command": "echo stop-hook-note"}])
    tier = agent.models.default_tier()
    agent.models._clients[tier] = _FakeClient()

    result = agent.run_turn("hi")

    assert result == "done."
    assert "stop-hook-note" in agent.console.file.getvalue()
