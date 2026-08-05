"""Built-in skills and named agents ship inside the package, so they're available in
ANY workspace (not just the Loca repo), and the system prompt advertises them.
"""


def test_builtin_skills_available_in_an_arbitrary_workspace(make_agent):
    # make_agent's workspace is a temp dir, not the repo — built-ins must still load.
    names = {s.name for s in make_agent().skills.all()}
    assert {"verify", "security-review", "document-codebase", "pr-review", "changelog"} <= names


def test_builtin_agents_load_with_the_right_tool_scoping(make_agent):
    agent = make_agent()
    defs = {a.name: a for a in agent.agentdefs.all()}
    assert {"explore", "plan", "general"} <= set(defs)

    # explore / plan are read-only: no shell, no file mutation.
    for ro in ("explore", "plan"):
        tools = defs[ro].tools
        assert tools is not None, f"{ro} should restrict its tools"
        for forbidden in ("run_shell", "write_file", "edit_file", "delete_path"):
            assert forbidden not in tools, f"{ro} must not have {forbidden}"
        assert "read_file" in tools and "grep" in tools

    # general is the full-toolset worker (no restriction).
    assert defs["general"].tools is None


def test_project_agent_overrides_a_builtin_by_name(make_agent, tmp_path):
    # A project .loca/agents/explore.md should win over the built-in explore.
    adir = tmp_path / ".loca" / "agents"
    adir.mkdir(parents=True)
    (adir / "explore.md").write_text(
        "---\nname: explore\ndescription: PROJECT OVERRIDE explorer\n---\nbody\n"
    )
    agent = make_agent()
    assert agent.agentdefs.get("explore").description == "PROJECT OVERRIDE explorer"


def test_system_prompt_advertises_agents_security_and_delegation(make_agent):
    sp = make_agent()._system()
    assert "explore" in sp and "plan" in sp and "general" in sp  # the named agents
    assert "delegat" in sp.lower()  # when-to-delegate guidance
    assert "malicious" in sp.lower()  # security principle


def test_builtin_agents_carry_report_contracts(make_agent):
    defs = {a.name: a for a in make_agent().agentdefs.all()}
    # explore returns structured findings the main agent can act on directly.
    assert "Findings:" in defs["explore"].body
    assert "Relevant files:" in defs["explore"].body
    assert "Open questions:" in defs["explore"].body
    # general reports what changed and how it was verified, and stays in its lane.
    for section in ("Changes:", "Verification:", "Assumptions:", "Not done:"):
        assert section in defs["general"].body
    assert "commit" in defs["general"].body  # no git state changes unless asked
    assert "nested sub-agents" in defs["general"].body


def test_claude_code_tool_names_map_to_loca_tools(make_agent, tmp_path):
    # An agent file authored for Claude Code must not end up tool-less.
    adir = tmp_path / ".loca" / "agents"
    adir.mkdir(parents=True)
    (adir / "reviewer.md").write_text(
        "---\nname: reviewer\ndescription: claude-authored\n"
        "tools: Read, Write, Edit, Grep, Glob, Bash, WebFetch, WebSearch, "
        "TodoWrite, Task, NotebookEdit, LS\n---\nbody\n"
    )
    adef = make_agent().agentdefs.get("reviewer")
    assert adef.tools == [
        "read_file", "write_file", "edit_file", "grep", "glob", "run_shell",
        "web_fetch", "web_search", "update_todos", "spawn_agent",
        "edit_notebook", "list_dir",
    ]


def test_unknown_tool_names_are_exposed_for_validation(make_agent, tmp_path):
    # The registry intersects the whitelist with real tools, so unknown names
    # silently vanish — unknown_tools() lets the caller warn instead.
    adir = tmp_path / ".loca" / "agents"
    adir.mkdir(parents=True)
    (adir / "odd.md").write_text(
        "---\nname: odd\ndescription: d\ntools: Read, FrobnicateCode\n---\nbody\n"
    )
    agent = make_agent()
    adef = agent.agentdefs.get("odd")
    known = set(agent.registry.names())
    assert adef.unknown_tools(known) == ["FrobnicateCode"]
    assert "read_file" in adef.tools  # the known one still mapped and survives
    # All-unknown is detectable: everything comes back, so the allowlist is empty.
    from localagent.agentdefs import AgentDef

    ghost = AgentDef(name="g", description="d", body="b", tools=["Nope", "AlsoNope"])
    assert set(ghost.unknown_tools(known)) == set(ghost.tools)
