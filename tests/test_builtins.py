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
