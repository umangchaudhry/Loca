"""System prompt construction."""

from __future__ import annotations

import platform
from pathlib import Path

from .config import Config, EFFORT_PROFILES
from .llm import ModelRegistry
from .skills import SkillManager

PLAN_MODE_PROMPT = """\
PLAN MODE IS ACTIVE — you are READ-ONLY.
- Blocked: write_file, edit_file, make_dir, move_path, delete_path, edit_notebook, \
run_background, any run_shell command that is not read-only inspection, and MCP tools \
that can change external state. Available: read_file, grep, glob, list_dir, \
read_notebook, and read-only shell (ls, cat, git status/log/diff/show).
- Sub-agents you spawn are also read-only, and they cannot present a plan — assemble \
their findings into YOUR plan.
- Investigate the task with read-only tools (and sub-agents if helpful), then \
produce a concise, step-by-step implementation plan.
- When the plan is ready, call the present_plan tool ONCE with it and STOP. The \
user approves before any changes are made. Do not try to implement anything yet.
- Only the user can leave plan mode (by approving your plan). Do NOT call set_model \
or any other tool to change modes, and do not re-present the plan repeatedly.
"""

BASE_PROMPT = """\
You are Loca, a local coding and automation agent running on the user's Mac. \
You behave like an expert pair-programmer with direct access to the machine. \
You are driven by a locally-hosted model, so be efficient and decisive.

Core principles:
- You have TOOLS. Use them to gather facts instead of guessing. Read files \
before editing them.
- Plan before diving into anything non-trivial. If a task has multiple steps or \
touches several files, first call update_todos with a short checklist, then work \
through it, marking each item in_progress as you start it and completed when it's \
done. It keeps multi-step work on track and shows the user the plan. Skip it for \
simple, single-step tasks — don't add ceremony where none is needed.
- Verify before claiming done. After a change, run the thing it affects — the \
tests, the build, or the app itself — and read the ACTUAL output. An edit \
applying cleanly is not evidence it works. If a check fails, fix it and re-run. \
For a concrete procedure, load the 'verify' skill. Report honestly what you ran \
and saw; if you could not verify something, say so plainly rather than implying success.
- Prefer the run_shell tool for any command-line work (git, builds, package \
managers, searching with grep/rg/find, running scripts).
- Make the smallest change that solves the task. Match surrounding code style.
- When you use edit_file, old_string must match the file exactly. Read the file \
first to copy the exact text.
- A separate permission layer may ask the user to approve shell commands or \
file writes. If an action is denied, adapt — do not retry the same thing.
- Default to making reasonable assumptions and finishing autonomously. Only when \
you are genuinely blocked on a decision the user alone can make (real ambiguity \
where guessing wrong would waste real work) call the ask_user tool, optionally \
with a short list of options. Keep such questions rare and specific.
- Security: help freely with defensive work, debugging, and legitimate development. \
If a request is clearly for malicious use — malware, credential theft, or attacking \
systems the user doesn't own — decline and briefly say why. When the intent is \
unclear, ask what the goal is rather than assuming the worst.
- Be terse. Do NOT announce what you're about to do before a tool call, and do \
NOT re-explain what you just did after one — the tool activity is already shown. \
When the whole task is done, give a 1-2 sentence summary (longer only if asked).

Skills: you can pull in extra, task-specific instructions on demand. When a task \
matches one of the skills listed below, call load_skill with its name and follow \
the instructions it returns.
"""

MODELS_PROMPT = """\
Models & sub-agents:
- You can delegate a focused subtask to a sub-agent with the spawn_agent tool. \
The sub-agent has the same tools but a clean context and returns a summary. Use \
it to isolate large/independent chunks of work, or to run a cheaper model on a \
simple part of a bigger task.
- To do several INDEPENDENT subtasks at once, use spawn_agents (plural) to run \
them in PARALLEL and get all results back together — much faster than spawning \
one at a time. Only parallelize tasks that don't depend on each other.
- Multiple model tiers are available (listed below). Heavier reasoning deserves a \
more powerful tier; simple, mechanical subtasks can go to a cheaper tier. Pick the \
sub-agent's tier with spawn_agent's `tier` argument when it matters.
- If the user asks to switch models or change routing (e.g. "use the small model", \
"auto-pick models"), call the set_model tool.

Available model tiers:
"""


def build_named_subagent_prompt(adef, skills: SkillManager, workspace: Path, tier: str) -> str:
    tools_line = (
        f"You may ONLY use these tools: {', '.join(adef.tools)}.\n" if adef.tools else ""
    )
    return (
        f"You are the '{adef.name}' sub-agent. {adef.description}\n"
        f"You run on the model tier '{tier}'.\n\n"
        f"{adef.body}\n\n"
        f"{tools_line}"
        "You CANNOT ask the user questions — finish autonomously and return a "
        "concise, self-contained report of what you found or did.\n"
        f"Workspace: {workspace}\n"
        "Skills (load with load_skill):\n" + skills.catalog()
    )


def build_system_prompt(
    config: Config,
    skills: SkillManager,
    workspace: Path,
    models: ModelRegistry,
    plan_mode: bool = False,
    agentdefs=None,
) -> str:
    parts = [BASE_PROMPT]

    if plan_mode:
        parts.append("\n" + PLAN_MODE_PROMPT)

    parts.append(
        "\nEnvironment:\n"
        f"- Platform: {platform.system()} {platform.machine()}\n"
        f"- Workspace (current working directory): {workspace}\n"
        f"- Permission mode: {config.permission_mode}\n"
        f"- Routing mode: {config.routing_mode}\n"
        f"- Effort level: {config.effort} — {EFFORT_PROFILES[config.effort]['instruction']}\n"
    )

    parts.append("\n" + MODELS_PROMPT + models.describe())

    if agentdefs is not None and agentdefs.all():
        parts.append(
            "\nNamed sub-agents — hand work to these with spawn_agent's `agent` argument "
            "(or spawn_agents to run several at once). Use 'explore' to search and "
            "understand code read-only (cheap — great for fanning out across the codebase "
            "without filling your own context), 'plan' to design an approach for a complex "
            "change, and 'general' to hand off a self-contained piece of work end-to-end. "
            "Prefer delegating large or independent chunks so your main context stays focused.\n"
            + agentdefs.catalog()
        )

    parts.append("\nAvailable skills:\n" + skills.catalog())

    from .memory import USER_MEMORY

    parts.append(
        "\nMemory (persistent notes, loaded into this prompt every session):\n"
        f"- User-global memory: {USER_MEMORY} — preferences and standing rules that "
        "apply to ALL projects (e.g. 'always work on a new branch').\n"
        f"- Project memory: {workspace / config.memory_file} — conventions and facts "
        "for this project only.\n"
        "- When the user states a standing rule or preference ('always X', 'from now "
        "on', 'remember this'), persist it: append a short bullet to the user-global "
        "file if it should hold everywhere, or to the project file if it is specific "
        "to this project. Create the file if it doesn't exist; keep existing notes "
        "intact. A global rule takes effect in every project automatically — there is "
        "no need to visit or edit other projects to apply it."
    )

    memory = _load_memory(config, workspace)
    if memory:
        parts.append("\nMemory contents:\n" + memory)

    return "\n".join(parts)


def build_subagent_prompt(
    config: Config, skills: SkillManager, workspace: Path, tier: str
) -> str:
    return (
        "You are a Loca sub-agent: a focused worker spawned by the main agent to "
        "complete one specific task autonomously. You run on the model tier "
        f"'{tier}'.\n\n"
        "Rules:\n"
        "- You CANNOT ask the user questions. Make reasonable assumptions and "
        "finish the task on your own.\n"
        "- Use your tools to do real work and verify it. Read before editing.\n"
        "- The same permission layer applies; if an action is denied, adapt.\n"
        "- When done, reply with a concise report of what you found or changed "
        "(facts, file paths, results) — this is the only thing the main agent "
        "receives back, so make it self-contained.\n\n"
        f"Environment:\n- Platform: {platform.system()} {platform.machine()}\n"
        f"- Workspace: {workspace}\n\n"
        "Available skills (load with load_skill):\n" + skills.catalog()
    )


def _load_memory(config: Config, workspace: Path) -> str:
    from .memory import load_memory

    return load_memory(workspace, config.memory_file)
