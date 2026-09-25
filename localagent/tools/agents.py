"""Tools for sub-agents, model/effort control, plan presentation, and todos."""

from __future__ import annotations

from typing import Any

from rich.panel import Panel
from rich.prompt import Prompt
from rich.text import Text

from ..permissions import can_ask_user
from .base import Tool, ToolContext


def _spawn_agent(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.core is None:
        return "Error: sub-agents are not available in this context."
    task = args.get("task", "").strip()
    if not task:
        return "Error: 'task' is required."
    tier = args.get("tier") or None
    context = args.get("context")
    return ctx.core.run_subagent(task, tier=tier, context=context, agent=args.get("agent") or None)


def _spawn_agents(args: dict[str, Any], ctx: ToolContext) -> str:
    if ctx.core is None:
        return "Error: sub-agents are not available in this context."
    tasks = args.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return "Error: 'tasks' must be a non-empty list of {task, tier?, context?} objects."
    clean: list[dict[str, Any]] = []
    for t in tasks:
        if isinstance(t, dict) and t.get("task"):
            clean.append({"task": str(t["task"]), "tier": t.get("tier"),
                          "context": t.get("context"), "agent": t.get("agent")})
    if not clean:
        return "Error: no valid tasks (each needs a 'task' field)."
    return ctx.core.run_subagents(clean)


def _set_model(args: dict[str, Any], ctx: ToolContext) -> str:
    core = ctx.core
    cfg = ctx.config
    if core is None:
        return "Error: model configuration is not available in this context."
    wants_change = any(args.get(k) for k in ("default_tier", "routing_mode", "effort"))
    if wants_change and core.current_depth() > 0:
        return (
            "Error: sub-agents cannot change the session's model, routing, or effort — "
            "those belong to the main agent. Do the task on the tier you were given."
        )

    # No args => report current state. (`effort` counts: asking to change only the
    # effort used to fall into this branch and silently report state instead.)
    if not wants_change:
        return (
            f"default_tier={core.models.default_tier()}, "
            f"routing_mode={cfg.routing_mode}, "
            f"tiers=[{', '.join(core.models.tiers())}]"
        )

    changed = []
    new_tier = args.get("default_tier")
    if new_tier:
        if not core.models.has_tier(new_tier):
            return f"Unknown tier '{new_tier}'. Available: {', '.join(core.models.tiers())}"
        cfg.default_tier = new_tier
        core.main.tier = new_tier  # take effect immediately for the main agent
        changed.append(f"default_tier={new_tier}")

    new_mode = args.get("routing_mode")
    if new_mode:
        if new_mode not in ("manual", "auto"):
            return "routing_mode must be 'manual' or 'auto'."
        if new_mode == "auto" and len(core.models.tiers()) < 2:
            return "Cannot enable auto routing: only one model tier is configured."
        cfg.routing_mode = new_mode
        changed.append(f"routing_mode={new_mode}")

    new_effort = args.get("effort")
    if new_effort:
        try:
            core.set_effort(new_effort)
        except ValueError as exc:
            return str(exc)
        changed.append(f"effort={new_effort}")

    return "Updated: " + ", ".join(changed) if changed else "No changes."


def _present_plan(args: dict[str, Any], ctx: ToolContext) -> str:
    plan = args.get("plan", "").strip()
    if not plan:
        return "Error: 'plan' is required."
    # Approving a plan turns plan mode OFF for the whole session. A sub-agent must not
    # be able to do that: the user put the session in plan mode, and a delegated
    # worker presenting its own plan would unlock write access behind their back.
    if ctx.core is not None and ctx.core.current_depth() > 0:
        return (
            "Error: only the main agent may present a plan. Return your proposed plan "
            "as plain text in your report; the main agent will present it."
        )
    # Text(), not a bare string: Panel renders strings as Rich markup, so a plan
    # mentioning "[/yellow]" would raise instead of reaching the user.
    ctx.console.print(Panel(Text(plan), title="Proposed plan", border_style="green"))
    core = ctx.core
    if not can_ask_user():
        return (
            "Plan presented (non-interactive session). Not auto-executing — the user "
            "will review. Stop here."
        )
    from .. import repl  # arrow-key menu; suspend the Esc listener while it runs

    options = [
        "Yes — implement this plan",
        "No — let me give feedback to revise it",
        "No — keep planning",
    ]
    with repl.suspend_interrupt():
        choice = repl.select(ctx.console, "Approve this plan?", options)
    if choice == 0:
        if core is not None:
            core.set_plan_mode(False)
        ctx.console.print("[green]→ implementing[/green]")
        return "User APPROVED the plan. Plan mode is now OFF — implement the plan now, step by step."
    if choice == 1:
        with repl.suspend_interrupt():
            feedback = Prompt.ask("  Feedback").strip()
        if feedback:
            return (
                "User wants changes before approving. Stay in plan mode, revise the plan "
                f"accordingly, and present it again with present_plan. Feedback:\n{feedback}"
            )
    return (
        "User did NOT approve. Stay in plan mode (do not change settings or call set_model). "
        "Ask what they want different, then present a revised plan."
    )


def _ask_user(args: dict[str, Any], ctx: ToolContext) -> str:
    core = ctx.core
    question = (args.get("question") or "").strip()
    if not question:
        return "Error: 'question' is required."
    # Only the interactive main agent may ask; sub-agents run autonomously.
    if core is not None and core.current_depth() > 0:
        return (
            "Error: sub-agents cannot ask the user questions. Make a reasonable "
            "assumption and finish the task autonomously."
        )
    if not can_ask_user():
        return (
            "Cannot ask the user: this is a non-interactive session. Proceed with the "
            "most reasonable assumption and note it in your final answer."
        )

    raw_opts = args.get("options")
    options = (
        [str(o).strip() for o in raw_opts if str(o).strip()]
        if isinstance(raw_opts, list)
        else []
    )

    ctx.console.print(Panel(Text(question), title="Question for you", border_style="cyan"))
    from .. import repl  # arrow-key menu; suspend the Esc listener while prompting

    answer = ""
    if options:
        menu = options + ["✎ Other (type a custom answer)"]
        with repl.suspend_interrupt():
            choice = repl.select(ctx.console, "Choose an answer:", menu)
        if choice is None:
            return "The user dismissed the question without answering. Proceed with your best judgment."
        if choice < len(options):
            answer = options[choice]
            ctx.console.print(Text(f"→ {answer}", style="cyan"))
            return f"The user chose: {answer}"
        # "Other" selected — fall through to free-text entry.

    with repl.suspend_interrupt():
        answer = Prompt.ask("  Your answer").strip()
    if not answer:
        return "The user gave no answer. Proceed with your best judgment."
    return f"The user answered: {answer}"


def _update_todos(args: dict[str, Any], ctx: ToolContext) -> str:
    core = ctx.core
    if core is None:
        return "Error: todos unavailable in this context."
    if core.current_depth() > 0:
        return (
            "Error: the checklist belongs to the main agent — a sub-agent writing to it "
            "would erase the main plan. Summarize your progress in your final report."
        )
    items = args.get("todos")
    if not isinstance(items, list):
        return "Error: 'todos' must be a list of {content, status} objects."
    cleaned = []
    for it in items:
        if isinstance(it, dict) and it.get("content"):
            cleaned.append(
                {"content": str(it["content"]), "status": str(it.get("status", "pending"))}
            )
    core.todos = cleaned
    marks = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
    lines = [f"{marks.get(t['status'], '[ ]')} {t['content']}" for t in cleaned]
    rendered = "\n".join(lines) or "(empty)"
    ctx.console.print(Panel(Text(rendered), title="To-dos", border_style="blue"))
    return "Todos updated:\n" + rendered


TOOLS = [
    Tool(
        name="spawn_agent",
        description=(
            "Delegate a focused subtask to a fresh sub-agent that has the same tools "
            "but its own clean context. Use this to parallelize or isolate work (e.g. "
            "'explore the codebase and report the entry points', 'write and run tests "
            "for module X'). Optionally pin which model tier the sub-agent uses; if "
            "omitted, the router picks one based on the subtask. The sub-agent runs to "
            "completion and returns a text summary — it cannot ask the user questions."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Self-contained instructions for the sub-agent."},
                "tier": {"type": "string", "description": "Model tier to use (e.g. 'small' or 'large'). Optional."},
                "agent": {"type": "string", "description": "Name of a predefined named agent (see system prompt). Optional."},
                "context": {"type": "string", "description": "Relevant context to hand the sub-agent. Optional."},
            },
            "required": ["task"],
        },
        run=_spawn_agent,
    ),
    Tool(
        name="spawn_agents",
        description=(
            "Run MULTIPLE sub-agents in parallel and get all their results back together. "
            "Use this to fan out independent subtasks (e.g. investigate several modules at "
            "once, or run separate analyses) so they execute concurrently instead of one "
            "after another. Each task may pin its own model tier; omit it to let the router "
            "choose. Tasks must be independent — they run at the same time and share the "
            "filesystem. Returns a labelled section per sub-agent."
        ),
        parameters={
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "description": "The subtasks to run concurrently.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "task": {"type": "string", "description": "Self-contained instructions."},
                            "tier": {"type": "string", "description": "Model tier (e.g. 'small'/'large'). Optional."},
                            "agent": {"type": "string", "description": "Predefined named agent to use. Optional."},
                            "context": {"type": "string", "description": "Context for this sub-agent. Optional."},
                        },
                        "required": ["task"],
                    },
                }
            },
            "required": ["tasks"],
        },
        run=_spawn_agents,
    ),
    Tool(
        name="set_model",
        description=(
            "Change which model the agent uses, how it routes, or the effort level. "
            "Call this when the user asks to switch models (e.g. 'use the small model', "
            "'auto-pick models') or change effort (e.g. 'put more effort in', 'be quick'). "
            "Call with no arguments to report the current settings."
        ),
        parameters={
            "type": "object",
            "properties": {
                "default_tier": {"type": "string", "description": "Tier the main agent should use (e.g. 'small', 'large')."},
                "routing_mode": {"type": "string", "enum": ["manual", "auto"], "description": "'manual' = always use default_tier; 'auto' = pick per task."},
                "effort": {"type": "string", "enum": ["low", "medium", "high", "max"], "description": "Effort dial: low=cheap/fast, high/max=powerful/thorough."},
            },
        },
        run=_set_model,
    ),
    Tool(
        name="present_plan",
        description=(
            "Present a step-by-step implementation plan to the user for approval. Use this "
            "in plan mode once you've finished investigating. The user approves before any "
            "changes are made; on approval, plan mode is turned off so you can implement."
        ),
        parameters={
            "type": "object",
            "properties": {"plan": {"type": "string", "description": "The plan, as concise numbered steps."}},
            "required": ["plan"],
        },
        run=_present_plan,
    ),
    Tool(
        name="ask_user",
        description=(
            "Ask the user a clarifying question when you are genuinely blocked on a "
            "decision only they can make (ambiguous requirements, a missing choice, "
            "conflicting instructions). Prefer making a reasonable assumption and "
            "proceeding; use this only when guessing wrong would waste real work. "
            "Optionally pass a short list of options to choose from (the user can "
            "still type their own). Returns the user's answer. Not available to "
            "sub-agents or non-interactive sessions."
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "The question to ask the user."},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional answer choices; the user can still type a custom answer.",
                },
            },
            "required": ["question"],
        },
        run=_ask_user,
    ),
    Tool(
        name="update_todos",
        description=(
            "Maintain a visible task checklist for multi-step work. Pass the full list each "
            "time. Mark items 'pending', 'in_progress', or 'completed' as you go."
        ),
        parameters={
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string"},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                        },
                        "required": ["content", "status"],
                    },
                }
            },
            "required": ["todos"],
        },
        run=_update_todos,
    ),
]
