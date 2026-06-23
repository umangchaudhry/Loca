# Loca — a local, Claude-Code-like coding agent for your Mac

Loca turns a **locally-hosted LLM** into an agent that behaves like Claude Code:
it runs shell commands, reads and edits files, browses the web, loads task-specific
*skills*, spawns sub-agents, and remembers project context — all on your own
machine, with **no cloud API calls** and **no LM Studio or other apps to manage**.
You download a model file, drop it in a folder, and run `loca`.

```
   you ──► loca (this CLI) ──► llama.cpp llama-server ──► your local .gguf model(s)
              │                      ▲   (Loca starts & supervises this for you)
              │                      └── tiers: small / large (auto-router picks)
              ├─ run_shell        (CLI / git / builds / scripts)
              ├─ read/write/edit  (your files, with diff previews + permissions)
              ├─ web_fetch/search (optional, reaches the network)
              ├─ spawn_agent(s)   (delegate subtasks; parallel sub-agents)
              ├─ skills / memory  (markdown instructions + AGENTS.md context)
              ├─ MCP servers      (external tools, mcp__server__tool)
              └─ hooks / commands (lifecycle shell hooks; /slash commands)
```

The models folder (`~/.loca/models`) is the source of truth: **drop any `.gguf`
in it and Loca discovers it, applies the right sampling settings for that model
family, and lets you switch between models with `/model`.** Because the local-model
space moves fast, you stay in control of which models you run.

---

## Quickstart (Apple Silicon Mac)

```bash
git clone <your-fork-url> Loca && cd Loca

# 1. Install Loca + llama.cpp + the `loca` command (one command, re-runnable)
./install.sh

# 2. Download a model into ~/.loca/models (pick for your RAM; from Hugging Face)
loca --pull qwen3-coder-30b      # ~18 GB · best all-round, fits 32 GB+

# 3. Run it (in any project directory)
cd ~/code/my-project
loca
```

That's it — no LM Studio, no server to start, no config to write. On first message
Loca launches `llama-server` for the model, loads it onto the GPU, and starts working.

> **Prefer to bring your own model?** Skip step 2 and just drop any `.gguf` into
> `~/.loca/models`. Run `loca --models` to see what Loca found.

---

## First-time setup (detailed)

**Requirements:** macOS on Apple Silicon (M1–M4), Python 3.10+, and ~15–30 GB free
disk per model. [Homebrew](https://brew.sh) is used to install llama.cpp (the
installer falls back to instructions if it's missing).

`./install.sh` does four things, all reversible:

1. Creates an isolated Python venv at `local-agent/.venv` and installs the `loca`
   package into it (your system Python is untouched).
2. Installs **llama.cpp** via Homebrew — this provides `llama-server`, the engine
   that runs `.gguf` models. (Loca starts and stops it for you automatically.)
3. Symlinks `loca` into `~/.local/bin` so you can run it from any directory, like
   `claude`. If `~/.local/bin` isn't on your `PATH`, the installer tells you how to
   add it.
4. Creates the models folder `~/.loca/models`.

**Verify:**

```bash
loca --version
loca --models          # lists tiers + any .gguf files you've added
```

**To uninstall:** delete `~/.local/bin/loca`, the repo, and `~/.loca` (models,
sessions, global config).

**Don't want to use local models at all?** Loca is also a plain OpenAI-compatible
client. Point it at any endpoint (LM Studio, Ollama's `/v1`, vLLM, …) by setting
`base_url`/`model` in `loca.toml` — see [Configuration](#configuration).

---

## Models — what to download

You can run **any** GGUF model. These are the current researched recommendations
for an agentic coding CLI on Apple Silicon, chosen for **reliable tool-calling**
(the thing an agent lives or dies by) and coding ability. Download with
`loca --pull <name>`, or grab the `.gguf` yourself and drop it in `~/.loca/models`.

| Your Mac | Fast tier (`small`) | Primary tier (`large`) | `loca --pull` |
|---|---|---|---|
| **32 GB** | gpt-oss-20b · ~12 GB | Qwen3-Coder-30B-A3B `UD-Q4_K_XL` · ~17.7 GB | `gpt-oss-20b`, `qwen3-coder-30b` |
| **48 GB** ⭐ | gpt-oss-20b · ~12 GB | **Qwen3-Coder-30B-A3B `Q6_K` · ~25 GB** (or `UD-Q4_K_XL` ~17.7 GB) | `gpt-oss-20b`, `qwen3-coder-30b-q6` |
| **128 GB** | gpt-oss-20b / Qwen3-Coder-30B | gpt-oss-120b · MXFP4 ~63 GB | `gpt-oss-120b` |

**For this machine (48 GB):** `loca --pull qwen3-coder-30b` (the `UD-Q4_K_XL`, ~18 GB)
as your primary, plus `loca --pull gpt-oss-20b` as the fast tier. Step up to
`qwen3-coder-30b-q6` (~25 GB) for higher fidelity if you like.

**Why these:**

- **Qwen3-Coder-30B-A3B-Instruct** — a 30B-total / **3.3B-active** MoE, so it's fast
  for its size. The most reliable open tool-caller that fits ≤48 GB, with strong
  coding and 32k+ context. *Recommended primary.* Repo:
  [`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF).
- **gpt-oss-20b** — OpenAI's open 21B/3.6B-active MoE, native MXFP4 (~12 GB at any
  quant). Very fast; great cheap tier. Repo:
  [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF).
- **gpt-oss-120b** — 117B/5.1B-active MoE (~63 GB) for 128 GB machines. Strong, but
  see the caveat below.

### Apple Silicon memory math

macOS lets the GPU use **~75% of unified memory** by default (raise it with
`sudo sysctl iogpu.wired_limit_mb=<MB>`). Budget ≈ model weights + ~2.7 GB compute
buffers + KV cache (grows with context) + OS:

| RAM | ~GPU budget | Comfortable model+context |
|---|---|---|
| 32 GB | ~24 GB | ≤ ~18 GB weights (e.g. Qwen3-Coder Q4, gpt-oss-20b) |
| 48 GB | ~36 GB | ≤ ~30 GB (Qwen3-Coder Q6_K + headroom) |
| 128 GB | ~96 GB | ≤ ~70 GB (gpt-oss-120b) |

### Sampling is handled for you

Different families need very different sampling, and getting it wrong hurts quality.
Loca applies the right profile automatically based on the model's filename:

| Family | temperature | top_p | top_k | repeat_penalty |
|---|---|---|---|---|
| gpt-oss (Harmony) | 1.0 | 1.0 | – | **disabled (1.0)** |
| Qwen3 / Qwen3-Coder | 0.7 | 0.8 | 20 | 1.05 |
| Mistral / Devstral | 0.15 | 1.0 | – | 1.0 |

Override per tier in `loca.toml` if you want.

### Tool-calling reliability

Loca only works if the model's tool calls are parsed correctly. Two safeguards:

1. Loca starts `llama-server` with `--jinja` (required for OpenAI-style tool calls)
   and `-ngl 99` (full GPU offload).
2. Small local models occasionally emit a malformed tool call as plain text (e.g.
   Qwen3-Coder sometimes drops the `<tool_call>` wrapper, which the server can't
   parse). Loca includes a **recovery parser** that detects the common text formats
   (Qwen/Hermes XML, Hermes JSON, Mistral `[TOOL_CALLS]`) and reconstructs the call,
   so the agent loop keeps working instead of stalling.

### Caveats (this space moves fast)

- **gpt-oss-120b's agentic tool-calling is unverified** — its size/speed fit 128 GB,
  but its multi-step tool reliability wasn't confirmed. Qwen3-Coder-30B may remain
  the better *agent* even on a 128 GB machine.
- Recommendations date to research from late 2025 / 2026. Newer models (GLM-4.x,
  Qwen3-Coder-Next, Devstral 2) are credible upgrades worth re-checking before you
  commit to a model.
- **Devstral-Small-24B** is a strong coder but its llama.cpp tool-calling is
  template-fragile — keep it secondary behind Qwen3-Coder.

Sources: llama.cpp [gpt-oss/memory guide #15396](https://github.com/ggml-org/llama.cpp/discussions/15396)
· [function-calling.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)
· [Unsloth Qwen3-Coder guide](https://unsloth.ai/docs/models/tutorials/qwen3-coder-how-to-run-locally)
· [Unsloth tool-calling guide](https://unsloth.ai/docs/basics/tool-calling-guide-for-local-llms).

---

## How model selection works

- **The folder is the source of truth.** Loca scans `~/.loca/models` (override with
  `models_dir`/`--models-dir`) for `*.gguf` files. Sharded models
  (`foo-00001-of-00003.gguf`) are grouped automatically.
- **Auto-tiers.** With no config, one model becomes the `default` tier; two or more
  become a `small` tier (smallest file — fast/cheap, used by the auto-router) and a
  `large` tier (biggest — the default the main agent uses). Other files stay
  loadable via `/model`.
- **Switch any time** in the REPL: `/models` lists what's available; `/model qwen`
  (any substring) loads that file into the active tier and restarts `llama-server`
  for it. Or ask in plain English ("use the small model").
- **Explicit control.** Pin tiers to specific files in `loca.toml` (see below); your
  config always wins over auto-discovery.

```
/models          # list local models + tiers + what's loaded
/model gpt-oss   # switch the active tier to the matching local file
/tier small      # use the small tier; /route auto to auto-pick per task
```

---

## Project vs. global state (like Claude Code's CLAUDE.md + ~/.claude)

Loca keeps a **global** layer that applies everywhere and a **project** layer that's
specific to the directory you launch in. Project overrides global.

| What | Global (applies everywhere) | Project (this workspace) |
|---|---|---|
| **Memory / rules** | `~/.loca/AGENTS.md` | `AGENTS.md` in the workspace **and every ancestor dir** |
| **Settings** | `~/.config/loca/config.toml` | `./loca.toml` |
| **Skills** | `~/.loca/skills/<name>/SKILL.md` | `<workspace>/skills/<name>/SKILL.md` |
| **Slash commands** | `~/.loca/commands/*.md` | `<workspace>/.loca/commands/*.md` |
| **Named sub-agents** | `~/.loca/agents/*.md` | `<workspace>/.loca/agents/*.md` |
| **Models / sessions** | `~/.loca/models`, `~/.loca/sessions` | — (shared) |

- **Memory** is Loca's `CLAUDE.md`. It's named **`AGENTS.md`**, is loaded into the
  system prompt every session, and is **hierarchical** — your global notes, then each
  ancestor directory's `AGENTS.md` from `/` down to the workspace (so a nested
  project's notes override its parent's). A line `@path/to/file.md` inside any memory
  file **imports** it. So yes: start `loca` in a different folder and it picks up that
  folder's `AGENTS.md` automatically. You create the file yourself (Loca reads it; it
  doesn't auto-scaffold one).
- **Config** layers env vars > `./loca.toml` > `~/.config/loca/config.toml` > defaults.
- **Skills / commands / agents** merge both layers, project winning on name conflicts.

---

## Permissions & safety

Loca executes commands and edits files on your real machine, gated by a permission
mode (`/mode`, `--mode`, or `permission_mode` in config):

- **`ask`** (default) — approve every shell command and file write. `y` / `n` /
  `a` (always allow this command's binary this session).
- **`allowlist`** — auto-run allowlisted binaries (no shell metacharacters); ask for
  the rest.
- **`auto`** — run everything (use only in throwaway directories).

Fine-grained rules override the mode (precedence **deny > ask > allow**), e.g.
`deny_rules = ["run_shell(git push*)", "write_file(*.env)"]`. File writes outside the
workspace prompt for confirmation; writes/edits show a colorized diff first. In
non-interactive runs (`loca -p`) prompts auto-deny — pass `--mode allowlist`/`auto`.

**Plan mode** (`/plan on`, `--plan`) is a read-only investigation mode enforced at the
permission layer: file edits are blocked and only read-only shell commands run, until
the agent presents a plan you approve.

---

## Feature reference

Everything Claude Code-shaped, running locally:

- **Model tiers & routing** — small/large tiers; `manual` (always default) or `auto`
  (a cheap classifier picks per task). Effort dial `low|medium|high|max` (`/effort`)
  trades speed for thoroughness and biases tier choice.
- **Sub-agents** — `spawn_agent` delegates a subtask to a fresh agent; `spawn_agents`
  runs several **in parallel**. Define named, tool-restricted agents in
  `.loca/agents/*.md`.
- **Skills** — drop a `SKILL.md` under `skills/`; only its name+description sit in the
  prompt, and the agent loads the full instructions on demand (`load_skill`).
- **Sessions** — `/save`, `/resume`, `loca --resume <name>` (history + tier + effort).
- **Context compaction** — long conversations are summarized (not dropped) past
  `max_context_chars`; `/compact` forces it. `/context` shows usage.
- **MCP servers** — connect external [MCP](https://modelcontextprotocol.io) servers
  (stdio); their tools appear as `mcp__server__tool`, plus resources and prompt
  slash-commands.
- **Hooks** — run shell commands at `SessionStart` / `UserPromptSubmit` / `PreToolUse`
  / `PostToolUse` / `Stop` (e.g. auto-format after edits; block `git push`).
- **Custom slash commands** — markdown files in `.loca/commands/` become `/name`.
- **@mentions** — `@path` inlines a file into a turn; image files attach for vision
  models. **Notebooks** — cell-aware `.ipynb` read/edit. **Background jobs** —
  `run_background` / `check_background` / `kill_background`.

### Tools shipped

`run_shell`, `run_background`/`check_background`/`kill_background`, `read_file`,
`write_file`, `edit_file`, `list_dir`, `make_dir`/`move_path`/`delete_path`,
`read_notebook`/`edit_notebook`, `glob`, `grep`, `web_fetch`, `web_search`,
`spawn_agent`/`spawn_agents`, `set_model`, `present_plan`, `update_todos`,
`list_skills`/`load_skill`.

---

## Configuration

Run `loca --init` to drop a `loca.toml`, or rely on zero-config auto-discovery.
Resolution order (highest first): env vars (`LOCA_*`, `OPENAI_*`) → `./loca.toml` →
`~/.config/loca/config.toml` → defaults. A few keys:

```toml
models_dir = "~/.loca/models"   # where Loca looks for .gguf files
permission_mode = "ask"         # ask | allowlist | auto
effort = "medium"               # low | medium | high | max

# Optional: pin tiers explicitly instead of auto-discovery.
default_tier = "large"
routing_mode = "manual"         # or "auto" to pick per task
[models.small]
gguf = "~/.loca/models/gpt-oss-20b-mxfp4.gguf"
description = "Fast MoE for simple tasks."
[models.large]
gguf = "~/.loca/models/Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf"
ctx = 32768
description = "Powerful coder for complex, multi-step work."
# temperature/top_p/top_k/min_p/repeat_penalty are auto-set per family; override here.
```

CLI: `loca [--workspace DIR] [--models] [--pull NAME] [--models-dir DIR]
[--mode MODE] [--effort LVL] [--plan] [--no-stream] [-p "one-shot prompt"]
[--resume NAME]`.

---

## Architecture

```
localagent/
  cli.py          # argparse + REPL + slash commands + --pull/--models
  agent.py        # AgentRunner (the loop, with tool-call recovery) + Agent (session)
  llm.py          # LLMClient (+ streaming, per-tier sampling) + ModelRegistry
  localmodels.py  # discover .gguf in the models folder + per-family sampling profiles
  download.py     # `loca --pull`: fetch curated models from Hugging Face
  toolcalls.py    # recover tool calls a model emitted as text (Qwen/Hermes/Mistral)
  servers.py      # manage llama.cpp llama-server processes (--jinja, -ngl 99)
  routing.py      # task -> tier routing (effort + manual/auto)
  config.py       # layered config + auto-discovery of tiers from local models
  permissions.py  # mode gating + allow/deny/ask rules + workspace sandbox + plan mode
  prompts.py      # system / sub-agent prompts
  memory.py       # hierarchical + @import memory (AGENTS.md, global + project)
  skills.py · commands.py · agentdefs.py   # global + project layers
  mcp.py · hooks.py · session.py · mentions.py · background.py · reasoning.py
  tools/          # files, search, shell, web, agents, background, notebook, skills
```

The loop: send the message window + tool schemas to the model → run any tool calls
(native, or recovered from text) with permission checks → repeat until a plain answer
or `max_steps`.

---

## Troubleshooting

- **"Model file not found."** Drop a `.gguf` in `~/.loca/models` or `loca --pull <name>`;
  check `loca --models`.
- **`llama-server` not found.** `brew install llama.cpp`, or set `llama_server_bin`.
- **Model is slow.** Ensure GPU offload (Loca passes `-ngl 99`); a model that exceeds
  your GPU budget will spill to CPU — pick a smaller quant (see the memory table).
- **Tool calls ignored / weird output.** Use a tool-calling-capable model (Qwen3-Coder
  is the safe pick); Loca's recovery parser handles most malformed calls. Lower the
  tier's `temperature` if a model is erratic.
- **Out of memory on load.** Raise the macOS GPU limit
  (`sudo sysctl iogpu.wired_limit_mb=<MB>`) or use a smaller quant.

## License

MIT
