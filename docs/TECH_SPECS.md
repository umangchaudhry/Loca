# Loca — Technical Specifications

How Loca works under the hood, for people who want to understand or extend it. It's a
small, deliberately readable Python codebase (~7,300 lines) — you can read every file.

For day-to-day usage see the [README](../README.md); for findings and contributor notes
see [DEVELOPMENT.md](DEVELOPMENT.md).

---

## The big picture

Loca is a tool-calling loop around a local model:

1. Loca sends the conversation + a set of tool definitions to the model.
2. If the model replies with tool calls, Loca runs each one (after permission checks) and
   appends the results to the conversation.
3. Repeat until the model returns a plain answer, or a per-turn step budget is reached.

The model runs locally via **llama.cpp's `llama-server`**, which Loca starts and supervises
itself. Everything else — permissions, model selection, memory, sub-agents — is a layer
around that loop.

```
loca (CLI/REPL)
  → Agent (session + shared services)
     → AgentRunner (the loop)  ⇄  ModelRegistry → llama-server → .gguf model
        → ToolRegistry (run_shell, read/write/edit, web, sub-agents, …)
        → PermissionManager (gates every risky tool)
```

---

## Architecture / module map

```
localagent/
  cli.py          argparse + REPL + slash commands + --init/--pull/--models/--setup-llama
  agent.py        AgentRunner (the loop, incl. tool-call recovery) + Agent (session)
  llm.py          LLMClient (streaming + sampling + reasoning) + ModelRegistry
  localmodels.py  discover .gguf + per-family sampling + reasoning profiles
  hardware.py     detect RAM; auto-size context (auto_ctx) + recommend models by tier
  setup.py        `loca --init` / `/init`: RAM-aware download + write config
  download.py     `loca --pull`: fetch curated models from Hugging Face
  provision.py    `loca --setup-llama`: download a prebuilt llama-server (no Homebrew)
  servers.py      start/stop/supervise llama-server processes
  toolcalls.py    recover tool calls a model emitted as text (Qwen/Hermes/Mistral)
  routing.py      pick a model tier per task (effort + manual/auto)
  config.py       layered config + auto-discovery of tiers from local models
  permissions.py  mode gating + allow/deny/ask rules + workspace sandbox + plan mode
  prompts.py      system + sub-agent prompt construction
  memory.py       hierarchical + @import memory (AGENTS.md: global + project)
  skills.py       skill discovery (global + project layers)
  commands.py     user-defined /slash commands (global + project)
  agentdefs.py    named sub-agent definitions (global + project)
  mcp.py          MCP stdio client + tool/resource/prompt proxying
  hooks.py        lifecycle shell hooks
  session.py      save/resume conversations
  checkpoints.py  per-turn file snapshots behind /undo
  mentions.py     @file / @image expansion
  background.py   background process manager
  reasoning.py    strip/stream <think> reasoning blocks
  tools/          file, search, shell, web, agents, background, notebook, skills tools
  builtins/       shipped skills (skills/) + named agents (agents/), available everywhere
```

---

## The model system

This is the part most specific to "runs well, fully local."

### The models folder is the source of truth

`localmodels.discover()` scans `models_dir` (default `~/.loca/models`) for `*.gguf` files.
Sharded models (`name-00001-of-00003.gguf`) are grouped — only the first shard is listed and
handed to `llama-server`, which loads the rest. Each discovered model carries its size and a
sampling profile.

### Auto-tiers

When you haven't defined tiers in config (`config.py`), Loca builds them from the folder:

- **1 model** → a single `default` tier.
- **2+ models** → a `small` tier (the smallest file — fast/cheap, used by the auto-router)
  and a `large` tier (the biggest — the default the main agent uses). Other files stay
  loadable on demand via `/model`.

Explicit `[models.*]` config always wins over auto-discovery.

### Managed llama-server

`servers.py` launches one `llama-server` per active tier and stops it on exit. At session
startup Loca preloads the tiers whose weights + KV cache fit the GPU's memory budget
together (always the default tier; the spawn is non-blocking, so the model loads in the
background while the user types). Tiers that don't co-fit — e.g. the small tier next to a
large one on a 48GB Mac — still launch lazily on first use. The launch command is:

```
llama-server -m <model.gguf> --host 127.0.0.1 --port <auto> --jinja -ngl 99 [-c <ctx>]
```

- **`--jinja`** is required for OpenAI-style tool calling — without it the server rejects any
  request that includes tools.
- **`-ngl 99`** offloads all layers to the Apple GPU (Metal) — essential for usable speed on
  a 30B model.
- **`-c <ctx>`** is passed only when the tier has a context size set — `ctx` is written by
  `loca --init` and by auto-discovery (auto-sized to your RAM), or set per tier by hand. If
  no `ctx` is set, the flag is omitted and llama-server uses its own default window (4096
  tokens).

The binary is resolved in this order: an explicit `llama_server_bin` path → `PATH` (e.g.
Homebrew) → `~/.loca/bin/llama-server` (downloaded by `loca --setup-llama`). `--mmproj` is
added for vision models; extra flags via `llama_server_args` / a tier's `server_args` are
appended last (and win, since llama.cpp takes the last value).

### Sampling profiles

Different model families need very different sampling, and the wrong settings noticeably hurt
quality. `localmodels.py` matches the model's filename to a profile, applied automatically
(`llm.ModelRegistry._sampling_for`). `top_p` is sent as a standard parameter; `top_k`,
`min_p`, and `repeat_penalty` go through the OpenAI client's `extra_body`.

| Family | temperature | top_p | top_k | repeat_penalty |
|---|---|---|---|---|
| gpt-oss (Harmony) | 1.0 | 1.0 | – | **disabled (1.0)** |
| Qwen3-Thinking / Qwen3.5 / Qwen3.6 | 0.6 | 0.95 | 20 | – |
| Qwen3 / Qwen2.5 | 0.7 | 0.8 | 20 | 1.05 |
| Mistral / Devstral / Codestral | 0.15 | 1.0 | – | 1.0 |
| GLM | 0.6 | 0.95 | – | 1.0 |
| Llama | 0.6 | 0.9 | – | 1.0 |
| (unknown local model) | 0.3 | 0.95 | 40 | 1.1 |

Override any of these per tier in `loca.toml` (`temperature`, `top_p`, `top_k`, `min_p`,
`repeat_penalty`).

### Reasoning / thinking

All recommended models are *thinking* models, and their reasoning is shown (dimmed) and kept
out of the stored conversation. llama.cpp returns the model's thinking in a separate
`reasoning_content` field (not inline `<think>`); Loca streams it via `on_text(text,
is_reasoning=True)`, and `llm.reasoning_content_of()` reads it (falling back to the SDK's
`model_extra`). **Effort drives the reasoning level where the model supports it:**
`localmodels.reasoning_request()` maps effort → the model's reasoning level: gpt-oss gets a
native `reasoning_effort` (low/medium/high); thinking/hybrid models (Qwen3-Thinking, Qwen3.6,
DeepSeek-R1, …) get a llama.cpp `thinking_budget_tokens` (low 512 → high 8192, uncapped at
max). Both are sent raw as top-level request-body fields via `extra_body`. What's verified
is that Loca constructs and sends this mapping; whether the server actually honors these
fields (and thus whether effort truly changes reasoning length) has not been confirmed
end-to-end.

### Tool-call recovery

Small local models occasionally emit a tool call as plain *text* rather than as a structured
call (e.g. some Qwen models occasionally drop the `<tool_call>` wrapper, which the server
can't parse). `toolcalls.recover_tool_calls()` detects the common text formats — Qwen/Hermes XML
(`<function=…><parameter=…>`), Hermes JSON, and Mistral `[TOOL_CALLS]` — and reconstructs the
call so the agent loop keeps working. The agent loop calls it whenever a response has no
structured tool calls but its text looks like one. (See [DEVELOPMENT.md](DEVELOPMENT.md) for
why this matters.)

### Resilience (retries)

A local `llama-server` blip shouldn't end a turn. `llm.LLMClient` retries transient failures
— connection errors, timeouts, 5xx, rate limits — with exponential backoff (`max_retries`,
`retry_base_delay`); a genuine bad request (4xx) is surfaced immediately, not retried. For
streamed responses it only retries failures that happen *before* any token is shown, so the
user never sees duplicated output once a stream has started.

---

## Apple Silicon memory math

macOS lets the GPU use roughly **75% of unified memory** by default; raise it with
`sudo sysctl iogpu.wired_limit_mb=<MB>`. Your budget is: model weights + ~2.7 GB compute
buffers + KV cache (grows with context length) + room for the OS.

| Memory | ~GPU budget | Comfortable model + context |
|---|---|---|
| 16 GB | ~12 GB | gpt-oss-20b at short context (tight) |
| 24 GB | ~18 GB | gpt-oss-20b comfortably; a 30B+ model won't fit |
| 32 GB | ~24 GB | gpt-oss-20b comfortably; Qwen3.6-35B (~22 GB) is tight |
| 48 GB | ~36 GB | Qwen3.6-35B-A3B (~22 GB) primary; gpt-oss-20b as the fast tier |
| 128 GB | ~96 GB | gpt-oss-120b (~63 GB) |

Why these models: they're small-active **MoE** models (gpt-oss-20b is 21B with 3.6B active;
Qwen3.6-35B-A3B is 35B with ~3B active), so they're fast for their size, they're all
**thinking** models, and they have reliable llama.cpp tool-calling — the most important
property for an agent.

---

## Setup & auto-sizing (`/init`)

Both *which models* to run and *how much context* to give them scale with the machine's
memory, so there's nothing to hand-tune. `hardware.py`:

- `total_ram_gb()` reads system RAM via `os.sysconf` (no dependency).
- `recommend_models(ram)` → the curated set for the tier: 32 GB → gpt-oss-20b; 48–64 GB →
  + Qwen3.6-35B; 128 GB → + gpt-oss-120b; under 32 GB is unsupported.
- `auto_ctx(model_bytes, ram, bytes_per_token, native_max)` → a safe context window:
  `(0.70·RAM − weights − ~3 GB) ÷ per-token KV cost`, clamped to [8k, the model's trained
  context] and rounded to 4k. The KV cost comes from the GGUF header's real geometry
  (`model_kv_profile` → `kv_bytes_per_token_from_meta`), counting only the layers that hold
  a cache which grows with the context — on Qwen3.6-35B that is 10 of 40 layers (10.9
  KB/token at q8_0), on gpt-oss-20b 12 of 24 (13 KB/token). An unreadable header falls back
  to the flat `kv_bytes_per_token` heuristic (~140 KB/token at f16, ~75 KB at q8_0).
  Quantizing the cache (the q8_0 default) roughly halves the cost per token; `servers.py`
  passes `-ctk/-ctv` + `-fa on` to match. `compaction_chars(ctx)` derives the compaction
  threshold (~60% of the window).

`loca --init` / `/init` (`setup.py`) detects RAM, confirms, downloads the tier's models, and
writes a global `~/.config/loca/config.toml` pinning the tiers with auto-sized `ctx` and
`max_context_chars` — all editable by hand. Drop-in models (no config) get auto-sized the same
way via `config._spec_from_local`, and explicit config always wins. On a fresh install with no
models, `loca` starts into an empty state that points you to `/init`.

---

## Permissions

Two layers, evaluated for every risky tool call (`permissions.py`):

1. **Mode** — `ask` (approve each shell command / file write), `allowlist` (auto-run
   allowlisted binaries that contain no shell metacharacters; ask for the rest), or `auto`
   (run everything).
2. **Rules** — fine-grained `allow` / `deny` / `ask` patterns of the form `Tool(glob)` that
   override the mode. Precedence is **deny > ask > allow**. `Tool` may be a tool name, an
   alias (`Bash`/`Shell`→run_shell, `Write`, `Edit`, `Read`), or `*`.

Plus a **workspace sandbox**: file operations outside the workspace prompt for confirmation
unless an explicit allow rule permits them. File writes/edits print a colorized diff first.
In a non-interactive run (`loca -p`) there's no TTY to prompt on, so gated actions
auto-deny — pass `--mode allowlist`/`auto` for unattended use.

**Plan mode** is enforced here, not just by prompt text: `write_file`/`edit_file`/etc. are
blocked and only read-only shell commands run, until the model calls `present_plan` and you
approve.

---

## Reading files, grounding & output

- **Multimodal `read_file`** (`tools/files.py`): a text file returns line-numbered content; a
  PDF is run through `pypdf` (optional dep, via `pdftext.py` — `@`-mentioned PDFs take the
  same path, so the model never has to shell out for one) and returned as page-by-page text,
  windowed by `start_line`/`end_line` like any other file; an image is
  base64-loaded and folded into the conversation as a follow-up user turn so a vision model
  can see it — auto-routing to `vision_tier` when the active model can't view images, or
  saying so plainly when none is configured. The image is drained into the messages *after*
  the step's tool results (in `AgentRunner._drain_pending_media`) so message order stays valid.
- **Read-before-edit grounding**: `write_file` (overwrite) and `edit_file` refuse to touch a
  file the model hasn't read this session — it can't blindly change something it only
  imagined. `ToolContext.seen_files` tracks reads (and `@mention`ed files count as read);
  toggle with `require_read_before_edit`. New-file creation is exempt, and so is
  `write_file(append=true)` — appending can't clobber unseen content, and it's how large
  files are written in parts. (Caveat: a shell `sed` / `>` bypasses this, and the set isn't
  persisted across `/resume`.)
- **Markdown rendering**: the main agent's answers render through `rich.markdown`
  (syntax-highlighted code, lists, headings) by default (`render_markdown`); reasoning still
  streams live and dimmed, and the answer is rendered once when complete.

---

## Routing & effort

- **Routing** (`routing.py`): `manual` always uses the default tier; `auto` classifies each
  task — a cheap heuristic catches obvious trivial/complex cases, and anything ambiguous gets
  a one-line classification from the cheap "router" model, which picks a tier.
- **Effort** (`low|medium|high|max`): scales the per-turn tool-call budget (`step_scale`)
  AND the per-response token cap (`token_scale`: ½× low … 2× max), biases tier choice
  (low → cheap/fast, high/max → powerful/thorough), and injects guidance into the system
  prompt. At `medium` it defers tier choice to the router. The token cap must scale because
  a reasoning model's thinking counts against `max_tokens` while effort raises the thinking
  budget (8192 tokens at `high`, uncapped at `max` — `localmodels.py`); a fixed cap would
  let the model think past its own output ceiling.
- **Tuning for long tasks**: `max_steps` is the main agent's check-in interval (an interactive
  turn asks to keep going; `loca -p` stops with a summary; identical repeated calls are nudged
  at 3 and stopped at 6), `subagent_max_steps` caps each sub-agent, and
  `max_tokens` (default 8192, effort-scaled per request in `AgentRunner._run`, and clamped
  to the tier's context window minus the prompt — never asking for more output than fits)
  caps each completion. The caps bound latency and runaway loops — a limit, not a reservation — and
  for very long runs you can raise them, or fan work to sub-agents (each gets its own
  budget and clean context).
- **Truncation recovery** (`agent.py`): the client surfaces `finish_reason`; a text answer
  that ends with `"length"` is auto-continued (bounded by `MAX_CONTINUATIONS`) and the parts
  are stitched before rendering. A server error that carries an HTTP status (e.g. llama.cpp's
  500 when tool-call JSON is truncated at the token limit) is fed back into the conversation
  (bounded by `MAX_API_RECOVERIES`) so the model can retry — typically by writing a large
  file in parts via `write_file(append=true)`. Errors with no status (server unreachable)
  still fail the turn immediately.

A turn containing an image is routed to `vision_tier` if one is configured.

---

## Memory, skills, commands, agents — global + project

Loca keeps a **built-in** layer (ships inside the package), a **global** layer (applies
everywhere), and a **project** layer (the workspace). Project overrides global overrides
built-in, by name.

| What | Built-in | Global | Project |
|---|---|---|---|
| Memory / rules | – | `~/.loca/AGENTS.md` | `AGENTS.md` in the workspace **and every ancestor dir** |
| Settings | defaults | `~/.config/loca/config.toml` | `./loca.toml` |
| Skills | `localagent/builtins/skills/` | `~/.loca/skills/<name>/SKILL.md` | `<workspace>/.claude/skills/…` then `<workspace>/.loca/skills/<name>/SKILL.md` (native wins) |
| Slash commands | – | `~/.loca/commands/*.md` | `<workspace>/.claude/commands/*.md` then `<workspace>/.loca/commands/*.md` |
| Named sub-agents | `localagent/builtins/agents/` | `~/.loca/agents/*.md` | `<workspace>/.loca/agents/*.md` |
| Models, sessions | – | `~/.loca/models`, `~/.loca/sessions` | (shared) |

The **built-in** skills (code-review, security-review, verify, pr-review, changelog,
document-codebase, git-commit, deep-research) and named agents (`explore`, `plan`,
`general`) are bundled in the wheel, so they work in every workspace — not just the Loca
repo. A global or project file with the same name shadows a built-in.

**Memory** (`memory.py`) is loaded into the system prompt every session: the global file,
then each ancestor directory's `AGENTS.md` from `/` down to the workspace (so a nested
project's notes override its parent's). A line `@path/to/file.md` inside any memory file
imports that file in place (recursive, depth-limited, cycle-guarded).

**Skills** use progressive disclosure: only each skill's name + description sit in the system
prompt; the full `SKILL.md` body is pulled in on demand when the model calls `load_skill`.

---

## Context management

Each request sends the system prompt plus a trailing window of the conversation, never
orphaning a tool result. **The window is chosen once per turn and then held**, because
llama.cpp reuses its prompt cache only while a request's prefix is byte-identical to the
previous one: a window that slides between steps costs a full re-prefill of the whole
prompt every step (30-50s at 15k+ tokens on a 30B model). So it moves at turn boundaries,
and when it must move it moves with headroom (`WINDOW_REFILL`) rather than by one message.
The window is bounded by characters — 85% of the model's real context window, or
`max_context_chars` when the window size isn't known. `context_messages` is an optional
message-count cap, **off by default** and applied only at turn boundaries when set.

The current turn's user message is pinned inside the window, so a long turn can never lose
the statement of what it is doing. Inside a turn, room is reclaimed without moving the
window: the oldest tool results in it are stubbed out (recoverable — the model can re-run
the tool), then old images, and only then does the main agent **summarize** older turns into
a compact note via the cheap tier instead of dropping them. `/compact` forces it; `/context`
reports usage. Local reasoning models' `<think>…</think>` blocks are kept out of the stored
conversation, and shown (dimmed) while streaming when `show_reasoning` is on — it is off by
default, and **Ctrl-O** toggles it mid-session.

---

## Undo

Every turn that changes a file opens a checkpoint (`checkpoints.py`). The file tools
copy a path's previous contents aside **before** their first change to it, once per
turn, so a checkpoint holds the tree as the turn began. `/undo` puts it back; `/undo
<turn>` rewinds further, applying checkpoints newest-first, because restoring one turn
in isolation would leave later edits in place and produce a tree that never existed.

Snapshots are byte copies, so binary files survive; they live under
`~/.loca/sessions/p-<hash>/checkpoints/`, outside the workspace, so they never appear
in `git status` or in the agent's own searches. `checkpoint_keep` (default 10) bounds
how many turns stay undoable and `checkpoint_max_mb` (default 64) skips anything
larger, naming what it skipped rather than failing quietly.

After an undo the conversation is left intact — the model needs to know what it did —
but it is told the changes are gone, and the restored files leave the read-before-edit
set so they must be read again before the next edit. **`run_shell` is not tracked**:
`sed -i`, a redirect or a build step can write anything, and `/undo` says so instead
of implying coverage it does not have.

---

## Sub-agents

The model can call `spawn_agent` to delegate a self-contained subtask to a fresh agent (clean
context, same tools, returns a summary) or `spawn_agents` to run several **in parallel**.
Sub-agents can't prompt you, share your permission settings, and nest up to
`max_subagent_depth`. Named agents (`.loca/agents/*.md`) can pin a tier and restrict the tool
set (enforced).

---

## MCP & hooks

- **MCP** (`mcp.py`): connect external [Model Context Protocol](https://modelcontextprotocol.io)
  servers over stdio; their tools appear as `mcp__<server>__<tool>`, plus resources (via
  tools) and prompts (as slash commands).
- **Hooks** (`hooks.py`): run shell commands at `SessionStart`, `UserPromptSubmit`,
  `PreToolUse`, `PostToolUse`, `Stop`. A non-zero `PreToolUse` exit blocks the tool;
  `PostToolUse` output is appended to the result (e.g. a formatter); `UserPromptSubmit`
  output is injected as context.

---

## Configuration reference

Resolution order (highest first): environment variables (`LOCA_*`, `OPENAI_*`) →
`./loca.toml` → `~/.config/loca/config.toml` → built-in defaults. `loca --init` writes the
user-global config for your machine; [`loca.toml.example`](../loca.toml.example) is the
annotated reference for everything below.

| Key | Default | Meaning |
|---|---|---|
| `models_dir` | `~/.loca/models` | Folder scanned for `.gguf` files |
| `base_url` / `model` / `api_key` | LM Studio defaults | Remote OpenAI-compatible endpoint (alternative to local files) |
| `temperature` / `max_tokens` | 0.2 / 8192 | Generation defaults (per-family sampling overrides for local gguf); max_tokens is effort-scaled ½×–2× per request |
| `max_retries` / `retry_base_delay` | 2 / 0.5 | Retry transient model/network errors with exponential backoff (0 disables) |
| `permission_mode` | `ask` | `ask` / `allowlist` / `auto` |
| `allow_rules` / `deny_rules` / `ask_rules` | – | Fine-grained `Tool(glob)` rules |
| `restrict_to_workspace` | `true` | Prompt for file access outside the workspace |
| `require_read_before_edit` | `true` | Refuse editing/overwriting a file not read this session |
| `render_markdown` | `true` | Render the model's answers as Markdown (code highlighting, lists) |
| `effort` | `medium` | `low` / `medium` / `high` / `max` |
| `plan_mode` | `false` | Start read-only |
| `stream` | `true` | Stream tokens |
| `routing_mode` / `default_tier` / `router_tier` / `vision_tier` | manual / – | Tier selection |
| `max_steps` / `subagent_max_steps` | 100 / 15 | Steps before the main agent checks in / sub-agent cap |
| `max_subagent_depth` / `max_parallel_agents` | 2 / 4 | Sub-agent limits |
| `shell_timeout` / `max_output_chars` | 120 / 16000 | Shell + output limits |
| `llama_server_bin` / `llama_server_args` | `llama-server` / – | Managed-server binary + extra flags |
| `[models.<tier>]` | – | Explicit tier: `gguf` or `model`+`base_url`, `ctx`, `mmproj`, sampling, `description` |
| `[[hooks]]` / `[mcp_servers.*]` | – | Lifecycle hooks and MCP servers |

### Using a remote endpoint instead of local files

Leave `models_dir` empty (or with no `.gguf` files) and set `base_url`/`model` to any
OpenAI-compatible server — LM Studio (`http://localhost:1234/v1`), Ollama
(`http://localhost:11434/v1`), vLLM, etc. Everything else works the same.

---

## CLI reference

```
loca [--workspace DIR] [--mode ask|allowlist|auto] [--effort low|medium|high|max]
     [--plan] [--no-stream] [--route manual|auto] [--tier NAME] [--model ID]
     [--base-url URL] [--resume NAME] [-p "one-shot prompt"]
     [--models] [--models-dir DIR] [--pull [NAME]] [--setup-llama] [--init] [--version]
```
