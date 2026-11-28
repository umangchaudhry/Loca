# Loca — a local AI coding agent for your Mac

Loca is a coding assistant that runs **entirely on your own Mac**. It reads and edits
your files, runs commands, searches the web, and works through multi-step tasks — all
powered by an open model running on your own hardware. No cloud account, no API keys,
nothing sent off your machine.

Download a model once, then run `loca` in any project.

```
   you ──► loca ──► a local model on your Mac
            │
            ├─ reads & edits your files (asks first)
            ├─ runs shell commands, git, builds, tests
            ├─ searches & fetches the web
            ├─ remembers project notes, loads skills
            └─ delegates subtasks to helper agents
```

---

## Install

You'll need a Mac with **Apple Silicon** (M1 or later) and a few GB of free disk for a model.

### The installer (recommended)

Download **`Loca-<version>.pkg`** from the
[latest release](https://github.com/umangchaudhry/Loca/releases/latest) and open it. It
installs:

- **Loca.app** in Applications — the chat window, with projects, history and model downloads.
- **the `loca` command** for your terminal (`/usr/local/bin/loca`).

Both share one bundled Python and the local model engine, so there is nothing else to
install. Then either open Loca from Applications, or in a terminal:

```bash
loca --init   # detects your RAM, downloads the right models, sizes context to fit
loca          # run Loca in the current folder
```

The installer needs macOS 13 or later. To remove it later: delete `/Applications/Loca.app`
and `/usr/local/bin/loca` (and `~/.loca` for your models and history).

### From source

For hacking on Loca itself. Needs **Python 3.10+**.

```bash
git clone https://github.com/umangchaudhry/Loca.git && cd Loca
./install.sh
```

`install.sh` sets Loca up in its own isolated environment, makes the `loca` command
available from any folder, and installs the local model engine for you — downloading it
directly if you don't use Homebrew. You don't have to configure anything.

Then set Loca up for your machine and start:

```bash
loca --init   # detects your RAM, downloads the right models, sizes context to fit
loca          # run Loca in the current folder
```

`loca --init` (also `/init` from inside Loca) is the easy path — it picks models by your RAM.
To choose manually instead, use `loca --pull <name>` (see the table below).

> To remove Loca later: delete the repo, the `~/.loca` folder, the `~/.config/loca` config
> folder, and `~/.local/bin/loca`. If you also have the installer's `loca`, whichever of
> `~/.local/bin` and `/usr/local/bin` comes first on your `PATH` wins.
>
> Building the installer yourself: see [`packaging/README.md`](packaging/README.md).

---

## Choosing a model

`loca --init` picks and downloads the right models for your RAM automatically — and sizes
each model's **context window to fit your memory** (written to your config, editable). What
it installs per tier:

| Your Mac's memory | `loca --init` installs |
|---|---|
| 32 GB | gpt-oss-20b |
| 48–64 GB | gpt-oss-20b + Qwen3.6-35B-A3B |
| 128 GB | gpt-oss-20b + gpt-oss-120b |
| under 32 GB | not officially supported (you can still `loca --pull gpt-oss-20b` if it fits) |

All recommended models are **thinking models** — you see the model reason (dimmed) before it
acts, it's genuine reasoning (not a placeholder), and **the `/effort` level scales how much it
actually reasons**. **Qwen3.6-35B-A3B** is the best all-round pick (hybrid thinking, strong
agentic coding + tool use); **gpt-oss-20b** is smaller and faster.

- **Bring your own:** drop any `.gguf` file into `~/.loca/models` and Loca finds it.
- **See what you have:** `loca --models`.
- **Two models at once:** add a small *and* a large model and Loca uses the small one as a
  fast tier and the large one as the default, routing each request to the right one.
  Switch anytime with `/model`.

*(Curious how the memory adds up, or why these models? See the [tech specs](docs/TECH_SPECS.md).)*

---

## Using Loca

Run `loca` in a project folder and just type what you want:

```
› what does this repo do?
› add a test for the parser and run it
› find and fix the bug in fib.py
```

Loca reads files, runs commands, and edits code to get it done — **asking your permission
before anything that changes your machine.** Type `/help` to see all commands.

**The features you'll use most:**

- **Permissions** — Loca asks before each command or file edit. `/mode allowlist` auto-runs
  a configurable allowlist of common dev commands (which by default includes `git`, `python`,
  `npm`, and other tools that can run arbitrary code) and asks for the rest — a convenience,
  not a sandbox; review and trim the `allowlist` in your config to taste. `/mode auto` runs
  everything (use only in a folder you don't mind losing).
- **Plan mode** (`/plan`) — Loca investigates read-only and proposes a step-by-step plan
  before changing anything. Great for larger tasks.
- **Effort** (`/effort low|medium|high|max`) — how thoroughly Loca works: which model it
  leans on, how many steps it takes, and **how much it reasons** (effort scales gpt-oss's
  reasoning level; the thinking models reason on every turn).
- **Thinking** — press **Ctrl-O** to stream the model's reasoning, dimmed, as it works,
  so you can see *why* it's doing something. It's genuine model reasoning, not a
  placeholder. It's hidden by default (the toolbar's `✻ thinking · 12s` already tells you
  it's alive); `show_reasoning = true` in your config turns it on for every session.
- **Switch models** (`/model`, `/models`) — change models mid-conversation, or just say
  "use the small model." Loca picks the tiers itself (smallest → `small`, biggest →
  `large`, each context window fitted to your RAM); to overrule it, pin a file to a tier
  in `~/.loca/settings.toml` under `[models]`, or use the browser UI's model panel.
- **Steer a running turn** — typing while Loca works queues your message for afterwards;
  press **Ctrl-S** to hand it to the turn *already running* instead. It lands at the next
  step, so you can redirect a task heading the wrong way without interrupting it and
  starting over.
- **Sub-agents** — Loca spins up focused helpers to handle parts of a task, sometimes in
  parallel. It ships with three built-in ones — `explore` (read-only code search), `plan`
  (design an approach), and `general` (do a self-contained chunk end-to-end) — and you can
  add your own in `.loca/agents/`. (`/agents`)
- **Skills** — task-specific instructions Loca loads on demand when a task matches, or that
  you run explicitly as `/<skill-name> [args]`. Several ship built-in (code review, security
  review, verify-a-change, PR review, changelog, document-the-codebase, …); add your own as
  `.loca/skills/<name>/SKILL.md`. Loca also reads a project's `.claude/skills/`, so it runs a
  project authored for Claude with no setup. (`/skills`)
- **Web research** — `web_search` (keyless DuckDuckGo, or a keyed Tavily/Brave/SerpAPI
  provider for heavier work), `web_fetch` (fast static HTML), and `browser_fetch` (renders
  JavaScript pages — interactive directories, single-page apps — via headless Chromium).
- **Memory** — keep project notes and rules in an **`AGENTS.md`** file; Loca reads it every
  session. A global `~/.loca/AGENTS.md` applies everywhere, and a per-project `AGENTS.md`
  adds to it.
- **Undo** (`/undo`) — every turn that touches files is checkpointed first, so one
  command puts back what the last turn changed. `/undo list` shows what is undoable and
  `/undo <turn>` rewinds further back. It covers the file tools, not files a shell
  command wrote.
- **Sessions** — `/save` and `/resume` to continue later (or `loca --resume <name>`).
- **Mention files** — type `@path/to/file` to pull a file into your message: text is inlined,
  a PDF arrives as its extracted text, an image goes to a vision model. Quote a path with
  spaces: `@"My Notes/todo.md"`.
- **Reads PDFs & images, not just code** — `read_file` extracts text from PDFs and (with a
  vision model configured) loads images, so Loca can look at a spec or a screenshot mid-task.
- **Safe by default** — answers render as Markdown (syntax-highlighted code); Loca retries
  transient model hiccups instead of dropping the turn; and it won't edit a file it hasn't
  read first (grounding), so it can't blindly clobber something it only imagined.
- **More** — built-in web search/fetch, custom `/commands`, lifecycle hooks (e.g.
  auto-format after edits), external tools via MCP, Jupyter notebook editing, and background
  processes.

**One-shot mode:** `loca -p "summarize this repo" --mode auto` runs a single request and
exits — handy in scripts.

> Skills, custom commands, and specialized agents all follow the same pattern as memory:
> put them in `~/.loca/` to apply everywhere, or in the project folder for just that project.

---

## The app / browser UI

Loca.app is a web front end for the same agent, in a native window — projects and chat
history in a sidebar, live context/memory/sub-agent panels, and the same prompt with
slash commands. It adds no dependencies: standard-library HTTP, three static files, no
build step. From a source checkout, run it in your browser:

```bash
./webui/loca-ui                # open it in your browser
./webui/mac/install.sh         # or a dev Loca.app that runs this checkout
```

See [`webui/README.md`](webui/README.md). The CLI is unaffected — `localagent`
imports nothing from it, and deleting the folder leaves Loca exactly as it was.

## Configuration

Loca works with **zero configuration**. `loca --init` writes a user-global config at
`~/.config/loca/config.toml` (models + context sizes for your machine). To customize further,
edit that file, or copy [`loca.toml.example`](loca.toml.example) to `loca.toml` in a project
for per-project settings. The common ones are
`permission_mode`, `effort`, and `models_dir`. You can also point Loca at a remote
OpenAI-compatible server (LM Studio, Ollama, …) instead of local files. Full reference in
the [tech specs](docs/TECH_SPECS.md#configuration-reference).

**Tuning for high effort & long tasks.** The defaults (`max_tokens = 8192`, `max_steps = 100`)
are sized for interactive coding. For long, multi-step jobs — large research / data-collection
runs, sweeping refactors — raise them in `loca.toml`:

- **`max_tokens`** caps a single response, **including a reasoning model's thinking**, and is
  scaled by effort (½× at `low`, 1× at `medium`, 1.5× at `high`, 2× at `max` — so the default
  yields 16k at `max`). It's a limit, not a reservation: unused headroom costs nothing, so the
  cap only exists to bound latency and runaway repetition loops. Loca also recovers when it
  bites: an answer cut off mid-text is continued (up to 3 times) and stitched back together,
  and a tool call the server rejects because its JSON got truncated is fed back to the model
  to retry in smaller pieces (`write_file` supports `append` for exactly this). Raising
  `max_tokens` just avoids the extra round trips.
- **`max_steps`** is when a turn checks in, not where it stops: after that many tool-call
  steps (effort-scaled) Loca asks whether to keep going — in the terminal or the browser —
  and carries on when told to. Only a turn nobody can be asked about (`loca -p`) stops there,
  and it ends with a progress summary rather than mid-sentence. A model repeating the exact
  same tool call is nudged after 3 in a row and stopped after 6. **`subagent_max_steps`** is
  a hard cap per sub-agent; each gets its own budget and a clean context, which also avoids
  one long turn compacting away its own earlier results.

They're conservative by design: local inference is slow and smaller models can loop, so the
caps bound latency and runaway turns. Raising them trades that margin for more autonomy.

---

## Troubleshooting

- **"Model file not found"** — download one with `loca --pull <name>`, or drop a `.gguf`
  into `~/.loca/models`; check with `loca --models`.
- **It feels slow** — the model may be bigger than your memory comfortably allows; try a
  smaller one from the table above.
- **Odd answers, or it ignores its tools** — Qwen3.6-35B-A3B and gpt-oss are the most
  reliable picks; try one of those.

---

## Learn more

- **[Tech specs](docs/TECH_SPECS.md)** — how Loca works inside: architecture, the model
  system, permissions, memory, and the full configuration reference.
- **[Development notes](docs/DEVELOPMENT.md)** — findings, caveats, and notes for anyone
  hacking on Loca.

## License

Copyright © 2026 Umang Chaudhry.

Loca is free software: you can redistribute it and/or modify it under the terms of the
[GNU Affero General Public License](LICENSE) as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later version. It is distributed in the hope
that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

If you modify Loca and let others use it over a network (for example, by hosting the web UI),
the AGPL requires you to offer those users the source code of your modified version.

Releases up to and including v0.2.0 were published under the MIT License, and copies obtained
under those terms keep them.
