# Loca — Development Notes

Findings, caveats, and context worth keeping for anyone working on Loca. For usage see the
[README](../README.md); for how the system is built see [TECH_SPECS.md](TECH_SPECS.md).

---

## Working on Loca

```bash
git clone https://github.com/umangchaudhry/Loca.git && cd Loca
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m localagent --version       # run from source
```

The package is at the repo root (`localagent/`), so `pipx install git+<url>` works for users.
`install.sh` is the turnkey path (venv + llama-server + a `loca` symlink on PATH).

---

## Findings worth remembering

### Tool-calling reliability is the whole ballgame — and it's fragile

An agent is only as good as the model's tool calls actually parsing. What we learned getting
this reliable on local models:

- **llama.cpp parses tool calls correctly in isolation.** A clean request to `llama-server`
  with `--jinja` returns structured `tool_calls` for both Qwen3-Coder and gpt-oss, streaming
  or not. The request shape Loca sends (large system prompt, ~24 tools, custom sampling) is
  *not* the problem — we verified this by replaying Loca's exact request and it parsed fine.
- **The real failure is intermittent model output.** Qwen3-Coder occasionally (~10% of steps
  in testing) emits a tool call **missing its opening `<tool_call>` wrapper**. llama.cpp keys
  on that wrapper, so the call leaks into the message content and the agent loop stalls. This
  happens with streaming *and* non-streaming — it's the model, not transport.
- **The fix is `toolcalls.py`** — a recovery parser that detects tool calls emitted as text
  (Qwen/Hermes XML, Hermes JSON, Mistral `[TOOL_CALLS]`) and reconstructs them. The agent loop
  invokes it whenever a response has no structured calls but its text looks like one. This is
  what makes the loop reliable; **keep it, and extend its formats as new families appear.**
- **`-ngl 99` matters.** Without explicit GPU offload, a 30B model can fall back to CPU —
  slow, and it was a confounder while debugging. Always offload on Apple Silicon.
- **Per-family sampling matters.** gpt-oss needs `temperature 1.0` with repetition penalties
  **disabled** (Harmony); Qwen3-Coder wants `0.7 / top_p 0.8 / top_k 20`. Wrong sampling
  degrades both quality and tool-call formatting. Profiles live in `localmodels.py`.

A small cosmetic consequence: when streaming, a leaked tool call's raw text flashes by before
recovery kicks in. Functionally fine; could be polished by buffering.

### Thinking is now real, not cosmetic

The `✻ Thinking…` spinner used to be the only sign of "thinking" — and with the original
non-thinking Qwen3-Coder default, nothing actually reasoned. Two changes fixed it:
- llama.cpp returns a model's reasoning in a separate **`reasoning_content`** field (not
  inline `<think>`), and Loca read only `content` — so reasoning was silently dropped. We now
  capture it (`llm.reasoning_content_of`, streamed via `on_text(text, is_reasoning=True)`) and
  show it dimmed, kept out of stored context.
- All shipped models are now **thinking** models: we swapped non-thinking Qwen3-Coder for a
  thinking model — now **Qwen3.6-35B-A3B** (hybrid agentic coder); gpt-oss already reasons.
- **Effort maps to a reasoning level** (`localmodels.reasoning_request`): gpt-oss gets a
  `reasoning_effort` low/med/high field; thinking/hybrid models get a llama.cpp
  `thinking_budget_tokens` (low 512 → high 8192, uncapped at max). Both are sent as raw
  request-body fields via `extra_body`. What's verified: the thinking model streams a full
  reasoning trace and still tool-calls correctly. Whether the server honors these fields —
  i.e. whether effort actually changes reasoning length — has not been confirmed end-to-end.

### Compensate for weak models in the harness, not just the prompt

The tool-call recovery parser taught the general lesson: a smaller local model fails in ways
a frontier model doesn't, and the most reliable place to fix that is the harness, not more
prompt text it may ignore. Recent work applies that philosophy:

- **Retries** (`llm.LLMClient`) — transient `llama-server` blips no longer end a turn;
  streamed responses only retry before the first token so output never duplicates.
- **Read-before-edit grounding** (`tools/files.py`, `ToolContext.seen_files`) — the model
  can't `edit_file`/overwrite a file it hasn't read this session, so it can't act on an
  imagined version of a file. `require_read_before_edit` toggles it.
- **Multimodal `read_file`** — PDFs → text (`pypdf`, shared with `@`-mentions via
  `pdftext.py`), images → loaded for a vision model
  (auto-routing to `vision_tier`). Lets the agent read specs/screenshots mid-task.
- **Markdown rendering** (`render_markdown`) — answers render via `rich.markdown`.
- **Built-in skills + named agents** (`localagent/builtins/`) — shipped in the package and
  loaded as a base layer, so they work in every workspace, not just this repo. Includes the
  `explore`/`plan`/`general` agents and verification/security/PR-review/etc. skills.
- **Verification + planning scaffolding** — the system prompt now carries a "definition of
  done" (verify before claiming success) and a nudge to use `update_todos` for multi-step
  work, backed by the `verify` skill.

### Model selection caveats (as of the 2025–2026 research)

- **gpt-oss-120b's agentic tool-calling is unverified.** It fits 128 GB on size/speed, but its
  multi-step tool reliability was *not* confirmed (a vendor claim to that effect failed
  adversarial verification). Qwen3.6-35B-A3B may remain the better *agent* even on a big
  machine — validate before recommending 120b as a primary.
- **This space moves fast.** The recommendations are from late-2025/2026 sources. Newer models
  (GLM-4.x, Qwen3-Coder-Next, Devstral 2, etc.) are credible upgrades — re-check their GGUF
  availability, sizes, and llama.cpp tool-calling before adopting. When adding one, give it a
  sampling profile (`localmodels._PROFILES`) and consider a curated `--pull` entry.
- **Devstral-Small-24B** is a strong coder but its llama.cpp tool-calling is template-fragile
  (documented malformed-JSON cases). Keep it secondary behind Qwen3.6 / gpt-oss.
- **gpt-oss requires `--jinja`** so its embedded Harmony template is applied; without it,
  tool calls don't work.

### Apple Silicon

macOS caps GPU memory at ~75% of unified RAM by default. For models near the limit, raise it:
`sudo sysctl iogpu.wired_limit_mb=<MB>` (not persistent across reboots). See the memory table
in [TECH_SPECS.md](TECH_SPECS.md#apple-silicon-memory-math).

---

## Known limitations / TODO

Gaps still worth closing, roughly in priority order (this is the live to-do list for
narrowing the gap with a frontier coding agent):

- **More built-in skills** — `simplify`/refactor, `debug`, and `test-writing` would round out
  the library. Cheap: markdown in `localagent/builtins/skills/`, the mechanism already ships.
- **Worktree isolation for parallel edits** — `spawn_agents` agents share the filesystem, so
  two concurrent file-mutating sub-agents can corrupt each other. Top *correctness* gap.
- **The checklist tool is still ignored** — `update_todos` went unused across five
  multi-step tasks in a live evaluation, and sharpening the prompt ("make it your FIRST
  call") did not change that on Qwen3.6-35B. If it matters, it needs a harness nudge
  (e.g. inject a reminder after N steps with no checklist), not more prompt text.
- **Stronger `grep`** — `tools/search.py` is a pure-Python line scanner: no ripgrep speed, no
  `-A/-B/-C` context, and it ignores `.gitignore` (only a hardcoded skip-list).
- **Background/async sub-agents + messaging**, and **structured/schema sub-agent output**
  (sub-agents currently return free text the main agent must parse).
- **Lower priority**: scheduling/cron, deterministic multi-agent orchestration, MCP HTTP
  transport (stdio only today), `@file` path autocomplete, session auto-save / resume-last.

Residual caveats on work already shipped:

- **Checkpoints / `/undo`** cover the file tools (write/edit/move/delete/notebook) but
  not `run_shell`: a shell command can write anything and tracking it would mean
  snapshotting the workspace on every command. `/undo` states the gap. Snapshots are
  bounded by `checkpoint_keep` and `checkpoint_max_mb`; an oversized file is named as
  skipped rather than silently dropped.
- **The `cd` habit** is undone at the tool boundary (`tools/shell.normalize_cd`) rather than
  by prompting, because the prompt asks for `cwd` and the model writes `cd` anyway. A
  command that still chains after unwrapping gets no "always allow" option at all — safe,
  but it means a piped or redirecting command prompts every time (`2>&1` is exempt: it
  writes nothing).
- **Read-before-edit grounding** guards the file tools but not shell edits (`sed`, `>`), and
  `seen_files` isn't persisted across `/resume` (the model must re-read — cheap, and arguably
  good re-grounding).
- **Verification** is strongly scaffolded (prompt principle + `verify` skill + opt-in
  PostToolUse hook) but not hard-enforced by default; a default-on enforcing hook has real
  tradeoffs (slow/noisy mid-change).
- **Image reading** needs a configured vision model (`mmproj` or `vision_tier`); otherwise
  `read_file` reports the image can't be viewed rather than loading it.
- **Streaming + leaked tool calls** show raw markup briefly before recovery (cosmetic).
- **`auto_ctx`** prices the KV cache from the GGUF header's real geometry
  (`hardware.kv_bytes_per_token_from_meta`), counting only the layers that hold a cache which
  grows with the context (`hardware.attention_layer_mask`, mirroring llama.cpp b12822):
  - **Hybrid recurrent models** (Qwen3.5/3.6, Qwen3-Next) list their recurrent layers in
    `attention.recurrent_layers` or declare `full_attention_interval` — layer `i` is
    attention only when `(i+1) % interval == 0`. Qwen3.6-35B therefore caches on 10 of its
    40 layers (10,880 B/token at q8_0, not 43,520). llama.cpp defaults that interval to 4
    for those architectures, and so does `_HYBRID_DEFAULT_INTERVAL` when the key is absent.
  - **Sliding-window models** (gpt-oss, Gemma) cache the window, not the context, on their
    windowed layers. The period is read from `attention.sliding_window_pattern` when the
    header carries it; otherwise `_SWA_PATTERN_BY_ARCH` supplies llama.cpp's per-arch default
    (gpt-oss 2, gemma2 2, gemma3 6, gemma3n 5, cohere2 4), with `_SWA_DENSE_FIRST` for the
    architectures whose full layers sit at `i % n == 0` instead. An unlisted sliding-window
    architecture is priced at full length on every layer — an overestimate, the safe
    direction. `_KV_LAYERS_FROM_START` additionally caps gemma3n to its first 20 layers.
  - **`--swa-full`** (via `llama_server_args`, a tier's `server_args`, or `LLAMA_ARG_SWA_FULL`)
    makes llama.cpp allocate those windowed layers at full context after all, roughly doubling
    a gpt-oss model's cost. `hardware.swa_full_requested` detects it and every sizing path
    passes the result through, because this is the one direction that could over-commit memory.
  - **Looped models** (Inkling 2, `inkling2_loop`) give every extra pass over layers
    `[loop.start, loop.end)` its own cache slots (`hardware.cache_slot_layers`), and declare
    their sliding layers as a per-layer bool array. Inkling 2 Mini: 8 full slots of 48.
  - **Dense attention bias** (Inkling 2, `_DENSE_BIAS_ARCHS`): the relative-position bias
    keeps llama.cpp off flash attention (b12822 has the indexed-bias path but no backend
    implements it, ggml-org/llama.cpp#33053), so the compute buffer grows by about
    2.2 × `n_ubatch` × `n_head` × 4 bytes per context token. Loca passes `-ub 128` for these
    models and adds that cost to bytes-per-token (`hardware.dense_bias_bytes_per_token`,
    honoring a user `-ub` via `ubatch_requested`). Unpriced, Inkling 2 Mini Q8_0 was sized
    to 287k tokens (~60 GiB) on a 48 GB Mac and froze it; priced, 110k tokens measures 30.9 GiB.
    Drop the arch from the set once Metal implements the indexed-bias path.

  The fixed per-sequence recurrent/SWA state rides inside the 3 GB compute-buffer margin.
  Unreadable headers fall back to the flat `kv_bytes_per_token` heuristic. The default
  `kv_cache_type = "q8_0"` (+ `flash_attn` auto) roughly halves the per-token cost vs f16.
  Still unmodelled (both overestimates, so they only cost context): NextN/MTP layers on a
  Qwen3.5/3.6 GGUF that declares `nextn_predict_layers`, and gemma2 headers that omit
  `attention.sliding_window` entirely.
- **`browser_fetch`** needs the optional `playwright` extra plus a one-time
  `python -m playwright install chromium`; without it the tool returns an install hint.
- **Keyed web search** (Tavily/Brave/SerpAPI) needs an API key in config or env; with none
  set, `search_provider = "auto"` falls back to keyless (rate-limited) DuckDuckGo.

**Tests**: run the `tests/` suite with `pytest -q`. It covers permissions, the recovery
parser, discovery/config, reasoning, memory, sessions, retries, truncation recovery,
multimodal read, grounding, markdown rendering and markup safety (untrusted text is never
parsed as Rich markup), managed servers + startup preloading, hardware sizing, setup/init,
the REPL and live turn display, built-in skills/agents, and the agent loop with a mock client.
Add tests alongside new behavior, especially anything touching permissions or tool-call parsing.

---

## How to extend

- **Add a tool** — define a `Tool` in a module under `localagent/tools/` and register it in
  `tools/__init__.py`. It receives `(args, ctx)` and returns a string. Gate risky actions via
  `ctx.permissions`.
- **Add a model family's sampling** — add an entry to `_PROFILES` in `localmodels.py` (matched
  by a filename substring).
- **Support a new tool-call text format** — add a parser branch in `toolcalls.recover_tool_calls`.
- **Add a curated `--pull` model** — add an entry to `CURATED` in `download.py` (HF repo +
  filename(s) + RAM tier + blurb).
- **Add a skill / command / named agent** — drop a markdown file in the global (`~/.loca/…`)
  or project (`./.loca/skills`, `./.loca/commands`, `./.loca/agents`; skills + commands are
  also read from `./.claude/…` for Claude compatibility) layer; no code needed. To
  ship one *with Loca* (available in every workspace), add it under `localagent/builtins/`
  (`skills/<name>/SKILL.md` or `agents/<name>.md`) — that's the lowest-priority layer, so
  global/project files of the same name still override it. A skill can bundle a helper script
  next to its `SKILL.md` (see `builtins/skills/changelog/`); `load_skill` reports the skill's
  directory so the model can run it.

---

## Research sources

The model and tool-calling guidance above is grounded in:

- llama.cpp [gpt-oss & memory guide (#15396)](https://github.com/ggml-org/llama.cpp/discussions/15396)
- llama.cpp [function-calling.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)
- [Unsloth Qwen3-Coder run guide](https://unsloth.ai/docs/models/tutorials/qwen3-coder-how-to-run-locally)
- [Unsloth tool-calling guide for local LLMs](https://unsloth.ai/docs/basics/tool-calling-guide-for-local-llms)
- Hugging Face GGUF repos: [Qwen3-Coder-30B](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF),
  [gpt-oss-20b](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF),
  [gpt-oss-120b](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF)
