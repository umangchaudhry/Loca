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
- **Effort drives the reasoning level** (`localmodels.reasoning_request`): gpt-oss honors
  native `reasoning_effort` low/med/high; thinking/hybrid models get a llama.cpp
  `thinking_budget_tokens` (low 512 → high 8192, uncapped at max). Effort scales *real*
  thinking, not a label. (Verified end-to-end: the thinking model streams a full reasoning
  trace and still tool-calls correctly.)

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

- **No retry/backoff** on transient model/network errors — a single blip ends the turn. A
  small retry wrapper in `llm.LLMClient.chat` would harden long sessions.
- **Streaming + leaked tool calls** show raw markup briefly before recovery (cosmetic).
- **Multi-RAM auto-detection** is done: `hardware.py` detects RAM, `recommend_models()`
  tiers it (32/48/64/128 GB), and `auto_ctx()` sizes each model's context to fit. `loca --init`
  / `/init` (`setup.py`) downloads the tier's models and writes an editable config. The
  KV-per-token cost in `auto_ctx` is a conservative heuristic (not read from GGUF metadata) —
  fine in practice; revisit if a model's KV is unusually large.
- **MCP** is stdio only (no HTTP transport).
- **Tests**: a `tests/` suite covers the critical logic (permissions, recovery parser,
  discovery/config, reasoning, memory, sessions, and the agent loop with a mock client). Run
  with `pytest`. Add tests alongside new behavior, especially anything touching permissions or
  tool-call parsing.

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
  or project (`./skills`, `./.loca/commands`, `./.loca/agents`) layer; no code needed.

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
