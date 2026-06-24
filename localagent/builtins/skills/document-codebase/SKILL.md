---
name: document-codebase
description: Explore a repository and write or update its AGENTS.md memory file (what the project is, how to build/test/run it, conventions). Use when asked to document the codebase, set up project memory, onboard, or create/refresh AGENTS.md.
---

# Document the codebase → AGENTS.md

Produce a concise `AGENTS.md` at the workspace root. Loca loads it into the system prompt
every session, so it must be **short and high-signal** — it costs context tokens on every
turn. Capture what isn't obvious from a quick look, not everything.

## Steps

1. **Investigate** (read-only). Identify:
   - What the project *is* and its main language(s) — from README, package manifest,
     top-level dirs.
   - How to **run it, build it, and test it** — the exact commands. Look at
     `Makefile`, `package.json` scripts, `pyproject.toml`, `justfile`, CI config. These
     are the highest-value facts to capture.
   - Project layout: the few directories that matter and what lives in each.
   - Conventions worth pinning: formatter/linter, naming, "never touch X", how config works.
   (This is a good fit for the `explore` sub-agent if the repo is large.)

2. **Write `AGENTS.md`** with short sections — for example:
   - `## About` — one or two lines on what it is and the stack.
   - `## Commands` — install / run / test / build / lint, as literal commands.
   - `## Layout` — a handful of `path/ — what it is` lines.
   - `## Conventions` — only the non-obvious rules.

3. **If an AGENTS.md already exists**, read it first and update in place — fix what's stale,
   add what's missing, don't duplicate or bloat it.

## Keep it tight

Prefer commands and facts over prose. Omit anything a reader could infer in seconds. Don't
invent conventions the project doesn't actually follow. Aim for something that fits on a
screen or two; link out rather than pasting long content.
