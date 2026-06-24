---
name: verify
description: Confirm a change actually works by running it and observing real output. Use after editing code, before reporting a task done, or when asked to verify/test that a fix or feature works.
---

# Verify a change

A change is not done when the edit applies — it is done when you have **watched it
work**. This skill is the procedure for earning that confidence instead of assuming it.

## Steps

1. **Find how this project runs.** Don't guess the commands — discover them. Check,
   in roughly this order: `AGENTS.md` / `README`, then `Makefile`, `pyproject.toml`
   / `package.json` / `Cargo.toml` / `go.mod`, then any `scripts/` or CI config
   (`.github/workflows`). Look for the test command, the build command, and the
   entrypoint to run the app.

2. **Pick the tightest check that exercises your change.** Prefer the specific
   test or path you touched over the whole suite first — it's faster and the
   signal is clearer:
   - A function/module → run that test file or test (e.g. `pytest path::test`,
     `npm test -- <file>`, `go test ./pkg`).
   - A CLI/app behavior → actually run the command or start the app and exercise
     the path you changed (a real input, not a dry run).
   - A bug fix → first reproduce the bug, then confirm your fix removes it.

3. **Run it** with `run_shell` (or `run_background` for a server, then poke it).
   Capture the real output: exit codes, test pass/fail counts, actual stdout/stderr.

4. **Read the output for real.** A zero exit code with skipped tests is not a pass.
   A server that boots but 500s on the request you care about is not working.
   Match what you see against what the change was supposed to do.

5. **If it fails, loop.** Read the error, form a hypothesis, fix, and re-run the
   same check — don't move on with a known failure. Stop and report only when it's
   green or you're genuinely blocked (e.g. missing credentials, an environment you
   can't reproduce).

6. **Then widen, if it's warranted.** For a non-trivial change, also run the
   broader suite / linter / type-checker once at the end to catch regressions you
   didn't anticipate.

## Report honestly

State exactly **what you ran and what you observed** — e.g. "ran `pytest -q`:
142 passed" or "started the server, `GET /health` returned 200". If you could not
verify part of it, say which part and why. Never describe an unrun check as if it
passed, and never imply success you didn't witness. "I couldn't verify X because Y"
is a better answer than a confident guess.
