# Project memory

This file is loaded into Loca's system prompt at the start of every session.
Put durable facts and preferences here so you don't have to repeat them. Keep it
short — it costs context tokens on every turn.

## About this project

- (Describe what this project/repo is, its main language, and how it's run.)

## Conventions

- Run tests with `pytest -q`; lint with `ruff check localagent tests`.
- **Printing untrusted text**: Rich parses `[...]` as style markup, so model output, tool
  arguments, file contents and exception messages must never be interpolated raw into a printed
  f-string. Wrap them in `display.safe()`, hand them to Rich as `rich.text.Text` (Panels included
  — Panel renders bare strings as markup), use `display.err_line(exc)` for errors, or print with
  `markup=False`. `tests/test_markup_safety.py` sweeps the display paths.

## Preferences

- Be concise. Explain only what's non-obvious.
- Don't push to git or open PRs unless explicitly asked.
