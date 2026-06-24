---
name: pr-review
description: Review a GitHub pull request. Use when asked to review a PR, or given a PR number or URL. Uses the gh CLI when available, else falls back to local git.
---

# Pull request review

Review a PR's changes and report prioritized, actionable findings.

## Get the diff

1. Check tooling: `gh --version` (and `gh auth status`). If `gh` is installed and
   authenticated, use it:
   - `gh pr view <number-or-url>` — title, description, author, checks.
   - `gh pr diff <number-or-url>` — the actual diff to review.
2. **If `gh` is missing or not authed**, fall back to local git and say so in your report:
   - `git fetch` then `git diff <base>...<head>` (e.g. `git diff main...feature-branch`),
     or review the branch's commits. Ask for the base branch if it isn't obvious.

## Review

Read the diff and, where you need context, the surrounding files (use `read_file` or the
`explore` sub-agent). Look in priority order:

- **Correctness** — logic bugs, off-by-one, null/None handling, wrong error handling,
  race conditions, resource leaks.
- **Security** — injection, missing auth checks, secrets, unsafe input. (For anything
  security-heavy, load the `security-review` skill.)
- **Edge cases** — empty/large inputs, unicode, timezones, concurrency, failure paths.
- **Tests** — does the change have tests? do they actually exercise the new behavior?
- **Clarity** — dead code, duplication, unclear names, missing docs for public API.

## Report

A short, prioritized list. For each finding: `file:line`, severity (high/medium/low), what's
wrong, and a concrete suggested fix. Note what's good too. If asked to post the review,
use `gh pr comment <n> --body "..."` (or inline review comments) — but only when the user
asks you to post, not by default. If the PR is clean, say so rather than inventing nits.
