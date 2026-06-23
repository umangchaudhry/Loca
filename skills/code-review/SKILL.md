---
name: code-review
description: Review a diff or set of files for bugs, risks, and clarity. Use when asked to review code.
---

# Code review skill

Produce a focused, prioritized review.

1. Gather the diff: `git diff` for unstaged work, `git diff --staged` for staged,
   or `git diff <base>...HEAD` for a branch. If reviewing specific files, read them.
2. Look for, in priority order:
   - **Correctness bugs**: off-by-one, null/None handling, wrong operator,
     incorrect error handling, race conditions, resource leaks.
   - **Security**: injection, unsanitized input, secrets in code, unsafe shell use.
   - **Edge cases**: empty inputs, large inputs, unicode, timezones, concurrency.
   - **Clarity / maintainability**: dead code, duplicated logic, unclear names.
3. Report findings as a short list. For each: file:line, severity
   (high/medium/low), what's wrong, and a concrete suggested fix.
4. If the code is clean, say so plainly rather than inventing nits.

Be specific and cite exact locations. Do not rewrite the whole file unless asked.
