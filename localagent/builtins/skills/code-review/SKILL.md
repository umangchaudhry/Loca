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
3. Report findings in the output format below, ordered by severity.
4. If the code is clean, say so plainly rather than inventing nits.

## Output format

One line per finding — severity tag, exact location, problem, concrete fix:

```
[HIGH] api/auth.py:88 — token compared with ==, timing attack → use hmac.compare_digest
[MED]  db.py:141 — cursor never closed on the error path → use a with-block
[LOW]  utils.py:12 — dead function `old_parse`, no callers → delete it
```

Severities: HIGH = bug/security issue likely to bite, MED = real risk or edge
case, LOW = clarity/maintainability. End with a single verdict line:

```
Verdict: <ship it | fix HIGH items first | needs rework> — one-sentence reason.
```

Be specific and cite exact locations. Do not rewrite the whole file unless asked.
