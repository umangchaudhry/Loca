---
name: git-commit
description: Stage and create a clean, well-formed git commit. Use when the user asks to commit changes.
---

# Git commit skill

Follow this procedure to create a high-quality commit:

1. Run `git status` to see what changed, and `git diff` (and `git diff --staged`)
   to understand the actual changes. Never commit blindly.
2. If nothing is staged, stage the relevant files with `git add <paths>`.
   Prefer staging specific files over `git add -A` unless the user wants everything.
3. Write a commit message in the imperative mood with a concise summary line
   (≤ 72 chars), a blank line, then a short body explaining *why* if it isn't
   obvious. Example:

       Add retry logic to the upload client

       Network blips were causing spurious failures; retry up to 3 times
       with exponential backoff before surfacing the error.

4. Commit with `git commit -m "<summary>" -m "<body>"`.
5. Run `git log --oneline -1` to confirm the commit landed.

Do NOT push unless the user explicitly asks. Do NOT add co-author trailers or
tool advertisements unless asked.
