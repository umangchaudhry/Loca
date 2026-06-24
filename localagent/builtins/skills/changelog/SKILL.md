---
name: changelog
description: Generate a grouped changelog or release notes from git history. Use when asked to write a changelog, release notes, or to summarize commits since a tag/version.
---

# Changelog

This skill ships a helper script next to it — an example of a skill bundling an
**executable**, not just instructions. Let the script do the deterministic git
parsing; you focus on the wording.

## Steps

1. Run the bundled script. It lives in this skill's directory (the path is printed
   in the "Skill directory:" line shown when you loaded this skill). Call it with
   `run_shell`:

       python <skill_dir>/changelog.py [SINCE_REF]

   With no argument it ranges from the latest tag to HEAD (or the whole history if
   there are no tags). Pass a tag or commit — e.g. `python <skill_dir>/changelog.py v1.2.0`
   — to scope it.

2. The script groups commits by Conventional-Commit type (feat / fix / perf / …)
   and flags breaking changes. Take its output and **polish** it: drop noise (merge
   commits, version bumps), combine duplicates, and rewrite terse subjects into
   clear, user-facing notes. Do not invent entries that aren't in the output.

3. If the user wants a particular format (Keep a Changelog, a version + date
   heading, grouped differently), reshape the script's output to match.

Prefer the script over hand-parsing `git log` — it's reliable and frees you to
spend your effort on clarity, not plumbing.
