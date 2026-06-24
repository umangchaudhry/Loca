#!/usr/bin/env python3
"""Group git commits into a changelog by Conventional-Commit type.

Bundled with the `changelog` skill as an example of a skill shipping an executable
helper: the deterministic git parsing lives here (reliable), so the model only has
to polish the wording. Standard library only.

Usage:
    python changelog.py [SINCE_REF]

With no argument, ranges from the latest tag to HEAD (or the full history if there
are no tags). Pass a tag or commit (e.g. v1.2.0) to scope it explicitly.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import OrderedDict

# Conventional-Commit type -> changelog section heading, in display order.
TYPES = OrderedDict([
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("perf", "Performance"),
    ("refactor", "Refactoring"),
    ("docs", "Documentation"),
    ("test", "Tests"),
    ("build", "Build"),
    ("ci", "CI"),
    ("chore", "Chores"),
])

_SUBJECT_RE = re.compile(r"^(\w+)(?:\([^)]*\))?(!)?:\s*(.+)$")


def _git(*args: str) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True)
    return proc.stdout.strip()


def _default_since() -> str:
    return _git("describe", "--tags", "--abbrev=0")  # "" if there are no tags


def build_changelog(since: str) -> str:
    rng = f"{since}..HEAD" if since else "HEAD"
    log = _git("log", rng, "--pretty=format:%s")
    if not log:
        return f"No commits in range {rng!r}."

    groups: "OrderedDict[str, list[str]]" = OrderedDict((k, []) for k in TYPES)
    breaking: list[str] = []
    other: list[str] = []
    for line in log.splitlines():
        m = _SUBJECT_RE.match(line)
        if m and m.group(1) in TYPES:
            (breaking if m.group(2) else groups[m.group(1)]).append(m.group(3))
        else:
            other.append(line)

    out: list[str] = [f"## Changes since {since}" if since else "## Changes"]
    if breaking:
        out.append("\n### ⚠ Breaking changes")
        out += [f"- {s}" for s in breaking]
    for key, title in TYPES.items():
        if groups[key]:
            out.append(f"\n### {title}")
            out += [f"- {s}" for s in groups[key]]
    if other:
        out.append("\n### Other")
        out += [f"- {s}" for s in other]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    since = argv[1] if len(argv) > 1 else _default_since()
    print(build_changelog(since))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
