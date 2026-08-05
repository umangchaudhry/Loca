"""Decisions Loca persists on the user's behalf.

Approving something "always" has to outlive the session, or the user answers the same
question every time and stops reading it. Those answers live here rather than in
``loca.toml``: that file is hand-written and commented, and rewriting it with a parser
that cannot preserve comments would damage the user's own work.

Two scopes, both TOML with a single ``[permissions]`` table:

* ``~/.loca/settings.toml`` — every project
* ``<workspace>/.loca/settings.toml`` — this project only

    [permissions]
    allow = ["run_shell(git status*)"]
    deny  = ["run_shell(git push*)"]
    ask   = ["write_file(*.env)"]
"""

from __future__ import annotations

from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - fallback for 3.10
    import tomli as tomllib  # type: ignore

BUCKETS = ("allow", "deny", "ask")
SCOPES = ("session", "project", "global")

GLOBAL_SETTINGS = Path.home() / ".loca" / "settings.toml"


def settings_path(scope: str, workspace: Path | str | None = None) -> Path:
    if scope == "global":
        return GLOBAL_SETTINGS
    return Path(workspace or ".").expanduser() / ".loca" / "settings.toml"


def _read(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except Exception:
        return {}  # a hand-broken settings file must not stop Loca from starting
    perms = data.get("permissions")
    if not isinstance(perms, dict):
        return {}
    return {
        bucket: [str(r) for r in perms.get(bucket, []) if str(r).strip()]
        for bucket in BUCKETS
        if isinstance(perms.get(bucket), list)
    }


def load_permission_rules(workspace: Path | str | None = None) -> dict[str, list[str]]:
    """Persisted allow/deny/ask rules: global first, then this project's.

    Both are merged rather than overriding, because precedence is decided by bucket
    (deny > ask > allow), not by where the rule was written.
    """
    merged: dict[str, list[str]] = {b: [] for b in BUCKETS}
    for scope in ("global", "project"):
        for bucket, rules in _read(settings_path(scope, workspace)).items():
            for rule in rules:
                if rule not in merged[bucket]:
                    merged[bucket].append(rule)
    return merged


def append_rule(
    bucket: str, rule: str, scope: str = "project", workspace: Path | str | None = None
) -> Path:
    """Add one rule to a settings file, preserving the other buckets. Returns the path."""
    if bucket not in BUCKETS:
        raise ValueError(f"bucket must be one of {BUCKETS}")
    if scope not in SCOPES or scope == "session":
        raise ValueError("scope must be 'project' or 'global' (session rules aren't written)")
    path = settings_path(scope, workspace)
    existing = _read(path)
    rules = list(existing.get(bucket, []))
    if rule not in rules:
        rules.append(rule)
    existing[bucket] = rules
    lines = ["# Written by Loca when you chose \"always allow\". Edit freely.", "[permissions]"]
    for name in BUCKETS:
        values = existing.get(name)
        if values:
            body = ", ".join(_quote(v) for v in values)
            lines.append(f"{name} = [{body}]")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _quote(value: str) -> str:
    """A TOML basic string. Only rules go in here, so escaping quotes and
    backslashes covers it — tomllib is read-only, so this is hand-emitted."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'
