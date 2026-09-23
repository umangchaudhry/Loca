"""Decisions Loca persists on the user's behalf.

Approving something "always" has to outlive the session, or the user answers the same
question every time and stops reading it. Those answers live here rather than in
``loca.toml``: that file is hand-written and commented, and rewriting it with a parser
that cannot preserve comments would damage the user's own work.

Two scopes, both TOML:

* ``~/.loca/settings.toml`` — every project
* ``<workspace>/.loca/settings.toml`` — this project only

    [permissions]
    allow = ["run_shell(git status*)"]
    deny  = ["run_shell(git push*)"]
    ask   = ["write_file(*.env)"]

    [models]           # global only: which .gguf serves which tier
    small = "/Users/me/.loca/models/gpt-oss-20b-mxfp4.gguf"

Loca picks tiers by file size on its own; the ``[models]`` table is only there
for when you disagree with that. Every writer here reads the whole document and
writes it back, so adding a model choice cannot drop your permission rules.
"""

from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - fallback for 3.10
    import tomli as tomllib  # type: ignore

# Read-modify-write, so concurrent writers in one process (the UI pins a model
# on one thread while a permission answer lands on another) must take turns or
# one of them silently drops the other's change.
_WRITE_LOCK = threading.RLock()

BUCKETS = ("allow", "deny", "ask")
SCOPES = ("session", "project", "global")

GLOBAL_SETTINGS = Path.home() / ".loca" / "settings.toml"


def settings_path(scope: str, workspace: Path | str | None = None) -> Path:
    if scope == "global":
        return GLOBAL_SETTINGS
    return Path(workspace or ".").expanduser() / ".loca" / "settings.toml"


def _read_doc(path: Path) -> dict:
    """The whole settings document, or {} if it is missing or unreadable."""
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except Exception:
        return {}  # a hand-broken settings file must not stop Loca from starting


def _write_doc(path: Path, doc: dict) -> None:
    lines = ['# Written by Loca — "always allow" answers and model tier choices.',
             "# Edit freely; Loca rewrites only the tables it owns."]
    perms = doc.get("permissions") or {}
    if any(perms.get(bucket) for bucket in BUCKETS):
        lines += ["", "[permissions]"]
        for bucket in BUCKETS:
            values = perms.get(bucket)
            if values:
                lines.append(f"{bucket} = [{', '.join(_quote(str(v)) for v in values)}]")
    models = doc.get("models") or {}
    if models:
        lines += ["", "[models]"]
        for tier, gguf in models.items():
            lines.append(f"{tier} = {_quote(str(gguf))}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Temp file + rename, like the session snapshots. Two writers — the CLI
    # answering "always allow" while the UI pins a model, say — can otherwise
    # interleave into a file tomllib refuses, and an unreadable settings file
    # loses the permission rules silently. The temp name must be unique per
    # writer, or they race over the temp file instead of over the real one.
    handle, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read(path: Path) -> dict[str, list[str]]:
    data = _read_doc(path)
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
    with _WRITE_LOCK:
        doc = _read_doc(path)
        perms = dict(doc.get("permissions") or {})
        rules = [str(r) for r in (perms.get(bucket) or [])]
        if rule not in rules:
            rules.append(rule)
        perms[bucket] = rules
        doc["permissions"] = perms
        _write_doc(path, doc)
    return path


def load_model_tiers() -> dict[str, str]:
    """Which .gguf the user pinned to each tier. Global only — a model choice is
    about the machine, not about one project."""
    models = _read_doc(GLOBAL_SETTINGS).get("models")
    if not isinstance(models, dict):
        return {}
    return {
        str(tier): str(gguf)
        for tier, gguf in models.items()
        if isinstance(gguf, str) and gguf.strip()
    }


def set_model_tier(tier: str, gguf: str | Path | None) -> Path:
    """Pin a tier to a model file, or clear it with ``None`` to go back to
    Loca's own size-based choice."""
    with _WRITE_LOCK:
        doc = _read_doc(GLOBAL_SETTINGS)
        models = {str(k): str(v) for k, v in (doc.get("models") or {}).items()}
        if gguf:
            models[str(tier)] = str(gguf)
        else:
            models.pop(str(tier), None)
        doc["models"] = models
        _write_doc(GLOBAL_SETTINGS, doc)
    return GLOBAL_SETTINGS


def _quote(value: str) -> str:
    """A TOML basic string. Only rules go in here, so escaping quotes and
    backslashes covers it — tomllib is read-only, so this is hand-emitted."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'
