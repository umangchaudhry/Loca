"""Docs must not drift from the code they describe.

- install.sh tells users to `loca --pull <name>`; every name it uses must be a
  real key of the curated catalog (download.CURATED), or the command fails.
- loca.toml.example is the documented config schema; its commented example
  lines must form valid TOML once uncommented (e.g. no [models.<tier>] table
  declared twice).
"""

import re
try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 (see config.py)
    import tomli as tomllib
from pathlib import Path

from localagent.download import CURATED

ROOT = Path(__file__).resolve().parent.parent


def test_install_sh_pull_names_are_curated():
    text = (ROOT / "install.sh").read_text(encoding="utf-8")
    names = re.findall(r"loca --pull\s+(\S+)", text)
    # Ignore placeholders like <name> / [NAME]; real names must be curated keys.
    names = [n for n in names if not re.fullmatch(r"[<\[].*[>\]]", n)]
    assert names, "install.sh should recommend at least one `loca --pull <name>`"
    unknown = [n for n in names if n not in CURATED]
    assert not unknown, (
        f"install.sh recommends models not in download.CURATED: {unknown} "
        f"(curated: {list(CURATED)})"
    )


# A commented-out TOML example line: "# key = value" or "# [table]" / "# [[array]]".
# The value must look like TOML (string/number/array/table/bool) so prose comments
# that merely contain an "=" are not picked up. Double-commented lines
# ("# # key = ...") are alternatives meant to stay off.
_COMMENTED_TOML = re.compile(
    r"^# (\[\[?[A-Za-z0-9_.-]+\]?\]|[A-Za-z0-9_]+\s*=\s*(?:[\"'\[{0-9+-]|true|false).*)$"
)


def test_example_config_active_lines_parse():
    text = (ROOT / "loca.toml.example").read_text(encoding="utf-8")
    tomllib.loads(text)  # the file as shipped must be valid TOML


def test_example_config_commented_examples_parse_once_uncommented():
    text = (ROOT / "loca.toml.example").read_text(encoding="utf-8")
    lines = [m.group(1) for m in map(_COMMENTED_TOML.match, text.splitlines()) if m]
    uncommented = "\n".join(lines)
    # Sanity: the model-tier examples were actually extracted.
    assert "[models.large]" in lines and "[models.vision]" in lines
    data = tomllib.loads(uncommented)  # raises if e.g. a table is declared twice
    # The merged tier examples keep one active variant per tier.
    assert data["models"]["large"]["gguf"]
    assert data["models"]["vision"]["mmproj"]
