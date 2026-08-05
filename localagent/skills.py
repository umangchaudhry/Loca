"""Skill discovery and loading.

A *skill* is a folder under the skills directory containing a ``SKILL.md`` file.
``SKILL.md`` starts with a small YAML-ish frontmatter block:

    ---
    name: pdf-extraction
    description: Extract text and tables from PDF files using pdfplumber.
    ---

    # Instructions
    ...full instructions the model reads when the skill is loaded...

Only the name + description of each skill are injected into the system prompt
(so the model knows what exists). The full body is pulled in on demand when the
model calls the ``load_skill`` tool — progressive disclosure of instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# The catalog is injected into EVERY request's system prompt, so long skill
# descriptions are a per-request token tax. Cap each entry (word-safe).
CATALOG_DESC_LIMIT = 120


def _clip(text: str, limit: int = CATALOG_DESC_LIMIT) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:—-")
    return cut + "…"


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    body: str

    @property
    def dir(self) -> Path:
        return self.path.parent


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse a minimal ``key: value`` frontmatter block delimited by ``---``."""
    meta: dict[str, str] = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            block = text[3:end].strip()
            body = text[end + 4 :].lstrip("\n")
            for line in block.splitlines():
                if ":" in line:
                    key, _, value = line.partition(":")
                    meta[key.strip().lower()] = value.strip()
            return meta, body
    return meta, text


class SkillManager:
    def __init__(self, dirs: "Path | list[Path]"):
        # One dir (back-compat) or several loaded in order; later dirs override
        # earlier ones by skill name, so project skills beat global (~/.loca) ones.
        self.dirs = [dirs] if isinstance(dirs, (str, Path)) else list(dirs)
        self._skills: dict[str, Skill] = {}
        self.reload()

    def reload(self) -> None:
        self._skills.clear()
        for d in self.dirs:
            d = Path(d)
            if not d.is_dir():
                continue
            for skill_md in sorted(d.glob("*/SKILL.md")):
                text = skill_md.read_text(encoding="utf-8", errors="replace")
                meta, body = _parse_frontmatter(text)
                name = meta.get("name") or skill_md.parent.name
                description = meta.get("description", "(no description)")
                self._skills[name] = Skill(name=name, description=description, path=skill_md, body=body)

    def all(self) -> list[Skill]:
        return list(self._skills.values())

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def catalog(self) -> str:
        """A short listing for the system prompt (descriptions capped)."""
        if not self._skills:
            return "(no skills installed)"
        return "\n".join(f"- {s.name}: {_clip(s.description)}" for s in self.all())
