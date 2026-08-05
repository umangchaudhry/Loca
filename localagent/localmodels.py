"""Discovery of locally-downloaded GGUF model files, plus per-model sampling profiles.

The **models directory** (default ``~/.loca/models``, configurable via ``models_dir``)
is the user-controlled source of truth for local models: download any ``.gguf`` into
it — from Hugging Face or anywhere — and Loca discovers it, applies a sensible
sampling profile, and lets you run or switch to it (``/model``, ``loca --models``).
No LM Studio, no config editing required.

* Sharded GGUFs (``foo-00001-of-00003.gguf``) are grouped: only the first shard is
  listed and handed to ``llama-server``, which loads the remaining shards itself.
* Sampling profiles are matched by a substring of the model's filename, because the
  right settings differ sharply by family (e.g. gpt-oss needs temperature 1.0 with
  repetition penalty disabled; Qwen3-Coder wants temp 0.7 / top-p 0.8 / top-k 20).
  Sources for these values are cited in the README.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODELS_DIR = Path.home() / ".loca" / "models"

# foo-00001-of-00003.gguf  ->  base="foo", idx=1, total=3
_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)

# Per-family sampling. First keyword match wins, so order most-specific first.
# Keys not present here fall back to the server default. See README "Sampling".
_PROFILES: list[tuple[tuple[str, ...], dict]] = [
    # gpt-oss (Harmony): OpenAI says temp 1.0 / top_p 1.0 and NO repetition penalty.
    (("gpt-oss", "gpt_oss"), {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0}),
    # Qwen3 *thinking* / hybrid models (Qwen3-Thinking-2507, Qwen3.5/3.6) — Qwen-recommended.
    (("qwen3-thinking", "a3b-thinking", "thinking-2507", "qwen3.6", "qwen3_6", "qwen3.5", "qwen3_5"),
     {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}),
    # Qwen3-Coder / Qwen3 / Qwen2.5 (Qwen-recommended).
    (("qwen3-coder", "qwen3coder", "qwen3", "qwen2.5", "qwen2_5", "qwen25", "qwen"),
     {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.05}),
    # Mistral family (Devstral/Codestral/Ministral) — low temperature, no penalty.
    (("devstral", "codestral", "ministral", "magistral", "mistral", "mixtral"),
     {"temperature": 0.15, "top_p": 1.0, "repeat_penalty": 1.0}),
    (("glm-4", "glm4", "glm"), {"temperature": 0.6, "top_p": 0.95, "repeat_penalty": 1.0}),
    (("llama-3", "llama3", "llama"), {"temperature": 0.6, "top_p": 0.9, "repeat_penalty": 1.0}),
    (("deepseek",), {"temperature": 0.6, "top_p": 0.95, "repeat_penalty": 1.0}),
    (("gemma",), {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "repeat_penalty": 1.0}),
]

# Used for an unrecognized *local* gguf (a moderate, coding-friendly default).
DEFAULT_PROFILE = {"temperature": 0.3, "top_p": 0.95, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.1}


def profile_for(name: str) -> dict | None:
    """Return the sampling profile for a model file/id, or None if unrecognized."""
    n = (name or "").lower()
    for keys, prof in _PROFILES:
        if any(k in n for k in keys):
            return dict(prof)
    return None


# Per-family reasoning controls, keyed off Loca's effort level (sent via
# extra_body) — so effort scales *real* thinking, not just tier/steps.
#   gpt-oss: reasoning_effort low/medium/high. It must travel inside
#     ``chat_template_kwargs`` — llama.cpp passes those variables to the model's
#     chat template (which is what reads reasoning_effort); a top-level
#     ``reasoning_effort`` body field is an OpenAI-API-ism llama.cpp never reads,
#     so it silently did nothing.
#   hybrid models (Qwen3.5/3.6 — thinking is optional): at LOW effort, turn
#     thinking off entirely via the template's ``enable_thinking`` switch. Never
#     for always-thinking families (DeepSeek-R1 distills, QwQ, *-Thinking-*):
#     their templates have no such switch and forcing it breaks or is ignored.
#   thinking models otherwise: a reasoning-token budget
#     (thinking_budget_tokens), verified to change reasoning length. None =
#     uncapped (think freely). Budgets are kept generous — very tight budgets
#     hurt quality.
_GPT_OSS_EFFORT = {"low": "low", "medium": "medium", "high": "high", "max": "high"}
_THINK_BUDGET = {"low": 512, "medium": 2048, "high": 8192, "max": None}
_THINKING_FAMILIES = (
    "thinking", "qwen3.6", "qwen3_6", "qwen3.5", "qwen3_5",
    "deepseek-r1", "deepseek_r1", "qwq", "nemotron", "cogito", "magistral",
)
# Families whose chat template supports toggling thinking on/off per request.
_HYBRID_FAMILIES = ("qwen3.6", "qwen3_6", "qwen3.5", "qwen3_5")
# Markers of ALWAYS-thinking variants: even a hybrid family name plus one of
# these is a thinking-only model (e.g. Qwen3-…-Thinking-2507) with no toggle.
_ALWAYS_THINKING = ("thinking", "deepseek-r1", "deepseek_r1", "qwq", "r1-distill")


def _is_hybrid(n: str) -> bool:
    return any(k in n for k in _HYBRID_FAMILIES) and not any(
        k in n for k in _ALWAYS_THINKING
    )


def reasoning_request(name: str, effort: str) -> dict:
    """Per-request reasoning controls for a model family at the given effort level."""
    n = (name or "").lower()
    if "gpt-oss" in n or "gpt_oss" in n:
        return {
            "chat_template_kwargs": {
                "reasoning_effort": _GPT_OSS_EFFORT.get(effort, "medium")
            }
        }
    if any(k in n for k in _THINKING_FAMILIES):
        if effort == "low" and _is_hybrid(n):
            return {"chat_template_kwargs": {"enable_thinking": False}}
        budget = _THINK_BUDGET.get(effort, 2048)
        return {"thinking_budget_tokens": budget} if budget is not None else {}
    return {}


def resolve_models_dir(models_dir: str | Path | None) -> Path:
    """Resolve the configured models directory (empty/unset => the default)."""
    if not models_dir:
        return DEFAULT_MODELS_DIR
    return Path(models_dir).expanduser()


@dataclass
class LocalModel:
    name: str  # filename without extension / shard suffix
    path: Path  # the (first) gguf file to hand to llama-server
    size: int  # total bytes across all shards
    files: int = 1  # number of shard files (1 = standalone)

    @property
    def size_gb(self) -> float:
        return self.size / 1e9

    def matches(self, query: str) -> bool:
        q = (query or "").lower()
        return bool(q) and (q in self.name.lower() or q in self.path.name.lower())

    def profile(self) -> dict:
        """Sampling profile for this model (family match, else the generic default)."""
        return profile_for(self.path.name) or dict(DEFAULT_PROFILE)


def discover(models_dir: str | Path | None) -> list[LocalModel]:
    """Find local GGUF models in the models directory, sorted smallest-first.

    Smallest-first ordering lets callers map the first entry to a fast/cheap tier
    and the last to a powerful one.
    """
    base = resolve_models_dir(models_dir)
    if not base.is_dir():
        return []
    shard_groups: dict[str, list[Path]] = {}
    singles: list[Path] = []
    for p in sorted(base.glob("*.gguf")):
        if not p.is_file():
            continue
        m = _SHARD_RE.match(p.name)
        if m:
            shard_groups.setdefault(m.group("base"), []).append(p)
        else:
            singles.append(p)

    out: list[LocalModel] = []
    for p in singles:
        try:
            out.append(LocalModel(name=p.stem, path=p, size=p.stat().st_size))
        except OSError:
            continue
    for base_name, paths in shard_groups.items():
        paths.sort()
        try:
            total = sum(pp.stat().st_size for pp in paths)
        except OSError:
            continue
        out.append(LocalModel(name=base_name, path=paths[0], size=total, files=len(paths)))

    out.sort(key=lambda m: m.size)
    return out
