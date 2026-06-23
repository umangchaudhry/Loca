"""Task -> model-tier routing.

In ``manual`` mode the default tier is always used. In ``auto`` mode the router
classifies each task and picks a tier: a cheap heuristic handles obvious trivial
cases, and anything else is classified by a quick call to the cheap "router"
model, which chooses among the configured tiers using their descriptions.
"""

from __future__ import annotations

import re

from rich.console import Console

from .config import Config, EFFORT_PROFILES
from .llm import ModelRegistry

# Words that strongly suggest a non-trivial, multi-step or reasoning-heavy task.
_COMPLEX_HINTS = re.compile(
    r"\b(refactor|debug|architect|design|implement|optimi[sz]e|migrate|"
    r"investigate|root\s*cause|why|trace|fix the|test|benchmark|profile|"
    r"concurren|race condition|algorithm|prove|derive|plan)\b",
    re.I,
)


class Router:
    def __init__(self, config: Config, registry: ModelRegistry, console: Console):
        self.config = config
        self.registry = registry
        self.console = console

    def choose_tier(self, task: str) -> str:
        tiers = self.registry.tiers()
        default = self.registry.default_tier()
        if len(tiers) < 2:
            return default

        # Effort overrides tier choice at the extremes; "route" defers to routing.
        pref = EFFORT_PROFILES[self.config.effort]["tier"]
        if pref == "cheap":
            return self.registry.cheapest()
        if pref == "power":
            return self.registry.most_powerful()

        if self.config.routing_mode != "auto":
            return default

        cheap = self.config.router_tier or tiers[0]
        # 1) Cheap heuristic for obviously trivial / obviously complex tasks.
        heuristic = self._heuristic(task, cheap, default)
        if heuristic is not None:
            return heuristic
        # 2) Ask the cheap model to classify.
        return self._classify(task, tiers, default)

    # -- internals -------------------------------------------------------
    def _heuristic(self, task: str, cheap: str, default: str) -> str | None:
        words = task.split()
        if _COMPLEX_HINTS.search(task):
            return default  # the powerful tier
        if len(words) <= 6 and not any(c in task for c in "/.{}();"):
            return cheap  # short, simple-looking request
        return None

    def _classify(self, task: str, tiers: list[str], default: str) -> str:
        catalog = self.registry.describe()
        names = ", ".join(tiers)
        system = (
            "You are a routing classifier. Given a user task and a list of model "
            "tiers, reply with ONLY the single best tier name (one word) to handle "
            "the task. Prefer the cheapest tier that can do a good job; choose a "
            "more powerful tier for complex reasoning, multi-step coding, or "
            "debugging.\n\nTiers:\n" + catalog + f"\n\nValid answers: {names}"
        )
        try:
            client = self.registry.client(self.config.router_tier)
            msg = client.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": task},
                ]
            )
            answer = (msg.content or "").strip().lower()
        except Exception:
            return default
        # Match the answer against a known tier name.
        for tier in tiers:
            if tier.lower() in answer:
                return tier
        return default
