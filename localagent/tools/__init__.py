"""Tool registry for Loca.

Each tool is a :class:`Tool` with a JSON-schema description (sent to the model)
and a ``run`` callable. :func:`build_registry` assembles the set of tools that
are enabled for the current configuration.
"""

from __future__ import annotations

from .base import Tool, ToolContext, ToolRegistry
from . import files, shell, search, web, agents, background, notebook, skills as skills_tools


def build_registry(ctx: ToolContext) -> ToolRegistry:
    registry = ToolRegistry(ctx)
    registry.add_many(files.TOOLS)
    registry.add_many(search.TOOLS)
    registry.add_many(shell.TOOLS)
    registry.add_many(background.TOOLS)
    registry.add_many(notebook.TOOLS)
    registry.add_many(skills_tools.TOOLS)
    registry.add_many(agents.TOOLS)
    if ctx.config.enable_web:
        web.apply_search_config(ctx.config)  # resolve search provider + keys
        registry.add_many(web.TOOLS)
    return registry


__all__ = ["Tool", "ToolContext", "ToolRegistry", "build_registry"]
