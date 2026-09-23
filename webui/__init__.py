"""A siloed web UI for Loca.

Nothing in ``localagent`` knows this package exists. The UI drives the ordinary
:class:`localagent.agent.Agent` and turns what it prints into structured events
(see :mod:`webui.bridge`), so the CLI stays the single implementation of the
agent loop and this package can be deleted without touching it.
"""

__all__ = ["main"]

from .server import main
