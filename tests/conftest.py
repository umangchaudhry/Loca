"""Shared pytest fixtures."""

import io

import pytest
from rich.console import Console


@pytest.fixture
def quiet_console():
    return Console(file=io.StringIO(), force_terminal=False)


@pytest.fixture(autouse=True)
def _isolated_loca_home(tmp_path, monkeypatch):
    """No test may write into the developer's real ~/.loca.

    Sessions, autosaves and per-turn checkpoints are all keyed off this directory,
    so without the override every Agent built by a test left a directory behind in
    the user's home.
    """
    monkeypatch.setenv("LOCA_SESSIONS_DIR", str(tmp_path / "loca-home" / "sessions"))


@pytest.fixture
def make_agent(tmp_path, monkeypatch):
    """Build a hermetic Agent: temp workspace, empty models dir, no global memory,
    non-streaming, auto permissions. Tests inject a fake LLM client as needed.
    """

    def _make(managed_servers: bool = False, **overrides):
        from localagent.agent import Agent
        from localagent.config import Config
        import localagent.memory as memory

        monkeypatch.setattr(memory, "USER_MEMORY", tmp_path / "no-user-agents.md")
        models = tmp_path / "models"
        models.mkdir(exist_ok=True)
        cfg = Config(
            workspace=str(tmp_path),
            models_dir=str(models),
            # A discard port by default: no test may reach a real server (an
            # OpenAI-compatible server running on the developer's machine would
            # otherwise change what these tests observe).
            base_url=overrides.pop("base_url", "http://127.0.0.1:9/v1"),
            stream=False,
            permission_mode=overrides.pop("permission_mode", "auto"),
            **overrides,
        )
        agent = Agent(cfg, console=Console(file=io.StringIO(), force_terminal=False))
        if not managed_servers:
            # Tiers with a `gguf` path would otherwise make the registry spawn a real
            # llama-server for a fixture file full of "x" bytes. Tests that exercise
            # server management build a LlamaServerManager directly, or pass
            # managed_servers=True.
            agent.models.server_manager = None
        return agent

    return _make
