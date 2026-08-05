"""ModelRegistry resilience for managed (gguf) tiers: the client cache is not
trusted across calls, and handle_connection_error() decides — connection-class
errors on a managed tier restart the server and are worth retrying; anything a
LIVE server answered (e.g. a 500) is not."""

import httpx
import pytest

from localagent.config import Config, ModelSpec
from localagent.llm import ModelRegistry, _is_connection_error


class _FakeManager:
    """Stands in for LlamaServerManager: hands out base_urls, records calls."""

    def __init__(self, url="http://127.0.0.1:9101/v1"):
        self.url = url
        self.ensures = 0
        self.marked = []

    def ensure(self, tier, spec):
        self.ensures += 1
        return self.url

    def mark_used(self, tier):
        self.marked.append(tier)


def _registry(tmp_path, manager):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    reg = ModelRegistry(
        Config(
            models={
                "large": ModelSpec(gguf=str(gguf)),
                "remote": ModelSpec(model="some-endpoint-model"),
            },
            default_tier="large",
        )
    )
    reg.server_manager = manager
    return reg


def test_client_reensures_every_call_and_marks_use(tmp_path):
    mgr = _FakeManager()
    reg = _registry(tmp_path, mgr)

    first = reg.client("large")
    second = reg.client("large")

    assert first is second  # same base_url: client reused
    assert mgr.ensures == 2  # but liveness was re-checked per call
    assert mgr.marked == ["large", "large"]


def test_client_rebuilds_when_base_url_moves(tmp_path):
    mgr = _FakeManager()
    reg = _registry(tmp_path, mgr)

    first = reg.client("large")
    mgr.url = "http://127.0.0.1:9202/v1"  # the server respawned elsewhere
    second = reg.client("large")

    assert second is not first
    assert second.base_url == "http://127.0.0.1:9202/v1"


def test_connection_error_on_managed_tier_restarts_and_retries(tmp_path):
    mgr = _FakeManager()
    reg = _registry(tmp_path, mgr)
    reg.client("large")
    before = mgr.ensures

    ok = reg.handle_connection_error("large", httpx.ConnectError("refused"))

    assert ok is True
    assert mgr.ensures == before + 1  # server checked/restarted
    assert "large" not in reg._clients  # stale client dropped for rebuild


def test_status_errors_never_trigger_a_restart(tmp_path):
    """A 500 from a live server is a request problem; restarting would drop 20GB
    of loaded weights for nothing."""
    mgr = _FakeManager()
    reg = _registry(tmp_path, mgr)
    reg.client("large")
    before = mgr.ensures

    exc = RuntimeError("boom")
    exc.status_code = 500
    assert reg.handle_connection_error("large", exc) is False
    assert mgr.ensures == before
    assert "large" in reg._clients  # untouched


def test_unmanaged_tier_is_not_restartable(tmp_path):
    reg = _registry(tmp_path, _FakeManager())
    assert reg.handle_connection_error("remote", httpx.ConnectError("refused")) is False
    assert reg.handle_connection_error("nope", httpx.ConnectError("refused")) is False


def test_crash_loop_message_propagates(tmp_path):
    class _GivingUp(_FakeManager):
        def ensure(self, tier, spec):
            raise RuntimeError("crashed 3 times ... running out of memory")

    reg = _registry(tmp_path, _GivingUp())
    with pytest.raises(RuntimeError, match="running out of memory"):
        reg.handle_connection_error("large", TimeoutError("read timed out"))


def test_is_connection_error_classification():
    assert _is_connection_error(httpx.ConnectError("refused"))
    assert _is_connection_error(TimeoutError("read timed out"))
    assert _is_connection_error(ConnectionResetError("reset"))
    status = RuntimeError("internal server error")
    status.status_code = 500
    assert not _is_connection_error(status)
    assert not _is_connection_error(ValueError("bad json"))
