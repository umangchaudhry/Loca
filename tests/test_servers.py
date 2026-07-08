"""The managed llama-server command picks up KV-cache quantization + flash attention,
which is what lets a big model reach a large context window on a memory-bound Mac.
Servers spawn without blocking (so startup can preload models in the background)
and only ensure() waits for the model to finish loading."""

import io
from types import SimpleNamespace

import pytest
from rich.console import Console

from localagent import servers
from localagent.config import Config, ModelSpec
from localagent.servers import LlamaServerManager


def _mgr(config):
    return LlamaServerManager(config, Console(file=io.StringIO(), force_terminal=False))


class _FakeProc:
    def __init__(self, alive=True):
        self.returncode = None if alive else 1

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = self.returncode if self.returncode is not None else -15

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


def test_build_command_quantizes_kv_and_enables_flash_attn(tmp_path):
    cmd = _mgr(Config()).build_command(  # defaults: kv_cache_type=q8_0, flash_attn=auto
        ModelSpec(gguf=str(tmp_path / "m.gguf"), ctx=65536), 9999
    )
    assert "-ctk" in cmd and "-ctv" in cmd and cmd.count("q8_0") == 2
    fa = cmd.index("-fa")
    assert cmd[fa + 1] == "on"  # auto => on, because the cache is quantized
    c = cmd.index("-c")
    assert cmd[c + 1] == "65536"


def test_build_command_f16_cache_skips_quant_and_flash_attn(tmp_path):
    # f16 cache + auto flash attn => neither flag emitted (llama.cpp's own default applies).
    cmd = _mgr(Config(kv_cache_type="f16")).build_command(
        ModelSpec(gguf=str(tmp_path / "m.gguf")), 9999
    )
    assert "-ctk" not in cmd and "-ctv" not in cmd
    assert "-fa" not in cmd


def test_build_command_flash_attn_can_be_forced_off(tmp_path):
    cmd = _mgr(Config(kv_cache_type="q8_0", flash_attn="off")).build_command(
        ModelSpec(gguf=str(tmp_path / "m.gguf")), 9999
    )
    assert "-ctk" in cmd  # cache still quantized
    fa = cmd.index("-fa")
    assert cmd[fa + 1] == "off"


def _spec(tmp_path):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    return ModelSpec(gguf=str(gguf))


def test_start_spawns_without_waiting_and_is_idempotent(tmp_path, monkeypatch):
    proc = _FakeProc()
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: proc)
    health_polls = []
    monkeypatch.setattr(servers.httpx, "get", lambda *a, **k: health_polls.append(1))
    mgr = _mgr(Config())

    server = mgr.start("large", _spec(tmp_path))

    assert not server.ready.is_set()  # spawned, but never waited for the load
    assert not health_polls
    assert mgr.start("large", _spec(tmp_path)) is server  # no double-spawn
    assert "still loading" in mgr.describe()


def test_ensure_waits_for_health_then_marks_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    monkeypatch.setattr(servers.httpx, "get", lambda *a, **k: SimpleNamespace(status_code=200))
    mgr = _mgr(Config())
    spec = _spec(tmp_path)

    base_url = mgr.ensure("large", spec)

    server = mgr.start("large", spec)  # returns the existing entry
    assert server.ready.is_set()
    assert base_url == server.base_url
    assert "still loading" not in mgr.describe()


def test_ensure_drops_dead_server_so_a_retry_respawns(tmp_path, monkeypatch):
    procs = [_FakeProc(alive=False), _FakeProc()]
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: procs.pop(0))
    monkeypatch.setattr(servers.httpx, "get", lambda *a, **k: SimpleNamespace(status_code=200))
    mgr = _mgr(Config())
    spec = _spec(tmp_path)

    mgr.start("large", spec)  # e.g. the startup preload; the process dies
    with pytest.raises(RuntimeError, match="exited"):
        mgr.ensure("large", spec)

    assert mgr.ensure("large", spec)  # respawns instead of reusing the corpse
    assert not procs  # both fake processes were consumed
