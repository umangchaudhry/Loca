"""Managed llama-server lifecycle: command construction (KV quantization + flash
attention), non-blocking spawn, crash detection with bounded restart, the memory
arbiter (evict / shrink / refuse), per-tier logs, the run-file registry, and
orphan reaping/adoption. No real llama-server is ever started: subprocess.Popen
and httpx.get are faked."""

import io
import json
import time
from types import SimpleNamespace

import pytest
from rich.console import Console

import localagent.hardware as hardware
from localagent import servers
from localagent.config import Config, ModelSpec
from localagent.servers import LlamaServerManager

_GB = 1024**3


@pytest.fixture(autouse=True)
def _roomy_budget(monkeypatch):
    """Hermetic default: plenty of GPU budget, so only tests that pin a small
    budget exercise the arbiter's evict/shrink/refuse paths."""
    monkeypatch.setattr(hardware, "gpu_budget_bytes", lambda total_ram=None: 100 * _GB)


def _mgr(config, tmp_path=None):
    mgr = LlamaServerManager(config, Console(file=io.StringIO(), force_terminal=False))
    if tmp_path is not None:  # keep logs/run-files out of the real ~/.loca
        mgr.log_dir = tmp_path / "logs"
        mgr.run_dir = tmp_path / "run"
    mgr.restart_backoff = 0.0  # no sleeps in tests
    return mgr


class _FakeProc:
    _next_pid = 40000

    def __init__(self, alive=True):
        self.returncode = None if alive else 1
        _FakeProc._next_pid += 1
        self.pid = _FakeProc._next_pid

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = self.returncode if self.returncode is not None else -15

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


def _health_ok(monkeypatch):
    monkeypatch.setattr(
        servers.httpx, "get", lambda *a, **k: SimpleNamespace(status_code=200)
    )


def _fixed_budget(monkeypatch, budget):
    monkeypatch.setattr(hardware, "gpu_budget_bytes", lambda total_ram=None: budget)


def _spec(tmp_path, name="m.gguf", ctx=0, port=0, size=1):
    gguf = tmp_path / name
    if not gguf.exists():
        gguf.write_bytes(b"x" * size)
    return ModelSpec(gguf=str(gguf), ctx=ctx, port=port)


# -- command construction ---------------------------------------------------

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


def test_build_command_flash_attn_off_forces_f16_cache(tmp_path):
    # llama.cpp refuses a quantized KV cache without flash attention — that pair
    # would build a command that never starts. Honor flash_attn=off, drop the quant.
    out = io.StringIO()
    mgr = LlamaServerManager(
        Config(kv_cache_type="q8_0", flash_attn="off"),
        Console(file=out, force_terminal=False),
    )
    cmd = mgr.build_command(ModelSpec(gguf=str(tmp_path / "m.gguf")), 9999)
    assert "-ctk" not in cmd and "-ctv" not in cmd  # quantization dropped
    fa = cmd.index("-fa")
    assert cmd[fa + 1] == "off"  # the user's explicit choice is kept
    assert "f16" in out.getvalue()  # and the fallback is announced


# -- spawn / ensure ----------------------------------------------------------

def test_start_spawns_without_waiting_and_is_idempotent(tmp_path, monkeypatch):
    proc = _FakeProc()
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: proc)
    health_polls = []
    monkeypatch.setattr(servers.httpx, "get", lambda *a, **k: health_polls.append(1))
    mgr = _mgr(Config(), tmp_path)

    server = mgr.start("large", _spec(tmp_path))

    assert not server.ready.is_set()  # spawned, but never waited for the load
    assert not health_polls
    assert mgr.start("large", _spec(tmp_path)) is server  # no double-spawn
    assert "still loading" in mgr.describe()


def test_ensure_waits_for_health_then_marks_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    mgr = _mgr(Config(), tmp_path)
    spec = _spec(tmp_path)

    base_url = mgr.ensure("large", spec)

    server = mgr.start("large", spec)  # returns the existing entry
    assert server.ready.is_set()
    assert base_url == server.base_url
    assert "still loading" not in mgr.describe()
    assert mgr.resident_tiers() == ["large"]


def test_ensure_respawns_a_server_that_died_before_ready(tmp_path, monkeypatch):
    # e.g. the startup preload's process was killed while the model loaded:
    # ensure() must respawn instead of reusing (or forever fearing) the corpse.
    procs = [_FakeProc(alive=False), _FakeProc()]
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: procs.pop(0))
    _health_ok(monkeypatch)
    mgr = _mgr(Config(), tmp_path)
    spec = _spec(tmp_path)

    mgr.start("large", spec)  # the preload; this process is already dead
    assert mgr.ensure("large", spec)  # respawns transparently
    assert not procs  # both fake processes were consumed


def test_death_during_load_raises_with_log_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc(alive=False))
    _health_ok(monkeypatch)
    mgr = _mgr(Config(), tmp_path)

    with pytest.raises(RuntimeError, match="exited") as exc:
        mgr.ensure("large", _spec(tmp_path))
    # the error carries the per-tier log tail, whose first lines are the command
    assert "last lines of" in str(exc.value)
    assert "-m" in str(exc.value)


# -- crash detection + bounded restart ----------------------------------------

def test_restart_after_post_ready_death_gets_new_port_and_counts(tmp_path, monkeypatch):
    ports = iter(range(9101, 9199))
    monkeypatch.setattr(servers, "_free_port", lambda: next(ports))
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    mgr = _mgr(Config(), tmp_path)
    spec = _spec(tmp_path)

    url1 = mgr.ensure("large", spec)
    mgr._servers["large"].proc.returncode = -9  # OOM-killed after becoming ready

    url2 = mgr.ensure("large", spec)  # detected on the fast path, restarted

    assert url2 != url1  # the respawn lands on a new port
    assert mgr.restarts("large") == 1
    assert mgr.resident_tiers() == ["large"]


def test_crash_loop_gives_up_with_teaching_message(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    mgr = _mgr(Config(), tmp_path)
    spec = _spec(tmp_path)

    mgr.ensure("large", spec)
    for _ in range(2):  # two crashes -> two successful restarts
        mgr._servers["large"].proc.returncode = -9
        mgr.ensure("large", spec)
    mgr._servers["large"].proc.returncode = -9  # third crash inside the window

    with pytest.raises(RuntimeError, match="running out of memory") as exc:
        mgr.ensure("large", spec)
    assert "ctx" in str(exc.value)  # names the fix, not just the failure
    assert mgr.restarts("large") == 2


def test_client_rebuilds_when_the_server_moved_ports(tmp_path, monkeypatch):
    """ModelRegistry.client() must not trust its cache for gguf tiers: after a
    respawn the base_url changes, and the cached client points at the corpse."""
    from localagent.llm import ModelRegistry

    ports = iter(range(9301, 9399))
    monkeypatch.setattr(servers, "_free_port", lambda: next(ports))
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    spec = _spec(tmp_path)
    reg = ModelRegistry(Config(models={"large": spec}, default_tier="large"))
    reg.server_manager = _mgr(Config(), tmp_path)

    first = reg.client("large")
    assert first is reg.client("large")  # alive server: the client is reused

    reg.server_manager._servers["large"].proc.returncode = -9  # dies
    second = reg.client("large")
    assert second is not first
    assert second.base_url != first.base_url


# -- the memory arbiter --------------------------------------------------------

def test_arbiter_evicts_idle_non_default_tier_lru(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    _fixed_budget(monkeypatch, 4 * _GB)  # fits one ~3.6GB server, not two
    mgr = _mgr(Config(default_tier="large"), tmp_path)

    mgr.ensure("small", _spec(tmp_path, "small.gguf", ctx=8192))
    mgr._servers["small"].last_used = time.monotonic() - 120  # idle > 60s

    mgr.start("vision", _spec(tmp_path, "vl.gguf", ctx=8192))

    assert "small" not in mgr._servers  # evicted (LRU, idle, non-default)
    assert "vision" in mgr._servers


def test_arbiter_prefers_an_idle_victim_over_a_recently_used_one(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    _fixed_budget(monkeypatch, 9 * _GB)  # room for two of these servers, not three
    mgr = _mgr(Config(default_tier="large"), tmp_path)
    mgr.idle_evict_seconds = 60

    mgr.ensure("small", _spec(tmp_path, "small.gguf", ctx=8192))
    mgr.ensure("vision", _spec(tmp_path, "vl.gguf", ctx=8192))
    mgr._servers["small"].last_used = time.monotonic() - 600  # idle
    mgr.mark_used("vision")  # just used

    mgr.start("other", _spec(tmp_path, "other.gguf", ctx=8192))

    assert "small" not in mgr._servers  # the idle one goes first
    assert "vision" in mgr._servers


def test_arbiter_evicts_a_recently_used_tier_rather_than_failing_the_turn(tmp_path, monkeypatch):
    """Two large models often cannot co-reside at all on a memory-bound Mac. Refusing
    would make the requested tier permanently unreachable; a reload costs ~15s."""
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    _fixed_budget(monkeypatch, 4 * _GB)
    mgr = _mgr(Config(default_tier="large"), tmp_path)

    mgr.ensure("small", _spec(tmp_path, "small.gguf", ctx=8192))
    mgr.mark_used("small")  # used seconds ago

    mgr.start("vision", _spec(tmp_path, "vl.gguf", ctx=8192))

    assert "small" not in mgr._servers
    assert "vision" in mgr._servers


def test_arbiter_shrinks_incoming_ctx_to_fit(tmp_path, monkeypatch):
    cmds = []

    def popen(cmd, **k):
        cmds.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(servers.subprocess, "Popen", popen)
    _health_ok(monkeypatch)
    _fixed_budget(monkeypatch, 8 * _GB)
    mgr = _mgr(Config(default_tier="large"), tmp_path)

    mgr.ensure("large", _spec(tmp_path, "big.gguf", ctx=8192))  # default: resident
    incoming = _spec(tmp_path, "small.gguf", ctx=65536)
    mgr.start("small", incoming)

    got = mgr._servers["small"]
    assert 8192 <= got.effective_ctx < 65536  # reduced to what fits
    assert got.effective_ctx % 4096 == 0
    c = cmds[-1].index("-c")
    assert cmds[-1][c + 1] == str(got.effective_ctx)  # the server gets the truth
    assert incoming.ctx == 65536  # the registry's spec was NOT mutated


def test_arbiter_refuses_when_nothing_can_be_freed(tmp_path, monkeypatch):
    """With nothing left to evict and not even the minimum context fitting, the only
    honest answer is an error that names the shortfall and the fix."""
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    _fixed_budget(monkeypatch, 2 * _GB)  # smaller than the model's weights alone
    mgr = _mgr(Config(default_tier="large"), tmp_path)

    with pytest.raises(RuntimeError, match="small") as exc:
        mgr.start("small", _spec(tmp_path, "small.gguf", ctx=65536))
    assert "GB" in str(exc.value)  # names the shortfall
    assert "ctx" in str(exc.value)  # and the fix


def test_arbiter_default_tier_always_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    _fixed_budget(monkeypatch, 1)  # nothing "fits"
    mgr = _mgr(Config(default_tier="large"), tmp_path)

    server = mgr.start("large", _spec(tmp_path, "big.gguf", ctx=65536))

    assert server.effective_ctx == 65536  # full ctx, no shrink, no refusal


# -- fixed ports ---------------------------------------------------------------

def _fake_http(monkeypatch, model_path="", healthy=True):
    def get(url, timeout=None):
        if url.endswith("/health"):
            return SimpleNamespace(status_code=200 if healthy else 503)
        if url.endswith("/props"):
            return SimpleNamespace(status_code=200, json=lambda: {"model_path": model_path})
        return SimpleNamespace(status_code=404)

    monkeypatch.setattr(servers.httpx, "get", get)


def test_fixed_port_adopts_matching_server(tmp_path, monkeypatch):
    spec = _spec(tmp_path, ctx=8192, port=7777)
    _fake_http(monkeypatch, model_path=spec.gguf)
    monkeypatch.setattr(
        servers.subprocess, "Popen",
        lambda *a, **k: pytest.fail("must not spawn on an occupied port"),
    )
    mgr = _mgr(Config(), tmp_path)

    server = mgr.start("large", spec)

    assert server.adopted and not server.owned  # attached, and never killed on exit
    assert server.ready.is_set()
    assert server.base_url.endswith(":7777/v1")


def test_fixed_port_refuses_a_strangers_model(tmp_path, monkeypatch):
    spec = _spec(tmp_path, ctx=8192, port=7777)
    _fake_http(monkeypatch, model_path="/somewhere/else.gguf")
    mgr = _mgr(Config(), tmp_path)

    with pytest.raises(RuntimeError, match="already serving"):
        mgr.start("large", spec)


# -- logs, run files, diagnostics ------------------------------------------------

def test_spawn_logs_command_and_rotates(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    mgr = _mgr(Config(), tmp_path)
    spec = _spec(tmp_path)

    mgr.ensure("large", spec)
    log = tmp_path / "logs" / "large.log"
    assert log.is_file()
    assert spec.gguf in log.read_text()  # first lines = the exact command

    mgr.stop("large")
    mgr.ensure("large", spec)
    assert (tmp_path / "logs" / "large.log.1").is_file()  # one generation kept


def test_run_file_written_on_spawn_and_removed_on_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    mgr = _mgr(Config(), tmp_path)

    mgr.ensure("large", _spec(tmp_path))
    server = mgr._servers["large"]
    run_file = tmp_path / "run" / f"{server.port}.json"
    info = json.loads(run_file.read_text())
    assert info["tier"] == "large" and info["pid"] == server.pid
    assert info["gguf"].endswith("m.gguf")

    mgr.stop_all()
    assert not run_file.exists()


def test_diagnostics_reports_state_and_dead_server_log_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    mgr = _mgr(Config(), tmp_path)
    mgr.ensure("large", _spec(tmp_path))

    report = mgr.diagnostics()
    assert "GPU budget" in report
    assert "large" in report and "ready" in report and "restarts 0" in report

    mgr._servers["large"].proc.returncode = -9
    report = mgr.diagnostics()
    assert "DEAD" in report
    assert "large.log" in report  # points at (and quotes) the log


# -- orphan reaping / adoption ----------------------------------------------------

def _run_file(mgr, port, **overrides):
    mgr.run_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "pid": 12345, "port": port, "tier": "large", "gguf": "/x/m.gguf",
        "ctx": 8192, "owner": 99999, "started": time.time(),
    }
    info.update(overrides)
    (mgr.run_dir / f"{port}.json").write_text(json.dumps(info))
    return mgr.run_dir / f"{port}.json"


def test_reap_deletes_stale_run_files(tmp_path, monkeypatch):
    mgr = _mgr(Config(), tmp_path)
    monkeypatch.setattr(servers, "_pid_alive", lambda pid: False)
    f = _run_file(mgr, 9001)
    (mgr.run_dir / "garbage.json").write_text("not json")

    assert mgr.reap_or_adopt() == []
    assert not f.exists()
    assert not (mgr.run_dir / "garbage.json").exists()


def test_reap_leaves_recycled_pids_alone(tmp_path, monkeypatch):
    mgr = _mgr(Config(), tmp_path)
    monkeypatch.setattr(servers, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(mgr, "_process_command", lambda pid: "/usr/bin/python other.py")
    killed = []
    monkeypatch.setattr(servers.os, "kill", lambda pid, sig: killed.append(pid))
    f = _run_file(mgr, 9002)

    mgr.reap_or_adopt()

    assert not f.exists()  # forgotten
    assert killed == []  # but the innocent process was not touched


def test_reap_kills_ownerless_orphan(tmp_path, monkeypatch):
    mgr = _mgr(Config(), tmp_path)
    monkeypatch.setattr(servers, "_pid_alive", lambda pid: pid == 12345)  # owner dead
    monkeypatch.setattr(mgr, "_process_command", lambda pid: "llama-server -m /x/m.gguf")
    monkeypatch.setattr(mgr, "_healthy", lambda port: False)  # still loading / wedged
    killed = []
    monkeypatch.setattr(servers.os, "kill", lambda pid, sig: killed.append(pid))
    f = _run_file(mgr, 9003)

    mgr.reap_or_adopt()

    assert killed == [12345]
    assert not f.exists()


def test_reap_adopts_healthy_server_for_a_configured_tier(tmp_path, monkeypatch):
    spec = _spec(tmp_path, "big.gguf", ctx=8192)
    mgr = _mgr(Config(models={"large": spec}, default_tier="large"), tmp_path)
    monkeypatch.setattr(servers, "_pid_alive", lambda pid: pid == 12345)  # owner dead
    monkeypatch.setattr(mgr, "_process_command", lambda pid: f"llama-server -m {spec.gguf}")
    monkeypatch.setattr(mgr, "_healthy", lambda port: True)
    monkeypatch.setattr(mgr, "_props", lambda port: {"model_path": spec.gguf})
    _run_file(mgr, 9004, gguf=spec.gguf)

    assert mgr.reap_or_adopt() == ["large"]

    server = mgr._servers["large"]
    assert server.ready.is_set() and server.adopted
    assert server.owned  # its owner is gone: we take responsibility for it
    assert server.base_url.endswith(":9004/v1")
    assert mgr.resident_tiers() == ["large"]


def test_reap_never_kills_a_living_owners_server(tmp_path, monkeypatch):
    mgr = _mgr(Config(), tmp_path)  # no tiers configured -> nothing to adopt
    monkeypatch.setattr(servers, "_pid_alive", lambda pid: True)  # owner alive too
    monkeypatch.setattr(mgr, "_process_command", lambda pid: "llama-server -m /x/m.gguf")
    monkeypatch.setattr(mgr, "_healthy", lambda port: True)
    monkeypatch.setattr(mgr, "_props", lambda port: {"model_path": "/x/m.gguf"})
    killed = []
    monkeypatch.setattr(servers.os, "kill", lambda pid, sig: killed.append(pid))
    f = _run_file(mgr, 9005)

    mgr.reap_or_adopt()

    assert killed == []
    assert f.exists()  # still that instance's server; its file stays


def test_reap_takes_ownership_of_a_server_this_process_started(tmp_path, monkeypatch):
    """The web UI keeps models loaded across a workspace switch, and the next
    session adopts them. Its owner pid is still alive — it is this process — but
    the manager that spawned it is gone, so the new one must own it or nobody can
    unload it (and the arbiter would "evict" it without freeing any memory)."""
    spec = _spec(tmp_path, "big.gguf", ctx=8192)
    mgr = _mgr(Config(models={"large": spec}, default_tier="large"), tmp_path)
    monkeypatch.setattr(servers, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(mgr, "_process_command", lambda pid: f"llama-server -m {spec.gguf}")
    monkeypatch.setattr(mgr, "_healthy", lambda port: True)
    monkeypatch.setattr(mgr, "_props", lambda port: {"model_path": spec.gguf})
    _run_file(mgr, 9006, gguf=spec.gguf, owner=servers.os.getpid())

    assert mgr.reap_or_adopt() == ["large"]
    assert mgr._servers["large"].owned


def test_arbiter_never_evicts_a_server_it_does_not_own(tmp_path, monkeypatch):
    """Evicting an unowned server only forgot it — the process kept its memory —
    so the spawn that followed ran Metal out of memory ("Compute error")."""
    monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: _FakeProc())
    _health_ok(monkeypatch)
    _fixed_budget(monkeypatch, 4 * _GB)  # fits one ~3.6GB server, not two
    mgr = _mgr(Config(default_tier="small"), tmp_path)
    killed = []
    monkeypatch.setattr(servers.os, "kill", lambda pid, sig: killed.append(pid))

    mgr.ensure("large", _spec(tmp_path, "big.gguf", ctx=8192))
    foreign = mgr._servers["large"]
    foreign.owned = False  # another live Loca's server, adopted for use only
    foreign.last_used = time.monotonic() - 600

    with pytest.raises(RuntimeError, match="Not enough memory"):
        mgr.start("vision", _spec(tmp_path, "vl.gguf", ctx=8192))

    assert mgr._servers["large"] is foreign and foreign.proc.poll() is None
    assert "vision" not in mgr._servers


def test_build_command_small_ubatch_for_dense_bias_models(tmp_path, monkeypatch):
    # Inkling 2's relative-position bias keeps llama.cpp off flash attention, so its
    # compute buffer grows with n_ctx x n_ubatch: Loca passes a small -ub for it.
    from localagent import ggufmeta

    monkeypatch.setattr(ggufmeta, "model_meta", lambda p: {"architecture": "inkling2_loop"})
    cmd = _mgr(Config()).build_command(ModelSpec(gguf=str(tmp_path / "m.gguf")), 9999)
    assert cmd[cmd.index("-ub") + 1] == "128"
    # ...placed before user args, so a user's own -ub still wins (llama.cpp takes the last)
    cmd = _mgr(Config(llama_server_args=["-ub", "256"])).build_command(
        ModelSpec(gguf=str(tmp_path / "m.gguf")), 9999
    )
    assert [cmd[i + 1] for i, a in enumerate(cmd) if a == "-ub"] == ["128", "256"]

    monkeypatch.setattr(ggufmeta, "model_meta", lambda p: {"architecture": "qwen35moe"})
    cmd = _mgr(Config()).build_command(ModelSpec(gguf=str(tmp_path / "m.gguf")), 9999)
    assert "-ub" not in cmd
