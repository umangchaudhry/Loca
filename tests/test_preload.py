"""Startup preloading: managed llama-servers start when the session starts, not
on each tier's first use — but only for the tiers that fit the GPU's share of
memory TOGETHER. Each tier's context is auto-sized assuming it has the machine
to itself, so e.g. a 48GB Mac preloads only the default (large) tier and leaves
the small tier lazy, while a bigger machine preloads both."""

import localagent.hardware as hardware
from localagent.config import ModelSpec

_GB = 1024**3


def _two_tier_agent(make_agent, tmp_path, small_bytes=100, large_bytes=200):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "tiny.gguf").write_bytes(b"x" * small_bytes)
    (models / "big.gguf").write_bytes(b"x" * large_bytes)
    return make_agent(
        models={
            "small": ModelSpec(gguf=str(models / "tiny.gguf")),
            "large": ModelSpec(gguf=str(models / "big.gguf")),
        },
        default_tier="large",
    )


def _record_starts(agent, monkeypatch):
    calls = []
    monkeypatch.setattr(agent.llama, "start", lambda tier, spec: calls.append(tier))
    return calls


def test_preloads_all_tiers_when_they_fit_together(make_agent, tmp_path, monkeypatch):
    # Each tiny-gguf server costs ~3.3GB (compute buffers + 4k KV cache); a 10GB
    # budget fits both. The default tier must start first.
    agent = _two_tier_agent(make_agent, tmp_path)
    monkeypatch.setattr(hardware, "gpu_budget_bytes", lambda total_ram=None: 10 * _GB)
    calls = _record_starts(agent, monkeypatch)

    assert agent.preload_local_models() == ["large", "small"]
    assert calls == ["large", "small"]


def test_preloads_only_default_when_both_dont_fit(make_agent, tmp_path, monkeypatch):
    # A 4GB budget holds one ~3.3GB server but not two: the small tier stays lazy.
    agent = _two_tier_agent(make_agent, tmp_path)
    monkeypatch.setattr(hardware, "gpu_budget_bytes", lambda total_ram=None: 4 * _GB)
    calls = _record_starts(agent, monkeypatch)

    assert agent.preload_local_models() == ["large"]
    assert calls == ["large"]


def test_default_preloads_even_if_it_alone_exceeds_budget(make_agent, tmp_path, monkeypatch):
    # It would be loaded on first use regardless — preloading just moves it earlier.
    agent = _two_tier_agent(make_agent, tmp_path)
    monkeypatch.setattr(hardware, "gpu_budget_bytes", lambda total_ram=None: 1 * _GB)
    calls = _record_starts(agent, monkeypatch)

    assert agent.preload_local_models() == ["large"]
    assert calls == ["large"]


def test_vision_tier_stays_lazy(make_agent, tmp_path, monkeypatch):
    # The vision tier is only needed for image turns; don't spend memory on it.
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "big.gguf").write_bytes(b"x" * 200)
    (models / "vl.gguf").write_bytes(b"x" * 100)
    agent = make_agent(
        models={
            "large": ModelSpec(gguf=str(models / "big.gguf")),
            "vision": ModelSpec(gguf=str(models / "vl.gguf")),
        },
        default_tier="large",
        vision_tier="vision",
    )
    monkeypatch.setattr(hardware, "gpu_budget_bytes", lambda total_ram=None: 100 * _GB)
    calls = _record_starts(agent, monkeypatch)

    assert agent.preload_local_models() == ["large"]
    assert calls == ["large"]


def test_missing_gguf_and_remote_tiers_are_skipped(make_agent, tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "big.gguf").write_bytes(b"x" * 200)
    agent = make_agent(
        models={
            "large": ModelSpec(gguf=str(models / "big.gguf")),
            "gone": ModelSpec(gguf=str(models / "deleted.gguf")),
            "remote": ModelSpec(model="qwen3-4b"),
        },
        default_tier="large",
    )
    monkeypatch.setattr(hardware, "gpu_budget_bytes", lambda total_ram=None: 100 * _GB)
    calls = _record_starts(agent, monkeypatch)

    assert agent.preload_local_models() == ["large"]
    assert calls == ["large"]
