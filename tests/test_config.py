import pytest

from localagent.config import (
    Config,
    ModelSpec,
    _autodiscover_models,
    _coerce_models,
    _spec_from_local,
)
from localagent.llm import ModelRegistry
from localagent.localmodels import LocalModel


def test_autodiscover_one_model(tmp_path):
    (tmp_path / "solo.gguf").write_bytes(b"x" * 100)
    models = _autodiscover_models(str(tmp_path))
    assert set(models) == {"default"}
    assert models["default"].gguf.endswith("solo.gguf")


def test_autodiscover_two_models_small_and_large(tmp_path):
    (tmp_path / "big-qwen3-coder.gguf").write_bytes(b"x" * 2000)
    (tmp_path / "small-gpt-oss.gguf").write_bytes(b"x" * 500)
    models = _autodiscover_models(str(tmp_path))
    assert set(models) == {"small", "large"}
    assert models["small"].gguf.endswith("small-gpt-oss.gguf")
    assert models["large"].gguf.endswith("big-qwen3-coder.gguf")


def test_autodiscover_empty(tmp_path):
    assert _autodiscover_models(str(tmp_path)) == {}


def test_spec_from_local_applies_profile(tmp_path):
    p = tmp_path / "gpt-oss-20b.gguf"
    p.write_bytes(b"x")
    spec = _spec_from_local(LocalModel(name="gpt-oss-20b", path=p, size=1))
    assert spec.temperature == 1.0 and spec.repeat_penalty == 1.0
    assert spec.ctx >= 8192 and spec.ctx % 4096 == 0  # context auto-sized to the machine


def test_normalized_rejects_bad_mode():
    with pytest.raises(ValueError):
        Config(permission_mode="bogus").normalized()


def test_coerce_models_shorthand():
    out = _coerce_models({"small": "some-model-id"})
    assert isinstance(out["small"], ModelSpec) and out["small"].model == "some-model-id"


def test_sampling_for_local_gguf(tmp_path):
    p = tmp_path / "gpt-oss-20b.gguf"
    p.write_bytes(b"x")
    reg = ModelRegistry(Config(models={"large": ModelSpec(gguf=str(p))}))
    temp, sampling = reg._sampling_for(reg.spec("large"))
    assert temp == 1.0 and sampling["repeat_penalty"] == 1.0


def test_sampling_explicit_override_wins(tmp_path):
    p = tmp_path / "qwen3-coder.gguf"
    p.write_bytes(b"x")
    reg = ModelRegistry(Config(models={"large": ModelSpec(gguf=str(p), temperature=0.1)}))
    temp, _ = reg._sampling_for(reg.spec("large"))
    assert temp == 0.1
