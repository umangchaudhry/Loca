import pytest

import localagent.config as config_mod
from localagent.config import (
    Config,
    ModelSpec,
    _autodiscover_models,
    _coerce_models,
    _spec_from_local,
    load_config,
)
from localagent.llm import ModelRegistry
from localagent.localmodels import LocalModel


@pytest.fixture
def hermetic_config(tmp_path, monkeypatch):
    """load_config() must not see this machine's real global config or cwd."""
    monkeypatch.setattr(config_mod, "USER_CONFIG_PATH", tmp_path / "no-config.toml")
    monkeypatch.chdir(tmp_path)
    return tmp_path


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


def test_handwritten_gguf_tier_without_ctx_gets_auto_ctx(hermetic_config):
    """A hand-written [models.x] with gguf but no ctx used to run llama-server at
    its 4096 default while Loca budgeted for far more — now ctx is auto-sized at
    config load, so `-c` is always passed for managed tiers."""
    p = hermetic_config / "solo.gguf"
    p.write_bytes(b"x" * 100)
    cfg = load_config(extra={"models": {"large": {"gguf": str(p)}}})

    spec = cfg.models["large"]
    assert spec.ctx >= 8192 and spec.ctx % 4096 == 0

    # ... and the resulting llama-server command carries -c.
    import io

    from rich.console import Console

    from localagent.servers import LlamaServerManager

    cmd = LlamaServerManager(cfg, Console(file=io.StringIO())).build_command(spec, 9999)
    assert "-c" in cmd
    assert cmd[cmd.index("-c") + 1] == str(spec.ctx)


def test_handwritten_explicit_ctx_is_respected(hermetic_config):
    p = hermetic_config / "solo.gguf"
    p.write_bytes(b"x" * 100)
    cfg = load_config(extra={"models": {"large": {"gguf": str(p), "ctx": 12288}}})
    assert cfg.models["large"].ctx == 12288


def test_unknown_top_level_key_warns_with_suggestion(hermetic_config):
    with pytest.warns(UserWarning, match="max_context_chars"):
        cfg = load_config(extra={"max_context_char": 9000})
    assert cfg.max_context_chars != 9000  # the typo'd key was NOT applied


def test_unknown_tier_key_warns_with_suggestion():
    with pytest.warns(UserWarning, match="ctx"):
        out = _coerce_models({"large": {"model": "m", "contx": 4096}})
    assert out["large"].ctx == 0  # the typo'd key was dropped, loudly


def test_valid_config_loads_without_warnings(hermetic_config, recwarn):
    load_config(extra={"max_context_chars": 9000})
    assert not [w for w in recwarn.list if "Unknown config key" in str(w.message)]


def test_llama_server_bin_from_env(hermetic_config, monkeypatch):
    """The Mac app's launchers point Loca at the llama-server bundled inside it."""
    (hermetic_config / "loca.toml").write_text('llama_server_bin = "/opt/elsewhere/llama-server"\n')
    monkeypatch.setenv("LOCA_LLAMA_SERVER_BIN", "/Applications/Loca.app/llama/llama-server")
    assert load_config().llama_server_bin == "/Applications/Loca.app/llama/llama-server"
