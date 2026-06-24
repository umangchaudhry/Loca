import tomllib

from localagent import setup


def test_write_config_pins_tiers_and_ctx(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "gpt-oss-20b-mxfp4.gguf").write_bytes(b"x" * 500)
    (models / "Qwen3.6-35B-A3B.gguf").write_bytes(b"x" * 2000)
    cfg_path = tmp_path / "config.toml"
    monkeypatch.setattr(setup, "USER_CONFIG_PATH", cfg_path)

    path = setup.write_config(str(models), 48)
    assert path == cfg_path and cfg_path.is_file()

    data = tomllib.loads(cfg_path.read_text())
    assert data["default_tier"] == "large" and data["router_tier"] == "small"
    assert set(data["models"]) == {"small", "large"}
    assert data["models"]["large"]["ctx"] > 0       # context auto-sized + written
    assert data["models"]["small"]["gguf"].endswith("gpt-oss-20b-mxfp4.gguf")
    assert data["max_context_chars"] > 0


def test_write_config_single_model(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "gpt-oss-20b-mxfp4.gguf").write_bytes(b"x" * 500)
    monkeypatch.setattr(setup, "USER_CONFIG_PATH", tmp_path / "c.toml")

    data = tomllib.loads(setup.write_config(str(models), 32).read_text())
    assert data["default_tier"] == "default" and "router_tier" not in data
    assert set(data["models"]) == {"default"}
