try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 (see config.py)
    import tomli as tomllib

from localagent import hardware, setup

_GB = 1024**3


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


def test_write_config_sizes_ctx_with_the_runtime_kv_cache_type(tmp_path, monkeypatch):
    """--init used to price context at the f16 KV cost while the runtime default
    cache is q8_0 — throwing away ~30-45% of the affordable window. The written
    ctx must match what the runtime's own sizing would pick."""
    models = tmp_path / "models"
    models.mkdir()
    gguf = models / "gpt-oss-20b-mxfp4.gguf"
    gguf.write_bytes(b"x" * 500)
    monkeypatch.setattr(setup, "USER_CONFIG_PATH", tmp_path / "c.toml")
    # Small enough RAM that the memory budget (not the 128k cap) binds, so the
    # f16-vs-q8_0 pricing difference is visible in the written ctx.
    monkeypatch.setattr(hardware, "total_ram_bytes", lambda: 8 * _GB)

    data = tomllib.loads(setup.write_config(str(models), 8).read_text())

    ctx = data["models"]["default"]["ctx"]
    expected = hardware.auto_ctx(
        500, bytes_per_token=hardware.kv_bytes_per_token("q8_0")
    )
    assert ctx == expected
    assert ctx > hardware.auto_ctx(500)  # strictly more than f16 pricing allowed
    assert data["max_context_chars"] == hardware.compaction_chars(ctx)
