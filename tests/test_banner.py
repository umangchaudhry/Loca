"""The banner's model line must list every configured tier, not just the default —
a two-GGUF setup runs two models (main agent + small tier for routing/summaries),
and saying "Model: <one>" hides that.
"""

from localagent import cli
from localagent.config import ModelSpec


def test_banner_lists_both_tiers(make_agent, tmp_path):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "tiny.gguf").write_bytes(b"x" * 100)
    (models / "big.gguf").write_bytes(b"x" * 200)
    agent = make_agent(
        models={
            "small": ModelSpec(gguf=str(models / "tiny.gguf")),
            "large": ModelSpec(gguf=str(models / "big.gguf")),
        },
        default_tier="large",
    )

    line, needs_setup = cli._banner_model_line(agent)

    assert needs_setup is False
    assert line.startswith("Models: ")
    assert "big.gguf" in line and "large · default" in line
    assert "tiny.gguf" in line and "(small)" in line
    assert "llama.cpp" in line
    # The default tier is listed first, even though "small" sorts first.
    assert line.index("big.gguf") < line.index("tiny.gguf")


def test_banner_says_which_tiers_preloaded_at_startup(make_agent, tmp_path):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "tiny.gguf").write_bytes(b"x" * 100)
    (models / "big.gguf").write_bytes(b"x" * 200)
    agent = make_agent(
        models={
            "small": ModelSpec(gguf=str(models / "tiny.gguf")),
            "large": ModelSpec(gguf=str(models / "big.gguf")),
        },
        default_tier="large",
    )

    line, _ = cli._banner_model_line(agent, preloaded=["large"])

    assert "large loading now" in line
    assert "small loads on first use" in line


def test_banner_single_model_keeps_singular_label(make_agent, tmp_path):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "only.gguf").write_bytes(b"x" * 100)
    agent = make_agent(models={"default": ModelSpec(gguf=str(models / "only.gguf"))})

    line, needs_setup = cli._banner_model_line(agent)

    assert needs_setup is False
    assert line.startswith("Model: ") and "only.gguf" in line
    assert "loads on first message" in line


def test_banner_no_models_needs_setup(make_agent):
    agent = make_agent()  # empty models dir, no reachable server

    line, needs_setup = cli._banner_model_line(agent)

    assert needs_setup is True
    assert "(none yet)" in line
