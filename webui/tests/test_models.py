"""Choosing, fetching and pinning models."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from localagent import settings  # noqa: E402

from webui import models  # noqa: E402


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A private models folder and settings file."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr(settings, "GLOBAL_SETTINGS", tmp_path / "settings.toml")
    return models_dir


def gguf(models_dir: Path, name: str, size: int) -> Path:
    path = models_dir / f"{name}.gguf"
    path.write_bytes(b"\0" * size)
    return path


# ── repo ids ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("given", [
    "unsloth/Qwen3-8B-GGUF",
    "https://huggingface.co/unsloth/Qwen3-8B-GGUF",
    "https://huggingface.co/unsloth/Qwen3-8B-GGUF/tree/main",
    "  huggingface.co/models/unsloth/Qwen3-8B-GGUF/  ",
])
def test_a_repo_can_be_named_or_pasted(given):
    assert models._repo_id(given) == "unsloth/Qwen3-8B-GGUF"


def test_nonsense_is_not_a_repo():
    assert models._repo_id("") == ""
    assert models.search("not-a-repo")["ok"] is False


# ── pinning ────────────────────────────────────────────────────────────────
def test_pinning_survives_as_a_setting(home):
    small = gguf(home, "tiny", 10)
    assert models.assign("small", str(small), home)["ok"] is True
    assert settings.load_model_tiers()["small"] == str(small.resolve())


def test_clearing_a_pin_goes_back_to_automatic(home):
    small = gguf(home, "tiny", 10)
    models.assign("small", str(small), home)
    assert models.assign("small", "", home)["cleared"] is True
    assert settings.load_model_tiers() == {}


def test_both_slots_cannot_land_on_one_model(home):
    """Two slots holding the same file is one tier, not two — it silently costs
    the routing and the fast path."""
    small = gguf(home, "tiny", 10)
    big = gguf(home, "huge", 5000)
    result = models.assign("small", str(big), home)  # the biggest, as the small tier
    assert result["moved"] == {"tier": "large", "name": "huge"} or result["moved"]["tier"] == "large"
    pinned = settings.load_model_tiers()
    assert pinned["small"] == str(big.resolve())
    assert pinned["large"] == str(small.resolve())


def test_only_a_real_gguf_can_be_pinned(home):
    (home / "notes.txt").write_text("x")
    assert models.assign("small", str(home / "notes.txt"), home)["ok"] is False
    assert models.assign("small", str(home / "ghost.gguf"), home)["ok"] is False
    assert models.assign("medium", str(gguf(home, "a", 10)), home)["ok"] is False


# ── deleting ───────────────────────────────────────────────────────────────
def test_removing_a_model_clears_a_pin_that_pointed_at_it(home):
    doomed = gguf(home, "doomed", 10)
    gguf(home, "other", 20)
    models.assign("small", str(doomed), home)
    assert models.remove(str(doomed), home)["ok"] is True
    assert not doomed.exists()
    assert "small" not in settings.load_model_tiers()


def test_nothing_outside_the_models_folder_is_deleted(home, tmp_path):
    """The path comes from a browser, so it is checked against the one folder
    this is allowed to touch."""
    outsider = tmp_path / "precious.gguf"
    outsider.write_bytes(b"\0")
    assert models.remove(str(outsider), home)["ok"] is False
    assert outsider.is_file()
    (home / "keep.txt").write_text("x")
    assert models.remove(str(home / "keep.txt"), home)["ok"] is False
    assert (home / "keep.txt").is_file()


# ── catalogue ──────────────────────────────────────────────────────────────
def test_the_catalogue_says_which_file_serves_which_tier(home, monkeypatch):
    gguf(home, "small-one", 10)
    gguf(home, "big-one", 9000)
    config = SimpleNamespace(models_dir=str(home))
    monkeypatch.setattr(models, "ModelRegistry", lambda cfg: SimpleNamespace(
        tiers=lambda: ["small", "large"],
        spec=lambda t: SimpleNamespace(
            gguf=str(home / ("small-one.gguf" if t == "small" else "big-one.gguf"))
        ),
    ))
    listing = models.catalogue(config)
    by_name = {m["name"]: m for m in listing["installed"]}
    assert by_name["small-one"]["tier"] == "small"
    assert by_name["big-one"]["tier"] == "large"
    assert listing["auto"] is True  # nothing pinned yet
    assert listing["tiers"] == ["small", "large"]
