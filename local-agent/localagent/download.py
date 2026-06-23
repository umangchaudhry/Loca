"""Optional convenience: download a curated, verified GGUF model from Hugging Face
into the models directory.

This is *only* a convenience — the models folder is the source of truth, so you can
ignore this entirely and drop any .gguf you like into it. The curated set tracks the
research recommendations (see the README "Models" section). Picks are deliberately
conservative and verified to have working llama.cpp tool-calling.
"""

from __future__ import annotations

from pathlib import Path

from .localmodels import resolve_models_dir

# name -> (hf_repo, [filenames] or None for a sharded snapshot, ram_tier, blurb)
CURATED: dict[str, tuple[str, list[str] | None, str, str]] = {
    "gpt-oss-20b": (
        "ggml-org/gpt-oss-20b-GGUF",
        ["gpt-oss-20b-mxfp4.gguf"],
        "32GB+",
        "~12 GB · fast MoE (21B/3.6B active), native MXFP4. Great fast/cheap tier.",
    ),
    "qwen3-coder-30b": (
        "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        ["Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf"],
        "48GB",
        "~18 GB · best local coder + most reliable tool-caller. Recommended primary.",
    ),
    "qwen3-coder-30b-q6": (
        "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        ["Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf"],
        "48GB",
        "~25 GB · higher-fidelity Qwen3-Coder for 48GB (near-lossless).",
    ),
    "gpt-oss-120b": (
        "ggml-org/gpt-oss-120b-GGUF",
        None,  # sharded — snapshot the native MXFP4 shards
        "128GB",
        "~63 GB · large MoE (117B/5.1B active) for 128GB machines.",
    ),
}


def available() -> str:
    """A human-readable listing of the curated models."""
    lines = ["Curated models (loca --pull <name>):"]
    for name, (repo, _files, ram, blurb) in CURATED.items():
        lines.append(f"  {name:20s} [{ram:>6}]  {blurb}")
        lines.append(f"  {'':20s}          {repo}")
    lines.append("\nOr just drop any .gguf into the models folder yourself.")
    return "\n".join(lines)


def pull(name: str, models_dir: str | Path | None) -> list[str]:
    """Download a curated model into the models directory; return the file paths."""
    entry = CURATED.get(name)
    if entry is None:
        raise KeyError(f"Unknown model '{name}'. Options: {', '.join(CURATED)}")
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "huggingface_hub is required to download models. Install it with "
            "`pip install huggingface_hub`, or download the .gguf manually into the "
            "models folder."
        ) from exc

    repo, files, _ram, _blurb = entry
    dest = resolve_models_dir(models_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if files:
        return [hf_hub_download(repo_id=repo, filename=f, local_dir=str(dest)) for f in files]
    snapshot_download(repo_id=repo, allow_patterns=["*mxfp4*.gguf"], local_dir=str(dest))
    return [str(dest)]
