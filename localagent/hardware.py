"""Machine-aware sizing.

Both the model context window and which models to download scale with the machine's
memory, so a fresh ``/init`` (or drop-in models) get sensible defaults with no
hand-tuning. All values are overridable in ``loca.toml``.
"""

from __future__ import annotations

import os

_GB = 1024**3

# Conservative KV-cache cost per token for a 30B-class GQA model at f16 (bytes).
# Erring high under-allocates context, which avoids OOM (the safe direction).
_KV_PER_TOKEN = 140_000
_GPU_FRACTION = 0.70  # macOS lets the GPU use ~75% of unified memory; leave a margin
_COMPUTE_BUFFERS = 3 * _GB
_NATIVE_MAX = 131_072  # cap (most modern models do ≥128k; headroom usually binds first)
_MIN_CTX = 8192

# KV-cache cost per token scales with the cache element type. Quantizing the cache
# (q8_0 ≈ half of f16, q4_0 ≈ a third) is what lets a big model reach 128k on a
# memory-bound Mac — it's how LM Studio gets there too (flash attention + q8 KV).
# Values are the f16 baseline scaled by the type's bytes-per-element (with a margin).
_KV_PER_TOKEN_BY_TYPE = {
    "f32": 280_000,
    "f16": _KV_PER_TOKEN,
    "bf16": _KV_PER_TOKEN,
    "q8_0": 75_000,
    "q5_1": 56_000,
    "q5_0": 52_000,
    "q4_1": 46_000,
    "q4_0": 42_000,
}


def kv_bytes_per_token(cache_type: str | None) -> int:
    """Per-token KV-cache cost (bytes) for a llama.cpp cache element type.
    Unknown/empty types fall back to the conservative f16 baseline."""
    return _KV_PER_TOKEN_BY_TYPE.get((cache_type or "f16").lower(), _KV_PER_TOKEN)


# Bytes per KV-cache element for each llama.cpp cache type. Quantized types are
# block formats (e.g. q8_0 stores 32 elements in 34 bytes), hence the fractions.
_KV_ELEMENT_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
}


def kv_bytes_per_token_from_meta(meta: dict, cache_type: str | None) -> int | None:
    """Exact per-token KV cost from a model's real geometry (ggufmeta.model_meta),
    or None when the header didn't carry enough to compute it.

    Per token the cache stores, for every layer, K (head_dim × kv_heads) and
    V (likewise). Models that omit key/value_length derive head_dim from
    embedding_length / head_count; models with per-layer kv-head arrays are
    summed layer by layer.
    """
    blocks = meta.get("block_count")
    if not isinstance(blocks, int) or blocks <= 0:
        return None
    klen, vlen = meta.get("key_length"), meta.get("value_length")
    heads, emb = meta.get("head_count"), meta.get("embedding_length")
    if isinstance(heads, list):  # per-layer attention heads: use the first
        heads = heads[0] if heads else None
    if not isinstance(klen, int) or not isinstance(vlen, int):
        if not isinstance(heads, int) or not isinstance(emb, int) or heads <= 0:
            return None
        head_dim = emb // heads
        klen = klen if isinstance(klen, int) else head_dim
        vlen = vlen if isinstance(vlen, int) else head_dim
    if klen <= 0 or vlen <= 0:
        return None
    kv_heads = meta.get("head_count_kv")
    if isinstance(kv_heads, list):  # per-layer GQA: sum instead of multiplying
        if len(kv_heads) != blocks or not all(isinstance(h, int) for h in kv_heads):
            return None
        elems = sum(h * (klen + vlen) for h in kv_heads)
    elif isinstance(kv_heads, int) and kv_heads > 0:
        elems = blocks * kv_heads * (klen + vlen)
    elif isinstance(heads, int) and heads > 0:  # no GQA metadata: assume MHA
        elems = blocks * heads * (klen + vlen)
    else:
        return None
    per_elem = _KV_ELEMENT_BYTES.get((cache_type or "f16").lower(), 2.0)
    return int(elems * per_elem)


def model_kv_profile(gguf_path, cache_type: str | None) -> tuple[int, int]:
    """(bytes_per_token, native_max_ctx) for a model file, from its GGUF header
    when readable, else the conservative heuristics. Never raises."""
    from . import ggufmeta

    try:
        meta = ggufmeta.model_meta(gguf_path)
    except Exception:  # pragma: no cover - model_meta already swallows
        meta = {}
    bpt = kv_bytes_per_token_from_meta(meta, cache_type) or kv_bytes_per_token(cache_type)
    native = meta.get("context_length")
    if not isinstance(native, int) or native <= 0:
        native = _NATIVE_MAX
    return bpt, native


def total_ram_bytes() -> int:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):  # pragma: no cover
        return 16 * _GB  # conservative fallback


def total_ram_gb() -> int:
    return round(total_ram_bytes() / _GB)


def auto_ctx(
    model_bytes: int,
    total_ram: int | None = None,
    native_max: int = _NATIVE_MAX,
    bytes_per_token: int = _KV_PER_TOKEN,
    reserve_bytes: int = 0,
) -> int:
    """A safe llama-server context size (tokens) for this model on this machine.

    Budget = ~70% of RAM (the GPU's share) − model weights − compute buffers, divided
    by the per-token KV cost; clamped to [8k, native_max] and rounded to 4k. Pass a
    lower ``bytes_per_token`` (see :func:`kv_bytes_per_token`) when the KV cache is
    quantized — that's what unlocks 128k on a big model on a memory-bound machine.

    ``reserve_bytes`` holds memory back for models that must be able to load
    ALONGSIDE this one. Sizing every tier as if it owned the machine means the first
    one to load takes the whole budget, and the second can then only arrive by
    evicting it — so a two-tier setup thrashes on exactly the routing it exists for.
    """
    total = total_ram if total_ram is not None else total_ram_bytes()
    headroom = _GPU_FRACTION * total - model_bytes - _COMPUTE_BUFFERS - max(0, reserve_bytes)
    if headroom < _MIN_CTX * bytes_per_token:
        return _MIN_CTX
    ctx = (int(headroom / bytes_per_token) // 4096) * 4096
    return max(_MIN_CTX, min(ctx, native_max))


def gpu_budget_bytes(total_ram: int | None = None) -> int:
    """The GPU's usable share of unified memory on this machine (same fraction
    auto_ctx budgets against)."""
    total = total_ram if total_ram is not None else total_ram_bytes()
    return int(_GPU_FRACTION * total)


def server_bytes(model_bytes: int, ctx_tokens: int, bytes_per_token: int = _KV_PER_TOKEN) -> int:
    """Approximate resident memory of one llama-server: weights + KV cache +
    compute buffers. Used to decide how many tiers can be preloaded together."""
    return model_bytes + ctx_tokens * bytes_per_token + _COMPUTE_BUFFERS


def compaction_chars(ctx_tokens: int) -> int:
    """Char budget at which Loca compacts older turns: ~60% of the window (leaving
    room for the system prompt, tool schemas, and the response). ~4 chars/token."""
    return int(ctx_tokens * 4 * 0.6)


def recommend_models(ram_gb: int | None = None) -> list[str]:
    """Curated model names (see download.CURATED) appropriate for this much RAM.
    Empty list => unsupported (under 32 GB)."""
    ram = ram_gb if ram_gb is not None else total_ram_gb()
    if ram >= 128:
        return ["gpt-oss-20b", "gpt-oss-120b"]
    if ram >= 48:
        return ["gpt-oss-20b", "qwen3.6-35b"]
    if ram >= 32:
        return ["gpt-oss-20b"]
    return []
