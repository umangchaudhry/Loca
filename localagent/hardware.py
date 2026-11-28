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

# Architectures whose attention carries a dense relative-position bias (``kq_b``).
# llama.cpp b12822 has an indexed-bias flash-attention path for them, but no
# backend implements it yet (ggml-org/llama.cpp#33053), so it falls back to
# materializing the bias over the whole context — a compute buffer that grows
# with n_ctx x n_ubatch (see :func:`dense_bias_bytes_per_token`). Loca runs these
# with a smaller micro-batch, the lever the Inkling community guides recommend:
# it cuts that buffer 4x for a modest prompt-processing slowdown.
_DENSE_BIAS_ARCHS = {"inkling2", "inkling2_loop"}
_DENSE_BIAS_UBATCH = 128
_DENSE_BIAS_FACTOR = 2.25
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


# Sliding-window layer layout by architecture, for headers that carry
# ``attention.sliding_window`` but no ``sliding_window_pattern``. These are the
# ``load_swa_pattern(ml, n)`` defaults in llama.cpp b12822's ``src/models/<arch>.cpp``,
# applied through ``hparams.set_swa_pattern(n)`` (``src/llama-hparams.cpp``): layer ``il``
# is a sliding-window layer unless ``(il + 1) % n == 0``, so ``block_count // n``
# layers cache the full context. Architectures not listed here are priced at
# full length on every layer — an overestimate, which is the safe direction.
_SWA_PATTERN_BY_ARCH = {
    "gpt-oss": 2,   # alternating full / 128-token sliding layers
    "gemma2": 2,
    "gemma3": 6,    # five sliding layers, then one full
    "gemma3n": 5,
    "cohere2": 4,
}

# Architectures whose sliding-window pattern is DENSE-FIRST — llama.cpp calls
# ``set_swa_pattern(n, /*dense_first=*/true)``, making layer ``il`` full when
# ``il % n == 0`` rather than ``(il + 1) % n == 0`` (``src/models/cohere2moe.cpp``).
# The two differ by one layer whenever ``block_count`` is not a multiple of ``n``,
# and guessing wrong in this direction would UNDER-count the cache.
_SWA_DENSE_FIRST = {"cohere2moe"}

# Architectures that cap KV to their first N layers (llama.cpp
# ``hparams.n_layer_kv_from_start``): later layers reuse an earlier layer's cache
# and allocate none of their own (``src/models/gemma3n.cpp`` sets 20).
_KV_LAYERS_FROM_START = {"gemma3n": 20}

# Hybrid recurrent architectures, and the full-attention interval llama.cpp
# assumes when the header carries neither ``attention.recurrent_layers`` nor
# ``full_attention_interval`` (``src/models/qwen35moe.cpp``, ``qwen35.cpp``,
# ``qwen3next.cpp`` all default it to 4). Without this a converted GGUF that
# omits the key would be priced on every layer, defeating the whole point.
_HYBRID_DEFAULT_INTERVAL = {"qwen35": 4, "qwen35moe": 4, "qwen3next": 4}


def swa_full_requested(args=None) -> bool:
    """True when llama-server will be run with a FULL-size sliding-window cache.

    ``--swa-full`` (or ``LLAMA_ARG_SWA_FULL``) makes llama.cpp allocate the
    sliding-window layers at the full context instead of ``n_swa`` cells
    (``src/llama-kv-cache-iswa.cpp``), which roughly doubles the per-token cost
    of a gpt-oss/Gemma model. Loca never passes it, but a user can via
    ``llama_server_args`` / a tier's ``server_args``, and an estimate that
    ignored it would be too LOW — the one direction that risks an OOM.
    """
    for arg in args or ():
        text = str(arg)
        if text == "--swa-full" or text.startswith("--swa-full="):
            return True
    env = os.environ.get("LLAMA_ARG_SWA_FULL", "").strip().lower()
    return bool(env) and env not in ("0", "false", "no", "off")


def attention_layer_mask(meta: dict, swa_full: bool = False) -> list[bool] | None:
    """Which layers hold a KV cache that grows with the context: True per layer.

    Three layouts shrink it, all mirroring llama.cpp b12822.

    **Hybrid recurrent models** (Qwen3.5/3.6, Qwen3-Next) either list their
    recurrent layers outright (``attention.recurrent_layers``, one flag per
    layer) or declare ``full_attention_interval``: layer ``i`` is attention only
    when ``(i + 1) % interval == 0`` (``src/models/qwen35moe.cpp``, which
    defaults that interval to 4 when the header omits it — so do we, for the
    architectures that rule belongs to). The rest are Gated-DeltaNet/SSM layers
    whose state is a fixed few MB per sequence (covered by the compute-buffer
    margin), not a per-token cache.

    **Sliding-window models** (gpt-oss, Gemma) cache only ``sliding_window``
    tokens on their windowed layers — llama.cpp sizes that cache at
    ``n_swa * n_seq + n_ubatch`` cells (``src/llama-kv-cache-iswa.cpp``), a fixed
    cost — so only their full-attention layers count. Pass ``swa_full=True``
    when the server runs with ``--swa-full``, which makes those layers cache the
    whole context after all (see :func:`swa_full_requested`).

    **KV-sharing models** (gemma3n) cap the cache to their first
    ``n_layer_kv_from_start`` layers; later layers reuse an earlier layer's.

    Returns None when ``block_count`` is missing.
    """
    blocks = meta.get("block_count")
    if not isinstance(blocks, int) or blocks <= 0:
        return None
    arch = str(meta.get("architecture") or "")
    mask = [True] * blocks

    recurrent = meta.get("recurrent_layers")
    interval = meta.get("full_attention_interval")
    if (not isinstance(interval, int) or interval <= 1) and meta.get("has_recurrent_layers"):
        interval = _HYBRID_DEFAULT_INTERVAL.get(arch, interval)
    if isinstance(recurrent, list) and len(recurrent) == blocks:
        mask = [not bool(r) for r in recurrent]  # the explicit list wins, as in llama.cpp
    elif isinstance(interval, int) and interval > 1:
        mask = [((i + 1) % interval == 0) and m for i, m in enumerate(mask)]

    window = meta.get("sliding_window")
    if not swa_full and isinstance(window, int) and window > 0:
        pattern = meta.get("sliding_window_pattern")
        if isinstance(pattern, list):
            # Per-layer form (llama.cpp's get_key_or_arr into swa_layers): True
            # marks a sliding-window layer. A length mismatch is untrustworthy,
            # so fall through to pricing every layer in full.
            if len(pattern) == blocks:
                mask = [m and not bool(s) for m, s in zip(mask, pattern)]
            pattern = 0
        elif not isinstance(pattern, int) or pattern <= 0:
            pattern = _SWA_PATTERN_BY_ARCH.get(arch, 0)
        if pattern > 1:
            if arch in _SWA_DENSE_FIRST:
                mask = [(i % pattern == 0) and m for i, m in enumerate(mask)]
            else:
                mask = [((i + 1) % pattern == 0) and m for i, m in enumerate(mask)]

    cap = _KV_LAYERS_FROM_START.get(arch)
    if isinstance(cap, int) and cap > 0:
        mask = [m and i < cap for i, m in enumerate(mask)]
    return mask


def cache_slot_layers(meta: dict, blocks: int) -> list[int]:
    """The physical layer behind each KV-cache slot, in visit order.

    One slot per layer, except for looped models (``inkling2_loop``): they run
    layers ``[loop_start, loop_end)`` ``loop_count`` times, and llama.cpp gives
    every extra pass its own cache slots that share the physical weights
    (``src/models/inkling2-loop.cpp``: ``n_slot = n_phys + (n_passes - 1) *
    (core_end - core_start)``). Pricing only the physical layers would
    UNDER-count the cache. A loop header llama.cpp would reject is ignored.
    """
    slots = list(range(blocks))
    start, end, count = (meta.get(k) for k in ("loop_start", "loop_end", "loop_count"))
    if all(isinstance(v, int) for v in (start, end, count)) and 0 < start < end <= blocks:
        slots += list(range(start, end)) * max(count - 1, 0)
    return slots


def kv_bytes_per_token_from_meta(
    meta: dict, cache_type: str | None, swa_full: bool = False
) -> int | None:
    """Exact per-token KV cost from a model's real geometry (ggufmeta.model_meta),
    or None when the header didn't carry enough to compute it.

    Per token the cache stores, for every full-attention layer, K (head_dim ×
    kv_heads) and V (likewise). Models that omit key/value_length derive
    head_dim from embedding_length / head_count; models with per-layer kv-head
    arrays are summed layer by layer. Layers that never hold a growing cache —
    recurrent layers of a hybrid model, sliding-window layers — are skipped
    (see :func:`attention_layer_mask`); on Qwen3.6-35B that is 30 of 40 layers.
    """
    blocks = meta.get("block_count")
    if not isinstance(blocks, int) or blocks <= 0:
        return None
    mask = attention_layer_mask(meta, swa_full) or [True] * blocks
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
        per_layer = list(kv_heads)
    elif isinstance(kv_heads, int) and kv_heads > 0:
        per_layer = [kv_heads] * blocks
    elif isinstance(heads, int) and heads > 0:  # no GQA metadata: assume MHA
        per_layer = [heads] * blocks
    else:
        return None
    elems = sum(
        per_layer[p] * (klen + vlen) for p in cache_slot_layers(meta, blocks) if mask[p]
    )
    if elems <= 0:
        return None  # a header claiming no attention layers at all is not trustworthy
    per_elem = _KV_ELEMENT_BYTES.get((cache_type or "f16").lower(), 2.0)
    return int(elems * per_elem)


def ubatch_requested(args=None) -> int | None:
    """The ``-ub`` / ``--ubatch-size`` the user passes through ``llama_server_args``
    / a tier's ``server_args`` (the last one wins, as in llama.cpp), else None."""
    found = None
    items = [str(a) for a in (args or ())]
    for i, text in enumerate(items):
        value = None
        if text in ("-ub", "--ubatch-size") and i + 1 < len(items):
            value = items[i + 1]
        elif text.startswith("--ubatch-size="):
            value = text.split("=", 1)[1]
        if value is not None:
            try:
                found = int(value)
            except ValueError:
                pass
    if found is None:
        env = os.environ.get("LLAMA_ARG_UBATCH", "").strip()
        if env.isdigit():
            found = int(env)
    return found if found and found > 0 else None


def dense_bias_ubatch(meta: dict) -> int | None:
    """The ``-ub`` Loca runs this model with, when its attention takes llama.cpp's
    dense-bias path (see :data:`_DENSE_BIAS_ARCHS`); None for every other model."""
    return _DENSE_BIAS_UBATCH if meta.get("architecture") in _DENSE_BIAS_ARCHS else None


def dense_bias_bytes_per_token(meta: dict, ubatch: int | None = None) -> int:
    """Compute-buffer bytes per context token for a dense-bias attention model; 0
    for everything else (whose compute buffers stay within _COMPUTE_BUFFERS).

    The bias is materialized as an f32 [n_kv, n_ubatch, n_head] tensor, added to
    the mask and cast for flash attention; on a full-attention layer n_kv is the
    whole context. b12822 asked Metal for 2.11 x n_ctx x n_ubatch x n_head x 4
    bytes for Inkling 2 Mini (90,370,701,472 at 872,448 x 512 x 24), so this
    prices it at 2.25x for a margin.
    """
    if meta.get("architecture") not in _DENSE_BIAS_ARCHS:
        return 0
    heads = meta.get("head_count")
    if isinstance(heads, list):
        heads = max((h for h in heads if isinstance(h, int)), default=None)
    if not isinstance(heads, int) or heads <= 0:
        heads = 64  # unknown geometry: price high, the safe direction
    ub = ubatch if ubatch and ubatch > 0 else _DENSE_BIAS_UBATCH
    return int(_DENSE_BIAS_FACTOR * ub * heads * 4)


def model_kv_profile(
    gguf_path, cache_type: str | None, swa_full: bool = False, ubatch: int | None = None
) -> tuple[int, int]:
    """(bytes_per_token, native_max_ctx) for a model file, from its GGUF header
    when readable, else the conservative heuristics. Never raises.

    bytes_per_token is everything that grows with the context: the KV cache, plus
    the dense attention bias for models that cannot use flash attention
    (:func:`dense_bias_bytes_per_token`, priced at ``ubatch`` — the user's
    ``-ub`` from :func:`ubatch_requested`, else the one Loca passes).

    ``swa_full`` prices sliding-window layers at the full context, as llama.cpp
    does under ``--swa-full`` (:func:`swa_full_requested`)."""
    from . import ggufmeta

    try:
        meta = ggufmeta.model_meta(gguf_path)
    except Exception:  # pragma: no cover - model_meta already swallows
        meta = {}
    bpt = kv_bytes_per_token_from_meta(meta, cache_type, swa_full) or kv_bytes_per_token(
        cache_type
    )
    bpt += dense_bias_bytes_per_token(meta, ubatch)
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
