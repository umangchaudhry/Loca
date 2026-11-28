"""The pure-stdlib GGUF header reader: parses the sizing metadata Loca needs
(trained context, KV geometry) from a synthetic header, and returns {} for
anything it cannot read — callers always have heuristics to fall back on."""

import struct

from localagent import ggufmeta
from localagent.hardware import (
    kv_bytes_per_token,
    kv_bytes_per_token_from_meta,
    model_kv_profile,
)

# GGUF value type ids
_U32, _F32, _BOOL, _STR, _ARR, _U64 = 4, 6, 7, 8, 9, 10


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + payload


def _u32(v: int) -> bytes:
    return struct.pack("<I", v)


def _gguf(path, entries: list[bytes], version: int = 3) -> None:
    head = b"GGUF" + struct.pack("<I", version)
    head += struct.pack("<Q", 0)  # tensor count
    head += struct.pack("<Q", len(entries))
    path.write_bytes(head + b"".join(entries))


def _qwen_entries(**overrides) -> list[bytes]:
    fields = {
        "general.architecture": ("str", "qwen3moe"),
        "qwen3moe.context_length": ("u32", 262144),
        "qwen3moe.block_count": ("u32", 48),
        "qwen3moe.embedding_length": ("u32", 2048),
        "qwen3moe.attention.head_count": ("u32", 32),
        "qwen3moe.attention.head_count_kv": ("u32", 4),
        "qwen3moe.attention.key_length": ("u32", 128),
        "qwen3moe.attention.value_length": ("u32", 128),
    }
    fields.update(overrides)
    out = []
    for key, (kind, val) in fields.items():
        if val is None:
            continue
        out.append(_kv(key, _STR, _s(val)) if kind == "str" else _kv(key, _U32, _u32(val)))
    return out


def test_model_meta_parses_synthetic_header(tmp_path):
    p = tmp_path / "m.gguf"
    _gguf(p, _qwen_entries())
    meta = ggufmeta.model_meta(p)
    assert meta["architecture"] == "qwen3moe"
    assert meta["context_length"] == 262144
    assert meta["block_count"] == 48
    assert meta["head_count_kv"] == 4
    assert meta["key_length"] == 128 and meta["value_length"] == 128


def test_survives_garbage_and_truncation(tmp_path):
    not_gguf = tmp_path / "a.gguf"
    not_gguf.write_bytes(b"x" * 500)  # the fake-model pattern used across tests
    assert ggufmeta.model_meta(not_gguf) == {}

    truncated = tmp_path / "b.gguf"
    _gguf(truncated, _qwen_entries())
    truncated.write_bytes(truncated.read_bytes()[:40])  # cut mid-metadata
    assert ggufmeta.model_meta(truncated) == {}

    v1 = tmp_path / "c.gguf"
    _gguf(v1, _qwen_entries(), version=1)  # v1 layout differs: refuse, don't misread
    assert ggufmeta.model_meta(v1) == {}

    assert ggufmeta.model_meta(tmp_path / "missing.gguf") == {}


def test_stops_at_vocab_sized_arrays_keeping_earlier_keys(tmp_path):
    # A tokenizer array with tens of thousands of strings marks the end of the
    # useful metadata; the reader must bail there but keep what it already has.
    entries = _qwen_entries(**{"qwen3moe.attention.key_length": ("u32", None)})
    vocab = _kv(
        "tokenizer.ggml.tokens",
        _ARR,
        struct.pack("<I", _STR) + struct.pack("<Q", 20001) + _s("tok") * 20001,
    )
    after = _kv("qwen3moe.attention.key_length", _U32, _u32(128))  # never reached
    _gguf(tmp_path / "m.gguf", entries + [vocab, after])

    meta = ggufmeta.model_meta(tmp_path / "m.gguf")
    assert meta["context_length"] == 262144  # earlier keys survived the bail-out
    assert "key_length" not in meta


def test_small_numeric_arrays_are_read(tmp_path):
    per_layer = _kv(
        "qwen3moe.attention.head_count_kv",
        _ARR,
        struct.pack("<I", _U32) + struct.pack("<Q", 3) + _u32(4) + _u32(4) + _u32(2),
    )
    entries = _qwen_entries(**{"qwen3moe.attention.head_count_kv": ("u32", None)})
    _gguf(tmp_path / "m.gguf", entries + [per_layer])
    meta = ggufmeta.model_meta(tmp_path / "m.gguf")
    assert meta["head_count_kv"] == [4, 4, 2]


def test_kv_bytes_per_token_from_meta_geometry():
    meta = {
        "block_count": 48, "head_count_kv": 4,
        "key_length": 128, "value_length": 128,
    }
    # 48 layers x 4 kv heads x (128+128) elements = 49152 elements per token
    assert kv_bytes_per_token_from_meta(meta, "f16") == 49152 * 2
    q8 = kv_bytes_per_token_from_meta(meta, "q8_0")
    assert q8 == int(49152 * 34 / 32)
    assert q8 < 49152 * 2  # quantized cache is cheaper


def test_kv_geometry_derives_head_dim_when_lengths_missing():
    meta = {
        "block_count": 48, "head_count_kv": 4,
        "head_count": 32, "embedding_length": 2048,  # head_dim = 64
    }
    assert kv_bytes_per_token_from_meta(meta, "f16") == 48 * 4 * 128 * 2


def test_kv_geometry_per_layer_head_counts():
    meta = {
        "block_count": 2, "head_count_kv": [4, 2],
        "key_length": 128, "value_length": 128,
    }
    assert kv_bytes_per_token_from_meta(meta, "f16") == (4 + 2) * 256 * 2


def test_kv_geometry_returns_none_when_underspecified():
    assert kv_bytes_per_token_from_meta({}, "f16") is None
    assert kv_bytes_per_token_from_meta({"block_count": 48}, "f16") is None


def test_model_kv_profile_uses_header_else_heuristics(tmp_path):
    real = tmp_path / "real.gguf"
    _gguf(real, _qwen_entries())
    bpt, native = model_kv_profile(real, "f16")
    assert bpt == 49152 * 2  # real geometry, not the 140k constant
    assert native == 262144  # the model's trained context is the ceiling

    fake = tmp_path / "fake.gguf"
    fake.write_bytes(b"x" * 500)
    bpt, native = model_kv_profile(fake, "q8_0")
    assert bpt == kv_bytes_per_token("q8_0")  # heuristic fallback
    assert native == 131072


# --- attention layout: which layers actually hold a growing KV cache ------------
#
# Real header values, verified 2026-09-22 against the two models in ~/.loca/models:
#   Qwen3.6-35B-A3B  arch qwen35moe, 40 blocks, 2 kv heads, k/v length 256,
#                    full_attention_interval = 4, ssm.* keys present
#                    -> only 10 layers cache; 10 * 2 * 512 elems = 10,240/token
#   gpt-oss-20b      arch gpt-oss, 24 blocks, 8 kv heads, k/v length 64,
#                    attention.sliding_window = 128 (alternating layers)
#                    -> 12 full layers; 12 * 8 * 128 elems = 12,288/token
# Pricing every layer at full length overestimated these ~4x and ~2x.

_QWEN36 = {
    "architecture": "qwen35moe", "block_count": 40, "head_count_kv": 2,
    "key_length": 256, "value_length": 256, "full_attention_interval": 4,
    "has_recurrent_layers": True,
}


def _qwen36_entries() -> list[bytes]:
    """A Qwen3.6-shaped header carrying every key the reader used to stop on, so a
    test that appends layout keys after them really exercises the removed
    early-stop (embedding_length included: it was in the old wanted set)."""
    return [
        _kv("general.architecture", _STR, _s("qwen35moe")),
        _kv("qwen35moe.block_count", _U32, _u32(40)),
        _kv("qwen35moe.context_length", _U32, _u32(262144)),
        _kv("qwen35moe.embedding_length", _U32, _u32(2048)),
        _kv("qwen35moe.attention.head_count", _U32, _u32(16)),
        _kv("qwen35moe.attention.head_count_kv", _U32, _u32(2)),
        _kv("qwen35moe.attention.key_length", _U32, _u32(256)),
        _kv("qwen35moe.attention.value_length", _U32, _u32(256)),
    ]
_GPT_OSS_20B = {
    "architecture": "gpt-oss", "block_count": 24, "head_count_kv": 8,
    "key_length": 64, "value_length": 64, "sliding_window": 128,
}


def test_model_meta_reads_layout_keys_that_follow_the_geometry(tmp_path):
    # In real headers full_attention_interval and ssm.* come AFTER value_length;
    # the reader used to stop as soon as the geometry keys were in hand and so
    # never saw them. They must be read even when they are the last keys.
    entries = _qwen36_entries()  # the complete set the old reader stopped on
    tail = [
        _kv("qwen35moe.ssm.state_size", _U32, _u32(128)),
        _kv("qwen35moe.full_attention_interval", _U32, _u32(4)),
    ]
    _gguf(tmp_path / "m.gguf", entries + tail)
    meta = ggufmeta.model_meta(tmp_path / "m.gguf")
    assert meta["full_attention_interval"] == 4
    assert meta["has_recurrent_layers"] is True
    assert "sliding_window" not in meta


def test_model_meta_reads_sliding_window(tmp_path):
    entries = [
        _kv("general.architecture", _STR, _s("gpt-oss")),
        _kv("gpt-oss.block_count", _U32, _u32(24)),
        _kv("gpt-oss.attention.head_count_kv", _U32, _u32(8)),
        _kv("gpt-oss.attention.key_length", _U32, _u32(64)),
        _kv("gpt-oss.attention.value_length", _U32, _u32(64)),
        _kv("gpt-oss.attention.sliding_window", _U32, _u32(128)),
    ]
    _gguf(tmp_path / "m.gguf", entries)
    meta = ggufmeta.model_meta(tmp_path / "m.gguf")
    assert meta["sliding_window"] == 128
    assert meta["has_recurrent_layers"] is False


def test_hybrid_model_prices_only_its_attention_layers():
    from localagent.hardware import attention_layer_mask

    mask = attention_layer_mask(_QWEN36)
    assert mask is not None and sum(mask) == 10
    assert mask[3] and mask[39] and not mask[0] and not mask[38]  # every 4th layer
    assert kv_bytes_per_token_from_meta(_QWEN36, "f16") == 10 * 2 * 512 * 2
    assert kv_bytes_per_token_from_meta(_QWEN36, "q8_0") == 10_880  # was 43,520


def test_sliding_window_model_prices_only_its_full_layers():
    from localagent.hardware import attention_layer_mask

    mask = attention_layer_mask(_GPT_OSS_20B)
    assert mask is not None and sum(mask) == 12  # alternating: llama.cpp swa pattern 2
    assert kv_bytes_per_token_from_meta(_GPT_OSS_20B, "q8_0") == 13_056  # was 26,112


def test_sliding_window_on_an_unknown_arch_stays_conservative():
    # Which layers slide is architecture-specific and not in the header; with no
    # pattern to go on, every layer is priced at full length (the safe direction).
    meta = dict(_GPT_OSS_20B, architecture="mystery-arch")
    assert kv_bytes_per_token_from_meta(meta, "q8_0") == 26_112


def test_explicit_sliding_window_pattern_beats_the_arch_table():
    meta = dict(_GPT_OSS_20B, sliding_window_pattern=6)  # 5 sliding, 1 full
    assert kv_bytes_per_token_from_meta(meta, "f16") == 4 * 8 * 128 * 2


_INKLING_2_MINI = {  # real header values from Inkling-2-Mini-Q8_0.gguf
    "architecture": "inkling2_loop", "block_count": 24, "head_count_kv": [8] * 24,
    "key_length": 128, "value_length": 128, "sliding_window": 1024,
    "sliding_window_pattern": [i % 6 != 5 for i in range(24)],  # True = sliding
    "loop_start": 6, "loop_end": 18, "loop_count": 3,
}


def test_per_layer_sliding_window_array_marks_the_sliding_layers():
    from localagent.hardware import attention_layer_mask

    mask = attention_layer_mask(_INKLING_2_MINI)
    assert [i for i, m in enumerate(mask) if m] == [5, 11, 17, 23]
    # an array of the wrong length is not trusted: every layer stays priced
    bad = dict(_INKLING_2_MINI, sliding_window_pattern=[True] * 23)
    assert sum(attention_layer_mask(bad)) == 24


def test_looped_model_prices_a_cache_slot_per_pass():
    from localagent.hardware import cache_slot_layers

    # llama.cpp: n_slot = 24 + (3 - 1) * (18 - 6) = 48; full layers 11 and 17
    # sit inside the loop and get two extra slots each -> 8 full slots, not 4.
    assert len(cache_slot_layers(_INKLING_2_MINI, 24)) == 48
    assert kv_bytes_per_token_from_meta(_INKLING_2_MINI, "f16") == 8 * 8 * 256 * 2
    assert kv_bytes_per_token_from_meta(_INKLING_2_MINI, "q8_0") == 17_408
    # a loop header llama.cpp would reject is ignored rather than trusted
    assert len(cache_slot_layers(dict(_INKLING_2_MINI, loop_end=30), 24)) == 24


def test_dense_bias_attention_is_priced_per_context_token():
    from localagent.hardware import dense_bias_bytes_per_token

    inkling = dict(_INKLING_2_MINI, head_count=[24] * 24)
    # measured on b12822 (Metal, IQ4_NL, -ub 128): ~26,600 B/token of compute
    # buffer on top of the KV cache; priced at 2.25 x ubatch x heads x 4 bytes
    assert dense_bias_bytes_per_token(inkling) == 27_648
    assert dense_bias_bytes_per_token(inkling, ubatch=512) == 110_592
    assert dense_bias_bytes_per_token(_GPT_OSS_20B) == 0  # flash attention covers it


def test_inkling_auto_ctx_fits_a_48gb_mac(tmp_path, monkeypatch):
    # The Q8_0 tier was sized to 286,720 tokens (~60 GiB resident on a 48 GB Mac),
    # which froze the machine. With the dense-bias cost priced, it lands near 110k:
    # measured 30.9 GiB resident at 110,592 tokens.
    from localagent import hardware

    monkeypatch.setattr(ggufmeta, "model_meta", lambda p: dict(
        _INKLING_2_MINI, head_count=[24] * 24, context_length=1_048_576))
    bpt, native = hardware.model_kv_profile(tmp_path / "x.gguf", "q8_0")
    assert bpt == 17_408 + 27_648 and native == 1_048_576
    ctx = hardware.auto_ctx(27_820_099_264, total_ram=48 * 1024**3,
                            bytes_per_token=bpt, native_max=native)
    assert 100_000 <= ctx <= 120_000


def test_ubatch_requested_reads_the_last_flag(monkeypatch):
    from localagent.hardware import ubatch_requested

    monkeypatch.delenv("LLAMA_ARG_UBATCH", raising=False)
    assert ubatch_requested(["-ub", "256", "--ubatch-size=64"]) == 64
    assert ubatch_requested(["-ub"]) is None
    assert ubatch_requested(None) is None
    monkeypatch.setenv("LLAMA_ARG_UBATCH", "32")
    assert ubatch_requested([]) == 32


def test_model_meta_reads_the_loop_keys(tmp_path):
    entries = [
        _kv("general.architecture", _STR, _s("inkling2_loop")),
        _kv("inkling2_loop.block_count", _U32, _u32(24)),
        _kv("inkling2_loop.loop.start", _U32, _u32(6)),
        _kv("inkling2_loop.loop.end", _U32, _u32(18)),
        _kv("inkling2_loop.loop.count", _U32, _u32(3)),
    ]
    _gguf(tmp_path / "m.gguf", entries)
    meta = ggufmeta.model_meta(tmp_path / "m.gguf")
    assert (meta["loop_start"], meta["loop_end"], meta["loop_count"]) == (6, 18, 3)


def test_attention_interval_respects_per_layer_head_counts():
    meta = {
        "block_count": 4, "head_count_kv": [8, 4, 8, 2],
        "key_length": 128, "value_length": 128, "full_attention_interval": 2,
    }
    # layers 1 and 3 are attention (kv heads 4 and 2); layers 0 and 2 recurrent
    assert kv_bytes_per_token_from_meta(meta, "f16") == (4 + 2) * 256 * 2


def test_a_layout_that_leaves_no_attention_layers_is_rejected():
    # interval larger than the layer count would price the cache at zero: fall back
    meta = dict(_QWEN36, block_count=3)
    assert kv_bytes_per_token_from_meta(meta, "f16") is None


def test_model_kv_profile_applies_the_layout_from_a_real_style_header(tmp_path):
    entries = _qwen36_entries() + [
        _kv("qwen35moe.ssm.state_size", _U32, _u32(128)),
        _kv("qwen35moe.full_attention_interval", _U32, _u32(4)),
    ]
    _gguf(tmp_path / "qwen36.gguf", entries)
    bpt, native = model_kv_profile(tmp_path / "qwen36.gguf", "q8_0")
    assert (bpt, native) == (10_880, 262144)


def test_explicit_recurrent_layer_list_wins_over_the_interval():
    # llama.cpp reads attention.recurrent_layers first and only falls back to
    # full_attention_interval when it is absent; so does the mask.
    from localagent.hardware import attention_layer_mask

    meta = dict(_QWEN36, block_count=6, recurrent_layers=[1, 1, 0, 1, 0, 0])
    assert attention_layer_mask(meta) == [False, False, True, False, True, True]
    assert kv_bytes_per_token_from_meta(meta, "f16") == 3 * 2 * 512 * 2
    # a list of the wrong length is ignored, not trusted
    meta = dict(_QWEN36, block_count=6, recurrent_layers=[1, 0])
    assert attention_layer_mask(meta) == [False, False, False, True, False, False]


def test_model_meta_reads_a_recurrent_layer_bool_array(tmp_path):
    flags = struct.pack("<I", _BOOL) + struct.pack("<Q", 4) + bytes([1, 1, 1, 0])
    entries = [
        _kv("general.architecture", _STR, _s("qwen35moe")),
        _kv("qwen35moe.block_count", _U32, _u32(4)),
        _kv("qwen35moe.attention.head_count_kv", _U32, _u32(2)),
        _kv("qwen35moe.attention.key_length", _U32, _u32(256)),
        _kv("qwen35moe.attention.value_length", _U32, _u32(256)),
        _kv("qwen35moe.attention.recurrent_layers", _ARR, flags),
    ]
    _gguf(tmp_path / "m.gguf", entries)
    meta = ggufmeta.model_meta(tmp_path / "m.gguf")
    assert meta["recurrent_layers"] == [True, True, True, False]
    assert kv_bytes_per_token_from_meta(meta, "f16") == 1 * 2 * 512 * 2


def test_gemma3n_counts_only_cached_full_layers():
    # Two rules compose: set_swa_pattern(5) makes layers 4, 9, 14, 19, 24, 29 full,
    # and n_layer_kv_from_start = 20 leaves layers >= 20 reusing an earlier cache.
    # Four layers are left holding one of their own.
    from localagent.hardware import attention_layer_mask

    meta = {
        "architecture": "gemma3n", "block_count": 30, "head_count_kv": 2,
        "key_length": 256, "value_length": 256, "sliding_window": 512,
    }
    mask = attention_layer_mask(meta)
    assert [i for i, m in enumerate(mask) if m] == [4, 9, 14, 19]
    assert kv_bytes_per_token_from_meta(meta, "f16") == 4 * 2 * 512 * 2


def test_swa_full_prices_the_sliding_layers_at_the_full_context():
    # llama.cpp's --swa-full drops the small-SWA-cache optimisation (size_swa =
    # size_base), so every layer caches the whole context again. Missing this is
    # the one direction that under-estimates memory, so it must be honoured.
    from localagent.hardware import attention_layer_mask

    assert sum(attention_layer_mask(_GPT_OSS_20B)) == 12
    assert sum(attention_layer_mask(_GPT_OSS_20B, swa_full=True)) == 24
    assert kv_bytes_per_token_from_meta(_GPT_OSS_20B, "q8_0", swa_full=True) == 26_112
    # A hybrid model has no sliding-window layers, so the flag changes nothing.
    assert kv_bytes_per_token_from_meta(_QWEN36, "q8_0", swa_full=True) == 10_880


def test_swa_full_is_detected_from_server_args_and_env(monkeypatch):
    from localagent.hardware import swa_full_requested

    monkeypatch.delenv("LLAMA_ARG_SWA_FULL", raising=False)
    assert swa_full_requested([]) is False
    assert swa_full_requested(["-ngl", "99"]) is False
    assert swa_full_requested(["--swa-full"]) is True
    assert swa_full_requested(["--swa-full=1"]) is True
    monkeypatch.setenv("LLAMA_ARG_SWA_FULL", "1")
    assert swa_full_requested([]) is True
    monkeypatch.setenv("LLAMA_ARG_SWA_FULL", "0")  # llama.cpp's own falsy spellings
    assert swa_full_requested([]) is False


def test_hybrid_arch_without_the_interval_key_uses_llama_cpps_default():
    # qwen35/qwen35moe/qwen3next default full_attn_interval to 4 when the header
    # omits it; a GGUF converted without the key must not be priced on 40 layers.
    meta = {k: v for k, v in _QWEN36.items() if k != "full_attention_interval"}
    assert kv_bytes_per_token_from_meta(meta, "q8_0") == 10_880
    # ...but only for the architectures that rule belongs to, and only when the
    # header actually shows recurrent layers.
    assert kv_bytes_per_token_from_meta(dict(meta, architecture="llama"), "q8_0") == 43_520
    assert kv_bytes_per_token_from_meta(dict(meta, has_recurrent_layers=False), "q8_0") == 43_520


def test_dense_first_sliding_pattern_counts_the_other_layer():
    # cohere2moe calls set_swa_pattern(n, dense_first=True): full layers sit at
    # i % n == 0, so a block count that is not a multiple of n yields one MORE
    # full layer than the dense-last rule. Guessing dense-last would under-count.
    meta = {
        "architecture": "cohere2moe", "block_count": 10, "head_count_kv": 2,
        "key_length": 128, "value_length": 128, "sliding_window": 4096,
        "sliding_window_pattern": 4,
    }
    from localagent.hardware import attention_layer_mask

    assert [i for i, m in enumerate(attention_layer_mask(meta)) if m] == [0, 4, 8]
    assert [i for i, m in enumerate(attention_layer_mask(dict(meta, architecture="cohere2"))) if m] == [3, 7]


def test_a_header_truncated_after_the_geometry_keeps_what_it_read(tmp_path):
    # Reading on past the geometry keys (for the layout keys) must not turn a
    # trailing truncation into a total loss: the geometry is still usable, and
    # the alternative is silently falling back to the flat heuristic.
    p = tmp_path / "m.gguf"
    _gguf(p, _qwen36_entries() + [_kv("qwen35moe.ssm.state_size", _U32, _u32(128))])
    p.write_bytes(p.read_bytes()[:-3])  # cut inside the trailing key
    meta = ggufmeta.model_meta(p)
    assert meta["block_count"] == 40 and meta["context_length"] == 262144
    assert meta["key_length"] == 256
