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
