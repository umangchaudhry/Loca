"""Minimal pure-stdlib GGUF header reader.

Reads just enough of a .gguf file's metadata to size things honestly:

* ``general.architecture`` — needed to resolve the per-arch keys below
* ``<arch>.context_length`` — the model's trained context (the true ceiling
  for ``-c``; assuming 131072 for every model over-allocates KV for models
  trained shorter and silently truncates hopes for models trained longer)
* ``<arch>.block_count``, ``<arch>.attention.head_count(_kv)``,
  ``<arch>.attention.key_length`` / ``value_length``, ``<arch>.embedding_length``
  — the real KV-cache geometry, replacing the one-size-fits-all
  bytes-per-token constant in hardware.py
* ``<arch>.full_attention_interval``, ``<arch>.attention.sliding_window``
  (``_pattern``) and the presence of ``<arch>.ssm.*`` — which layers actually
  hold a growing KV cache. Hybrid models (Qwen3.5/3.6, Qwen3-Next) keep one
  attention layer in every ``full_attention_interval``; the rest are recurrent
  layers with a fixed-size state. Sliding-window layers (gpt-oss, Gemma) cache
  only the window. Pricing every layer at full length overestimates the cache
  ~4x on Qwen3.6 and ~2x on gpt-oss.

Every entry point returns ``{}`` on any parse problem (truncated file, not a
GGUF, unsupported version, garbage) — callers always have a heuristic fallback.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, BinaryIO

_MAGIC = b"GGUF"

# GGUF value types -> (struct format, size). Strings and arrays are special-cased.
_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_T_STRING = 8
_T_ARRAY = 9

_MAX_KV_COUNT = 65536       # a sane header has a few hundred entries
_MAX_STRING = 1 << 16       # metadata strings we care about are short
_MAX_NUM_ARRAY = 512        # read small numeric arrays (e.g. per-layer kv heads)
_MAX_STR_ARRAY = 64         # read tiny string arrays; skip/bail on vocab-sized ones
_BAIL_ARRAY = 10_000        # a string array this big is tokenizer data: stop reading


class _Stop(Exception):
    """Raised internally to stop parsing and return what was collected so far."""


def _u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _exactly(f, 4))[0]


def _u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _exactly(f, 8))[0]


def _exactly(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise EOFError("truncated gguf header")
    return data


def _string(f: BinaryIO) -> str:
    n = _u64(f)
    if n > _MAX_STRING:
        raise _Stop  # not a plausible metadata string
    return _exactly(f, n).decode("utf-8", errors="replace")


def _value(f: BinaryIO, vtype: int) -> Any:
    if vtype in _SCALAR_FMT:
        fmt, size = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _exactly(f, size))[0]
    if vtype == _T_STRING:
        return _string(f)
    if vtype == _T_ARRAY:
        elem_type = _u32(f)
        count = _u64(f)
        if elem_type in _SCALAR_FMT:
            _, size = _SCALAR_FMT[elem_type]
            if count <= _MAX_NUM_ARRAY:
                fmt = "<" + _SCALAR_FMT[elem_type][0][1] * count
                return list(struct.unpack(fmt, _exactly(f, size * count)))
            f.seek(size * count, 1)  # skip big numeric arrays cheaply
            return None
        if elem_type == _T_STRING:
            if count > _BAIL_ARRAY:
                # Vocab-sized tokenizer data: nothing we want comes after it in
                # practice, and iterating it is the slow path. Stop here.
                raise _Stop
            out = [_string(f) for _ in range(min(count, _MAX_STR_ARRAY))]
            for _ in range(count - len(out)):
                _string(f)
            return out if count <= _MAX_STR_ARRAY else None
        raise _Stop  # nested arrays / unknown element type: can't skip safely
    raise _Stop  # unknown value type: byte offsets are lost from here on


def read_metadata(path: str | Path) -> dict[str, Any]:
    """The GGUF header's metadata KVs (best-effort). ``{}`` on any problem.

    The parse runs until the vocab-sized tokenizer arrays (where ``_value``
    raises ``_Stop``) rather than stopping at a fixed set of keys: the layout
    keys that decide how many layers hold a KV cache (``full_attention_interval``,
    ``ssm.*``) come AFTER the geometry keys in real headers, and an early stop
    silently missed them. Everything before the tokenizer is a few hundred
    scalars and short strings, and big numeric arrays are seeked past, so
    reading to that point costs nothing measurable.
    """
    out: dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            if _exactly(f, 4) != _MAGIC:
                return {}
            version = _u32(f)
            if version < 2 or version > 3:
                return {}  # v1 used 32-bit counts; refuse rather than misread
            _u64(f)  # tensor count (unused)
            n_kv = _u64(f)
            if n_kv > _MAX_KV_COUNT:
                return {}
            try:
                for _ in range(n_kv):
                    key = _string(f)
                    vtype = _u32(f)
                    val = _value(f, vtype)
                    if val is not None:
                        out[key] = val
            except (_Stop, EOFError, struct.error):
                pass  # partial read: keep the keys already collected
    except Exception:
        return {}  # bad preamble / unopenable: nothing trustworthy at all
    return out


def model_meta(path: str | Path) -> dict[str, Any]:
    """Normalized sizing metadata for a model file. ``{}`` if unreadable.

    Keys (present only when the header carries them): ``architecture``,
    ``context_length``, ``block_count``, ``embedding_length``, ``head_count``,
    ``head_count_kv``, ``key_length``, ``value_length``, and the attention
    layout: ``full_attention_interval`` or an explicit per-layer
    ``recurrent_layers`` array (hybrid recurrent/attention models),
    ``sliding_window`` / ``sliding_window_pattern`` (an int period, or a
    per-layer bool array where True marks a sliding-window layer),
    ``loop_start`` / ``loop_end`` / ``loop_count`` (looped models such as
    ``inkling2_loop``, which re-run layers ``[start, end)`` ``count`` times), and
    ``has_recurrent_layers`` (True when the header carries any ``<arch>.ssm.*``
    key). Key names follow
    llama.cpp's ``llama-arch.cpp`` (``%s.full_attention_interval``,
    ``%s.attention.recurrent_layers``, ``%s.attention.sliding_window[_pattern]``).
    """
    md = read_metadata(path)
    arch = md.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return {}
    out: dict[str, Any] = {"architecture": arch}
    fields = {
        "context_length": "context_length",
        "block_count": "block_count",
        "embedding_length": "embedding_length",
        "head_count": "attention.head_count",
        "head_count_kv": "attention.head_count_kv",
        "key_length": "attention.key_length",
        "value_length": "attention.value_length",
        "full_attention_interval": "full_attention_interval",
        "recurrent_layers": "attention.recurrent_layers",
        "sliding_window": "attention.sliding_window",
        "sliding_window_pattern": "attention.sliding_window_pattern",
        "loop_start": "loop.start",
        "loop_end": "loop.end",
        "loop_count": "loop.count",
    }
    for name, suffix in fields.items():
        val = md.get(f"{arch}.{suffix}")
        if val is not None:
            out[name] = val
    out["has_recurrent_layers"] = any(k.startswith(f"{arch}.ssm.") for k in md)
    return out
