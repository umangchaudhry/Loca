from localagent import hardware as h

_GB = 1024**3


def test_recommend_tiers():
    assert h.recommend_models(16) == []  # unsupported
    assert h.recommend_models(32) == ["gpt-oss-20b"]
    assert h.recommend_models(48) == ["gpt-oss-20b", "qwen3.6-35b"]
    assert h.recommend_models(64) == ["gpt-oss-20b", "qwen3.6-35b"]
    assert h.recommend_models(128) == ["gpt-oss-20b", "gpt-oss-120b"]


def test_auto_ctx_scales_with_ram():
    c32 = h.auto_ctx(22 * _GB, 32 * _GB)
    c48 = h.auto_ctx(22 * _GB, 48 * _GB)
    c128 = h.auto_ctx(22 * _GB, 128 * _GB)
    assert c32 < c48 <= c128 <= 131072
    assert c48 % 4096 == 0


def test_auto_ctx_clamps():
    # Model bigger than the GPU budget → minimum floor, never negative.
    assert h.auto_ctx(60 * _GB, 32 * _GB) == 8192
    # Tiny model + lots of RAM → capped at the native max.
    assert h.auto_ctx(2 * _GB, 128 * _GB) == 131072


def test_compaction_chars():
    assert h.compaction_chars(32768) == int(32768 * 4 * 0.6)


def test_kv_bytes_per_token_quantized_is_cheaper():
    f16 = h.kv_bytes_per_token("f16")
    q8 = h.kv_bytes_per_token("q8_0")
    q4 = h.kv_bytes_per_token("q4_0")
    assert q8 < f16 and q4 < q8          # quantizing the cache costs less per token
    assert h.kv_bytes_per_token(None) == f16        # unknown/empty => conservative f16
    assert h.kv_bytes_per_token("bogus") == f16


def test_auto_ctx_quantized_cache_unlocks_more_context():
    # Same 21GB model + 48GB Mac: a quantized KV cache fits more context than f16.
    model, ram = 21 * _GB, 48 * _GB
    f16_ctx = h.auto_ctx(model, ram, bytes_per_token=h.kv_bytes_per_token("f16"))
    q8_ctx = h.auto_ctx(model, ram, bytes_per_token=h.kv_bytes_per_token("q8_0"))
    assert q8_ctx > f16_ctx
    assert q8_ctx % 4096 == 0 and q8_ctx <= 131072


def test_hybrid_qwen36_reaches_its_native_context_on_48gb():
    # End to end on the real file's geometry: 22.1GB weights, 48GB Mac, q8_0.
    # Pricing all 40 layers (the old behaviour, 43,520 B/token) left the window
    # memory-bound at 245,760; pricing only the 10 that actually cache reaches
    # the model's native 262,144 with room to spare.
    qwen_bytes = 22_134_528_992
    meta = {
        "architecture": "qwen35moe", "block_count": 40, "head_count_kv": 2,
        "key_length": 256, "value_length": 256, "full_attention_interval": 4,
        "has_recurrent_layers": True,
    }
    bpt = h.kv_bytes_per_token_from_meta(meta, "q8_0")
    assert bpt == 10_880
    assert h.auto_ctx(qwen_bytes, 48 * _GB, 262144, bpt) == 262_144

    every_layer = h.kv_bytes_per_token_from_meta(
        {k: v for k, v in meta.items() if k not in ("full_attention_interval", "has_recurrent_layers")},
        "q8_0",
    )
    assert every_layer == 43_520
    assert h.auto_ctx(qwen_bytes, 48 * _GB, 262144, every_layer) == 245_760
