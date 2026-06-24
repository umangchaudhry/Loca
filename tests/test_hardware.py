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
