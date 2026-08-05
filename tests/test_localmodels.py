from localagent.localmodels import (
    DEFAULT_PROFILE,
    LocalModel,
    discover,
    profile_for,
    reasoning_request,
)


def test_family_profiles():
    g = profile_for("gpt-oss-20b-mxfp4.gguf")
    assert g["temperature"] == 1.0 and g["repeat_penalty"] == 1.0  # Harmony: no penalty
    q = profile_for("Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf")
    assert q["temperature"] == 0.7 and q["top_k"] == 20
    assert profile_for("some-random-model.gguf") is None  # unknown => None


def test_discover_sorts_smallest_first(tmp_path):
    (tmp_path / "big.gguf").write_bytes(b"x" * 2000)
    (tmp_path / "small.gguf").write_bytes(b"x" * 500)
    models = discover(tmp_path)
    assert [m.name for m in models] == ["small", "big"]
    assert models[0].size == 500


def test_discover_groups_shards(tmp_path):
    (tmp_path / "m-00001-of-00002.gguf").write_bytes(b"x" * 100)
    (tmp_path / "m-00002-of-00002.gguf").write_bytes(b"x" * 100)
    models = discover(tmp_path)
    assert len(models) == 1
    assert models[0].files == 2
    assert models[0].size == 200
    assert models[0].path.name == "m-00001-of-00002.gguf"  # first shard handed to server


def test_discover_empty(tmp_path):
    assert discover(tmp_path) == []


def test_localmodel_default_profile(tmp_path):
    p = tmp_path / "mystery.gguf"
    p.write_bytes(b"x")
    assert LocalModel(name="mystery", path=p, size=1).profile() == DEFAULT_PROFILE


def test_localmodel_matches(tmp_path):
    p = tmp_path / "Qwen3-Coder.gguf"
    p.write_bytes(b"x")
    lm = LocalModel(name="Qwen3-Coder", path=p, size=1)
    assert lm.matches("qwen") and not lm.matches("llama")


def test_thinking_sampling_profile():
    p = profile_for("Qwen3-30B-A3B-Thinking-2507-Q4_K_M.gguf")
    assert p["temperature"] == 0.6 and p["top_p"] == 0.95 and p["top_k"] == 20


def test_reasoning_request_scales_with_effort():
    # gpt-oss: effort -> reasoning_effort, sent through chat_template_kwargs —
    # llama.cpp only feeds template variables from there; a top-level
    # reasoning_effort body field is never read (so /effort silently did nothing).
    assert reasoning_request("gpt-oss-20b-mxfp4.gguf", "low") == {
        "chat_template_kwargs": {"reasoning_effort": "low"}
    }
    assert reasoning_request("gpt-oss-20b-mxfp4.gguf", "high") == {
        "chat_template_kwargs": {"reasoning_effort": "high"}
    }
    assert reasoning_request("gpt-oss-20b-mxfp4.gguf", "max") == {
        "chat_template_kwargs": {"reasoning_effort": "high"}
    }
    # thinking models: effort -> reasoning-token budget (uncapped at max).
    assert reasoning_request("Qwen3-30B-A3B-Thinking-2507.gguf", "low") == {"thinking_budget_tokens": 512}
    assert reasoning_request("Qwen3.6-35B-A3B.gguf", "high") == {"thinking_budget_tokens": 8192}
    assert reasoning_request("Qwen3-30B-A3B-Thinking-2507.gguf", "max") == {}
    # non-thinking model (e.g. Qwen3-Coder Instruct): no reasoning control.
    assert reasoning_request("Qwen3-Coder-30B-A3B-Instruct.gguf", "high") == {}


def test_low_effort_disables_thinking_only_for_hybrids():
    # Hybrid Qwen3.x (thinking optional): low effort turns thinking off entirely
    # via the template's enable_thinking switch.
    assert reasoning_request("Qwen3.6-35B-A3B.gguf", "low") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert reasoning_request("Qwen3.5-27B.gguf", "low") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    # Always-thinking models have no such switch: they keep a budget instead.
    assert reasoning_request("DeepSeek-R1-Distill-Qwen-32B.gguf", "low") == {
        "thinking_budget_tokens": 512
    }
    assert reasoning_request("QwQ-32B.gguf", "low") == {"thinking_budget_tokens": 512}
    assert reasoning_request("Qwen3-30B-A3B-Thinking-2507.gguf", "low") == {
        "thinking_budget_tokens": 512
    }
    # Even a hybrid family name with a Thinking variant marker is thinking-only.
    assert reasoning_request("Qwen3.6-35B-A3B-Thinking.gguf", "low") == {
        "thinking_budget_tokens": 512
    }
