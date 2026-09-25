"""Token accounting and client hygiene.

Budgets were computed as chars/4, which under-counts code and diffs by 20-35% — an
under-counted window is one that overflows the model's real context. The server
reports the true prompt-token count, so the ratio is now measured per tier. Separately
the OpenAI SDK's own 2 retries multiplied with LLMClient's retry loop: up to 9 full
local generations for one step, each of which can take a minute.
"""

from types import SimpleNamespace

import httpx

from localagent.agent import DEFAULT_CHARS_PER_TOKEN
from localagent.config import Config
from localagent.llm import LLMClient, ModelRegistry


class Recorder:
    """Captures what OpenAI() was constructed with."""

    def __init__(self):
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: None)),
            models=SimpleNamespace(list=lambda: SimpleNamespace(data=[])),
        )


def test_sdk_retries_are_disabled_so_they_cannot_multiply(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr("localagent.llm.OpenAI", recorder)

    LLMClient(base_url="http://test", api_key="k", model="m", temperature=0.2,
              max_tokens=100, max_retries=2)

    assert recorder.kwargs["max_retries"] == 0


def test_request_timeout_is_generous_and_configurable(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr("localagent.llm.OpenAI", recorder)

    LLMClient(base_url="http://test", api_key="k", model="m", temperature=0.2,
              max_tokens=100, request_timeout=1200.0)

    timeout = recorder.kwargs["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.read == 1200.0
    assert timeout.connect == 10.0


def test_registry_passes_the_configured_timeout(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr("localagent.llm.OpenAI", recorder)
    registry = ModelRegistry(Config(model="m", request_timeout=42.0))

    registry.client()

    assert recorder.kwargs["timeout"].read == 42.0


def test_usage_reporting_is_only_requested_for_managed_servers(monkeypatch):
    """stream_options is a llama.cpp/OpenAI feature other local servers may reject."""
    from localagent.config import ModelSpec

    monkeypatch.setattr("localagent.llm.OpenAI", Recorder())
    registry = ModelRegistry(Config(models={
        "remote": ModelSpec(model="remote-model"),
        "local": ModelSpec(gguf="/tmp/does-not-matter.gguf"),
    }, default_tier="remote"))
    registry.server_manager = None

    assert registry.client("remote").report_usage is False
    assert registry.client("local").report_usage is True


# --- calibration -------------------------------------------------------------

class UsageClient:
    max_tokens = 8192

    def __init__(self, prompt_tokens):
        self.prompt_tokens = prompt_tokens
        self.max_tokens_seen = []

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.max_tokens_seen.append(max_tokens)
        return SimpleNamespace(
            content="ok", tool_calls=None, reasoning_content=None, finish_reason=None,
            usage=SimpleNamespace(prompt_tokens=self.prompt_tokens, completion_tokens=3),
        )


def test_chars_per_token_starts_at_the_default(make_agent):
    agent = make_agent()

    assert agent.chars_per_token() == DEFAULT_CHARS_PER_TOKEN


def test_chars_per_token_is_calibrated_from_server_usage(make_agent):
    agent = make_agent()
    tier = agent.models.default_tier()
    # A dense prompt: the server counted far more tokens than chars/4 would predict.
    agent.models._clients[tier] = UsageClient(prompt_tokens=10_000)

    agent.run_turn("summarize the diff")

    # Moved from 4.0 toward the observed (clamped) ratio, smoothed.
    assert agent.chars_per_token(tier) < DEFAULT_CHARS_PER_TOKEN
    assert agent.chars_per_token(tier) >= 2.0


def test_calibration_is_clamped_against_absurd_reports(make_agent):
    agent = make_agent()
    tier = agent.models.default_tier()
    agent.models._clients[tier] = UsageClient(prompt_tokens=1)  # implausible

    for _ in range(20):
        agent.run_turn("hi")

    assert 2.0 <= agent.chars_per_token(tier) <= 6.0


def test_missing_usage_leaves_the_ratio_alone(make_agent):
    class NoUsage(UsageClient):
        def chat(self, *a, **kw):
            msg = super().chat(*a, **kw)
            msg.usage = None
            return msg

    agent = make_agent()
    tier = agent.models.default_tier()
    agent.models._clients[tier] = NoUsage(prompt_tokens=0)

    agent.run_turn("hi")

    assert agent.chars_per_token(tier) == DEFAULT_CHARS_PER_TOKEN


def test_response_cap_leaves_room_for_the_prompt_and_the_schemas(make_agent, tmp_path):
    """The clamp used to ignore the tool schemas, which are the biggest fixed part of
    the prompt — so a request could be built that could not fit in the context."""
    from localagent.config import ModelSpec

    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "m.gguf").write_bytes(b"x" * 100)
    agent = make_agent(models={"default": ModelSpec(gguf=str(models / "m.gguf"), ctx=8192)})
    tier = agent.models.default_tier()
    client = UsageClient(prompt_tokens=100)
    agent.models._clients[tier] = client

    agent.run_turn("hello")

    asked = client.max_tokens_seen[0]
    schema_chars = len(str(agent.registry.schemas(None)))
    prompt_chars = len(agent.main.messages[0]["content"])
    floor = (prompt_chars + schema_chars) / DEFAULT_CHARS_PER_TOKEN
    assert asked + floor <= 8192


# --- empty responses ---------------------------------------------------------

class EmptyClient:
    max_tokens = 8192

    def __init__(self, then=None, reasoning=None):
        self.then = then
        self.reasoning = reasoning
        self.calls = 0

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        self.calls += 1
        if self.then and self.calls > 1:
            return SimpleNamespace(content=self.then, tool_calls=None,
                                   reasoning_content=None, finish_reason=None, usage=None)
        return SimpleNamespace(content=None, tool_calls=None,
                               reasoning_content=self.reasoning, finish_reason=None,
                               usage=None)


def test_an_empty_response_is_nudged_once_then_answers(make_agent):
    agent = make_agent()
    tier = agent.models.default_tier()
    client = EmptyClient(then="here is the answer")
    agent.models._clients[tier] = client

    result = agent.run_turn("what is it?")

    assert result == "here is the answer"
    assert client.calls == 2
    assert any("empty" in str(m.get("content", "")) for m in agent.main.messages)


def test_a_persistently_empty_model_says_so_instead_of_returning_nothing(make_agent):
    agent = make_agent()
    tier = agent.models.default_tier()
    client = EmptyClient(reasoning="I was thinking about the parser but never answered")
    agent.models._clients[tier] = client

    result = agent.run_turn("what is it?")

    assert "no answer" in result
    assert "never answered" in result  # the thinking is surfaced rather than lost
    assert client.calls == 2  # one nudge, then stop — not a loop
