"""OpenAI-compatible client(s) used to talk to LM Studio.

LM Studio exposes an OpenAI-compatible server (default http://localhost:1234/v1)
and can serve multiple loaded models, addressed by id, on the same port. Any
other OpenAI-compatible server (Ollama's /v1, llama.cpp server, vLLM, ...) works
too — just point ``base_url`` at it.

:class:`LLMClient` wraps one model/endpoint. :class:`ModelRegistry` maps the
configured tiers (e.g. "small"/"large") to lazily-created clients.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from openai import OpenAI

from .config import Config, ModelSpec


def reasoning_content_of(obj: Any) -> str | None:
    """Extract a model's reasoning text from an OpenAI-style message/delta. llama.cpp
    returns thinking in a non-standard ``reasoning_content`` field, which the SDK keeps
    as an extra attribute (or in ``model_extra``)."""
    rc = getattr(obj, "reasoning_content", None)
    if rc is None:
        extra = getattr(obj, "model_extra", None)
        if extra:
            rc = extra.get("reasoning_content")
    return rc


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        sampling: dict[str, Any] | None = None,
    ):
        self.base_url = base_url
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed")
        self._model = model or None
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Extra sampling: top_p (standard) + top_k/min_p/repeat_penalty (extra_body).
        self.sampling = {k: v for k, v in (sampling or {}).items() if v is not None}

    def list_models(self) -> list[str]:
        try:
            resp = self.client.models.list()
            return [m.id for m in resp.data]
        except Exception:
            return []

    def resolve_model(self) -> str:
        """Return the configured model, or auto-detect the first available one."""
        if self._model:
            return self._model
        models = self.list_models()
        if not models:
            raise RuntimeError(
                "No model configured and none reported by the server.\n"
                f"Is the server running at {self.base_url}?\n"
                "In LM Studio, open the Developer/Local Server tab, load a model, "
                "start the server, then retry — or set `model` in loca.toml."
            )
        self._model = models[0]
        return self._model

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        on_text: Callable[[str, bool], None] | None = None,
        reasoning: dict[str, Any] | None = None,
    ) -> Any:
        """Send a chat completion request; return the first choice's message.

        ``on_text(text, is_reasoning)`` receives streamed deltas as they arrive — the
        model's thinking (which llama.cpp surfaces in ``reasoning_content``) is flagged
        is_reasoning=True. ``reasoning`` carries per-request reasoning controls, e.g.
        ``{"reasoning_effort": "high"}`` for gpt-oss; they're sent raw to the server.
        """
        kwargs: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.sampling.get("top_p") is not None:
            kwargs["top_p"] = self.sampling["top_p"]
        extra = {k: self.sampling[k] for k in ("top_k", "min_p", "repeat_penalty") if k in self.sampling}
        if reasoning:
            extra.update(reasoning)  # reasoning_effort / chat_template_kwargs -> raw body
        if extra:
            kwargs["extra_body"] = extra
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if not stream:
            resp = self.client.chat.completions.create(**kwargs)
            return resp.choices[0].message
        return self._chat_streaming(kwargs, on_text)

    def _chat_streaming(self, kwargs: dict[str, Any], on_text: Callable[[str, bool], None] | None) -> Any:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        try:
            stream = self.client.chat.completions.create(stream=True, **kwargs)
        except Exception:
            # Some servers reject streaming + tools; fall back to a normal call.
            resp = self.client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            if on_text:
                rc = reasoning_content_of(msg)
                if rc:
                    on_text(rc, True)
                if msg.content:
                    on_text(msg.content, False)
            return msg

        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            rtext = reasoning_content_of(delta)  # the model's thinking
            if rtext:
                reasoning_parts.append(rtext)
                if on_text:
                    on_text(rtext, True)
            text = getattr(delta, "content", None)
            if text:
                content_parts.append(text)
                if on_text:
                    on_text(text, False)
            for tc in getattr(delta, "tool_calls", None) or []:
                slot = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                if tc.id:
                    slot["id"] = tc.id
                fn = getattr(tc, "function", None)
                if fn:
                    if fn.name:
                        slot["name"] += fn.name
                    if fn.arguments:
                        slot["args"] += fn.arguments

        tool_calls = [
            SimpleNamespace(
                id=calls[i]["id"] or f"call_{i}",
                type="function",
                function=SimpleNamespace(name=calls[i]["name"], arguments=calls[i]["args"]),
            )
            for i in sorted(calls)
        ]
        return SimpleNamespace(
            content="".join(content_parts) or None,
            tool_calls=tool_calls or None,
            reasoning_content="".join(reasoning_parts) or None,
        )


class ModelRegistry:
    """Resolves tier names to LLMClients, applying Config defaults to each spec."""

    def __init__(self, config: Config):
        self.config = config
        if config.models:
            self._specs: dict[str, ModelSpec] = dict(config.models)
        else:
            # Implicit single tier — backward compatible, works with zero config.
            self._specs = {"default": ModelSpec(model=config.model)}
        self._clients: dict[str, LLMClient] = {}
        # Set by Agent when managed local llama-servers are in use.
        self.server_manager = None

    def tiers(self) -> list[str]:
        return list(self._specs)

    def has_tier(self, tier: str) -> bool:
        return tier in self._specs

    def default_tier(self) -> str:
        return self.config.default_tier or next(iter(self._specs))

    def cheapest(self) -> str:
        """The cheap/fast tier (router_tier, else the first defined tier)."""
        return self.config.router_tier or next(iter(self._specs))

    def most_powerful(self) -> str:
        """The powerful tier (default_tier, else the last defined tier)."""
        return self.config.default_tier or list(self._specs)[-1]

    def spec(self, tier: str) -> ModelSpec:
        return self._specs[tier]

    def client(self, tier: str | None = None) -> LLMClient:
        tier = tier or self.default_tier()
        if tier not in self._specs:
            raise ValueError(f"Unknown model tier {tier!r}. Tiers: {self.tiers()}")
        if tier not in self._clients:
            s = self._specs[tier]
            c = self.config
            base_url = s.base_url or c.base_url
            if s.gguf and self.server_manager is not None:
                base_url = self.server_manager.ensure(tier, s)  # spawns + waits, lazily
            temperature, sampling = self._sampling_for(s)
            self._clients[tier] = LLMClient(
                base_url=base_url,
                api_key=s.api_key or c.api_key,
                model=s.model or c.model,  # may be "" for gguf → auto-detected
                temperature=temperature,
                max_tokens=s.max_tokens or c.max_tokens,
                sampling=sampling,
            )
        return self._clients[tier]

    def _sampling_for(self, s: ModelSpec) -> tuple[float, dict[str, Any]]:
        """Resolve (temperature, sampling) for a tier: explicit spec value wins,
        else the family profile when the tier is a local gguf, else config default.
        """
        from .localmodels import DEFAULT_PROFILE, profile_for

        c = self.config
        name = Path(s.gguf).name if s.gguf else (s.model or c.model or "")
        matched = profile_for(name)
        prof = matched if matched is not None else (dict(DEFAULT_PROFILE) if s.gguf else {})
        temperature = s.temperature if s.temperature is not None else prof.get("temperature", c.temperature)
        sampling = {
            "top_p": s.top_p if s.top_p is not None else prof.get("top_p"),
            "top_k": s.top_k if s.top_k is not None else prof.get("top_k"),
            "min_p": s.min_p if s.min_p is not None else prof.get("min_p"),
            "repeat_penalty": s.repeat_penalty if s.repeat_penalty is not None else prof.get("repeat_penalty"),
        }
        return temperature, sampling

    def list_server_models(self) -> list[str]:
        return self.client().list_models()

    def describe(self) -> str:
        """Human-readable tier listing for prompts and the /models command."""
        lines = []
        for tier in self.tiers():
            s = self._specs[tier]
            marker = " (default)" if tier == self.default_tier() else ""
            model = s.model or self.config.model or "(auto-detect)"
            desc = f" — {s.description}" if s.description else ""
            lines.append(f"- {tier}{marker}: {model}{desc}")
        return "\n".join(lines)
