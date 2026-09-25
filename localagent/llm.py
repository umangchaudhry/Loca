"""OpenAI-compatible client(s) used to talk to LM Studio.

LM Studio exposes an OpenAI-compatible server (default http://localhost:1234/v1)
and can serve multiple loaded models, addressed by id, on the same port. Any
other OpenAI-compatible server (Ollama's /v1, llama.cpp server, vLLM, ...) works
too — just point ``base_url`` at it.

:class:`LLMClient` wraps one model/endpoint. :class:`ModelRegistry` maps the
configured tiers (e.g. "small"/"large") to lazily-created clients.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import httpx
from openai import OpenAI

from .config import Config, ModelSpec

# HTTP statuses worth retrying: request timeout, conflict, rate limit, and 5xx.
_TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _is_transient(exc: Exception) -> bool:
    """True for errors worth retrying — network blips, timeouts, rate limits, 5xx.

    A plain bad request (4xx other than 408/409/429) is NOT transient: retrying it
    would just fail again, so we surface it immediately.
    """
    try:  # prefer the SDK's typed errors when present
        from openai import (
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        )

        if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)):
            return True
        if isinstance(exc, APIStatusError):
            return getattr(exc, "status_code", 0) in _TRANSIENT_STATUS
    except Exception:
        pass
    # Fallbacks that don't depend on the SDK's class layout.
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in _TRANSIENT_STATUS:
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    name = type(exc).__name__.lower()
    return "timeout" in name or "connection" in name


def _is_connection_error(exc: Exception) -> bool:
    """True only for connection/timeout-class failures — the server never
    answered. A 500 from a LIVE server carries a status code and must NOT count:
    restarting a healthy server because one request failed would drop 20+ GB of
    loaded weights for nothing."""
    if isinstance(getattr(exc, "status_code", None), int):
        return False  # the server answered; it is alive
    try:
        from openai import APIConnectionError, APITimeoutError

        if isinstance(exc, (APIConnectionError, APITimeoutError)):
            return True
    except Exception:
        pass
    if isinstance(exc, (ConnectionError, TimeoutError, httpx.TransportError)):
        return True
    name = type(exc).__name__.lower()
    return "timeout" in name or "connection" in name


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


def _usage_of(resp: Any) -> SimpleNamespace | None:
    """The response's token counts, when the server reports them.

    These are the only ground truth about how big a prompt really was: local models
    tokenize code far denser than the chars/4 rule of thumb, and a context budget
    computed from the wrong ratio is a budget that overflows.
    """
    usage = getattr(resp, "usage", None)
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    if prompt is None and completion is None:
        return None
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


def _normalize_message(
    msg: Any, finish_reason: str | None, usage: SimpleNamespace | None = None
) -> SimpleNamespace:
    """Flatten a message into a plain namespace carrying the choice's
    ``finish_reason``, so callers can detect a response cut off by max_tokens
    ("length") and continue it instead of silently truncating."""
    return SimpleNamespace(
        content=getattr(msg, "content", None),
        tool_calls=getattr(msg, "tool_calls", None) or None,
        reasoning_content=reasoning_content_of(msg),
        finish_reason=finish_reason,
        usage=usage,
    )


def _safe_progress(on_progress: Callable[[dict[str, Any]], None], event: dict[str, Any]) -> None:
    # A display callback must never break the request it is describing.
    try:
        on_progress(event)
    except Exception:
        pass


def _report_progress(chunk: Any, on_progress: Callable[[dict[str, Any]], None]) -> None:
    """Forward llama.cpp's non-standard ``prompt_progress`` / ``timings`` fields."""
    extra = getattr(chunk, "model_extra", None) or {}
    prog = extra.get("prompt_progress")
    if isinstance(prog, dict):
        try:
            # ``processed`` counts the cached prefix too; only the rest is work.
            cache = int(prog.get("cache") or 0)
            total = int(prog.get("total") or 0) - cache
            done = int(prog.get("processed") or 0) - cache
        except (TypeError, ValueError):
            return
        if total > 0:
            _safe_progress(
                on_progress,
                {"kind": "prefill", "done": max(0, min(done, total)), "total": total},
            )
    timings = extra.get("timings")
    if isinstance(timings, dict):
        _safe_progress(
            on_progress,
            {"kind": "timings", "prompt_tps": timings.get("prompt_per_second"),
             "gen_tps": timings.get("predicted_per_second"),
             "gen_tokens": timings.get("predicted_n")},
        )


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        sampling: dict[str, Any] | None = None,
        max_retries: int = 2,
        retry_base_delay: float = 0.5,
        request_timeout: float = 900.0,
        report_usage: bool = False,
    ):
        self.base_url = base_url
        # max_retries=0: the SDK retries on its own by default (2), which MULTIPLIED
        # with the retry loop below — up to 9 full local generations for one step,
        # each of which can take a minute. Retries belong in one place.
        # The read timeout has to be generous: a max-effort 16k-token generation on a
        # 30B model legitimately runs for many minutes, and the SDK's 10-minute
        # default would abandon (and retry) a response that was still coming.
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or "not-needed",
            max_retries=0,
            timeout=httpx.Timeout(
                connect=10.0, read=max(30.0, float(request_timeout)), write=60.0, pool=10.0
            ),
        )
        self.report_usage = report_usage
        self._model = model or None
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Extra sampling: top_p (standard) + top_k/min_p/repeat_penalty (extra_body).
        self.sampling = {k: v for k, v in (sampling or {}).items() if v is not None}
        # Transient-error resilience: a single network/server blip shouldn't end a
        # turn. Retry transient failures with exponential backoff before giving up.
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay = max(0.0, float(retry_base_delay))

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

    # -- transient-error resilience -------------------------------------
    def _sleep_before_retry(self, attempt: int) -> None:
        """Exponential backoff with light jitter. ``attempt`` is the 0-based index
        of the try that just failed (so the first wait uses ``retry_base_delay``)."""
        delay = min(self.retry_base_delay * (2 ** attempt), 8.0)
        time.sleep(delay + random.uniform(0.0, self.retry_base_delay))

    def _create(self, **kwargs: Any) -> Any:
        """A (non-streaming) chat-completions call, retried on transient errors."""
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                if attempt >= self.max_retries or not _is_transient(exc):
                    raise
                self._sleep_before_retry(attempt)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        on_text: Callable[[str, bool], None] | None = None,
        reasoning: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> Any:
        """Send a chat completion request; return the first choice's message.

        ``on_text(text, is_reasoning)`` receives streamed deltas as they arrive — the
        model's thinking (which llama.cpp surfaces in ``reasoning_content``) is flagged
        is_reasoning=True. ``reasoning`` carries per-request reasoning controls, e.g.
        ``{"chat_template_kwargs": {"reasoning_effort": "high"}}`` for gpt-oss
        (llama.cpp feeds these to the chat template); they're merged into the body.
        ``max_tokens`` overrides the client default for this request (the agent scales
        it by effort — effort can change mid-session, so it can't be baked in here).
        ``on_progress(event)`` hears about the parts of a streamed response that are
        not text: see :meth:`_stream_once` for the events.
        """
        kwargs: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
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
            # Non-streaming responses carry `usage` already; stream_options is only
            # valid on a streaming request.
            resp = self._create(**kwargs)
            choice = resp.choices[0]
            return _normalize_message(
                choice.message, getattr(choice, "finish_reason", None), _usage_of(resp)
            )
        if self.report_usage:
            # llama.cpp reports usage on the final streamed chunk when asked; other
            # OpenAI-compatible servers may reject the option, so it is opt-in per tier.
            kwargs["stream_options"] = {"include_usage": True}
            if on_progress:
                # llama.cpp only: stream prompt-processing progress. On a long
                # context the server can spend a minute reading new tool output
                # before the first token, and without this that minute is silent.
                kwargs.setdefault("extra_body", {})["return_progress"] = True
        return self._chat_streaming(kwargs, on_text, on_progress)

    def _chat_streaming(
        self,
        kwargs: dict[str, Any],
        on_text: Callable[[str, bool], None] | None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> Any:
        """Stream a response, retrying transient failures that happen *before* any
        text is shown. Once tokens have been emitted to ``on_text``, a later failure
        is re-raised rather than retried, so the user never sees duplicated output."""
        for attempt in range(self.max_retries + 1):
            emitted = {"v": False}
            try:
                return self._stream_once(kwargs, on_text, emitted, on_progress)
            except Exception as exc:
                if emitted["v"] or attempt >= self.max_retries or not _is_transient(exc):
                    raise
                self._sleep_before_retry(attempt)

    def _stream_once(
        self,
        kwargs: dict[str, Any],
        on_text: Callable[[str, bool], None] | None,
        emitted: dict[str, bool],
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> Any:
        """One streamed request. Besides text, ``on_progress`` receives:

        * ``{"kind": "prefill", "done": n, "total": n}`` — prompt tokens read so far,
          counting only the part not already in the server's cache;
        * ``{"kind": "tool", "index": i, "name": str, "chars": n}`` — a tool call
          being written (its arguments never reach ``on_text``, and a whole-file
          write can take minutes to generate);
        * ``{"kind": "timings", "prompt_tps": x, "gen_tps": y}`` — the server's
          measured speeds for this request.

        Progress is display-only, so it never counts as emitted output: a retry
        after it is still safe.
        """
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}

        def emit(text: str, is_reasoning: bool) -> None:
            # Only flips ``emitted`` when something is actually shown — so a failure
            # while nobody is watching (on_text=None) can still be safely retried.
            if on_text:
                emitted["v"] = True
                on_text(text, is_reasoning)

        try:
            stream = self.client.chat.completions.create(stream=True, **kwargs)
        except Exception:
            # Some servers reject streaming + tools; fall back to a normal call.
            # One-shot here — the outer loop owns transient retries.
            fallback_kwargs = {k: v for k, v in kwargs.items() if k != "stream_options"}
            resp = self.client.chat.completions.create(**fallback_kwargs)
            choice = resp.choices[0]
            msg = _normalize_message(
                choice.message, getattr(choice, "finish_reason", None), _usage_of(resp)
            )
            if msg.reasoning_content:
                emit(msg.reasoning_content, True)
            if msg.content:
                emit(msg.content, False)
            return msg

        finish_reason: str | None = None
        usage: SimpleNamespace | None = None
        for chunk in stream:
            chunk_usage = _usage_of(chunk)
            if chunk_usage is not None:
                usage = chunk_usage  # final chunk when stream_options asked for it
            if on_progress:
                _report_progress(chunk, on_progress)
            if not chunk.choices:
                continue
            fr = getattr(chunk.choices[0], "finish_reason", None)
            if fr:
                finish_reason = fr
            delta = chunk.choices[0].delta
            rtext = reasoning_content_of(delta)  # the model's thinking
            if rtext:
                reasoning_parts.append(rtext)
                emit(rtext, True)
            text = getattr(delta, "content", None)
            if text:
                content_parts.append(text)
                emit(text, False)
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
                if on_progress:
                    _safe_progress(
                        on_progress,
                        {"kind": "tool", "index": tc.index, "name": slot["name"],
                         "chars": len(slot["args"])},
                    )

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
            finish_reason=finish_reason,
            usage=usage,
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
        s = self._specs[tier]
        c = self.config
        base_url = s.base_url or c.base_url
        if s.gguf and self.server_manager is not None:
            # The cache must not be trusted for managed tiers: the server may have
            # died since the client was built (its cached base_url would point at a
            # corpse), and a respawn lands on a NEW port. Re-ensure on every call —
            # a no-op when the server is alive and ready — and rebuild the client
            # whenever the base_url moved.
            base_url = self.server_manager.ensure(tier, s)
            self.server_manager.mark_used(tier)
            cached = self._clients.get(tier)
            if cached is not None and cached.base_url != base_url:
                self._clients.pop(tier, None)
        if tier not in self._clients:
            temperature, sampling = self._sampling_for(s)
            self._clients[tier] = LLMClient(
                base_url=base_url,
                api_key=s.api_key or c.api_key,
                model=s.model or c.model,  # may be "" for gguf → auto-detected
                temperature=temperature,
                max_tokens=s.max_tokens or c.max_tokens,
                sampling=sampling,
                max_retries=c.max_retries,
                retry_base_delay=c.retry_base_delay,
                request_timeout=c.request_timeout,
                report_usage=bool(s.gguf),  # managed llama-servers support it
            )
        return self._clients[tier]

    def handle_connection_error(self, tier: str | None, exc: Exception) -> bool:
        """React to a request that failed against a MANAGED tier's server.

        Returns True when a retry is worth it: the error was connection/timeout
        class (the server never answered — it likely died or moved) and the
        server is confirmed up again afterward (restarted if needed, on a new
        port; the stale client is dropped so the next ``client()`` rebuilds it).

        Returns False for anything else: unmanaged tiers, and errors where the
        server DID answer (a 500 from a live server is a request problem, not a
        server problem — restarting would throw away a loaded model for nothing).

        May raise: when the server is crash-looping, the manager's bounded
        restart gives up with a message naming the likely cause (out of memory)
        and the fix (lower ``ctx`` for the tier / free memory) — that message
        must reach the user, not be swallowed into a silent False.
        """
        tier = tier or self.default_tier()
        spec = self._specs.get(tier)
        if spec is None or not spec.gguf or self.server_manager is None:
            return False
        if not _is_connection_error(exc):
            return False
        self._clients.pop(tier, None)  # its base_url may be stale after a respawn
        self.server_manager.ensure(tier, spec)  # restarts (bounded) if dead
        return True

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
