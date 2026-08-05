"""Recover tool calls that a local model emits as plain *text* instead of as
structured ``tool_calls``.

Small local models are imperfect at the function-calling protocol. A common
failure (seen with Qwen3-Coder under llama.cpp): the model occasionally drops the
opening ``<tool_call>`` wrapper, so the server's parser can't recognize the call
and leaks it into the message content. Rather than let the agent loop stall, we
detect the well-known text formats and reconstruct the call ourselves.

Supported formats:
* Qwen/Hermes XML:  ``<tool_call><function=NAME><parameter=KEY>VAL</parameter>…</function></tool_call>``
  (also the malformed variant missing the ``<tool_call>`` wrapper)
* Hermes JSON:      ``<tool_call>{"name": "NAME", "arguments": {...}}</tool_call>``
* Mistral:          ``[TOOL_CALLS][{"name": "NAME", "arguments": {...}}]``
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

_FUNCTION_RE = re.compile(r"<function\s*=\s*([^>\s]+)\s*>(.*?)</function\s*>", re.DOTALL | re.IGNORECASE)
_PARAM_RE = re.compile(r"<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter\s*>", re.DOTALL | re.IGNORECASE)
_HERMES_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_MISTRAL_RE = re.compile(r"\[TOOL_CALLS\]\s*(\[.*\]|\{.*\})", re.DOTALL)
# For stripping leftover wrappers from displayed text.
_STRIP_RE = re.compile(
    r"<tool_call>.*?</tool_call>|<function\s*=.*?</function\s*>|\[TOOL_CALLS\].*"
    r"|</?tool_call>",  # also drop orphan wrapper tags left by a malformed call
    re.DOTALL | re.IGNORECASE,
)


def _coerce(value: str) -> Any:
    """Turn a parameter's text into a JSON value when it clearly is one."""
    v = value.strip()
    try:
        return json.loads(v)  # numbers, booleans, null, arrays, objects, quoted strings
    except (json.JSONDecodeError, ValueError):
        return v  # bare string (e.g. a path or command)


def _as_args(value: Any) -> dict[str, Any]:
    """Normalize a recovered ``arguments`` payload to a dict.

    A drifting model can emit a JSON array, a number, or a quoted string where an
    object belongs. Tools are called with keyword arguments, so anything that
    isn't an object becomes ``{}`` — the tool then reports its own missing-argument
    error, which the model can act on, instead of crashing the turn.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return {}
    return value if isinstance(value, dict) else {}


def _make(name: str, arguments: dict[str, Any], index: int) -> SimpleNamespace:
    return SimpleNamespace(
        id=f"recovered_{index}",
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


def recover_tool_calls(content: str) -> list[SimpleNamespace]:
    """Parse tool calls out of a model's text output. Returns [] if none found.

    Result objects mimic the OpenAI SDK shape (``.id`` / ``.function.name`` /
    ``.function.arguments``) so the agent loop can treat them like native calls.
    """
    if not content:
        return []
    calls: list[SimpleNamespace] = []

    # 1) Qwen/Hermes XML: <function=NAME>…<parameter=KEY>VAL</parameter>…</function>
    for name, body in _FUNCTION_RE.findall(content):
        args = {key.strip(): _coerce(val) for key, val in _PARAM_RE.findall(body)}
        if not args:
            # A hybrid the drifting models actually emit: XML function tag wrapping
            # a JSON argument object instead of <parameter> tags. Without this the
            # tool ran with no arguments at all.
            blob = body.strip()
            if blob.startswith("{"):
                parsed = _as_args(blob)
                if parsed:
                    args = parsed
        calls.append(_make(name.strip(), args, len(calls)))
    if calls:
        return calls

    # 2) Hermes JSON inside <tool_call>{...}</tool_call>
    for blob in _HERMES_RE.findall(content):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        fn = obj.get("function")
        name = obj.get("name") or (fn.get("name") if isinstance(fn, dict) else None)
        args = _as_args(obj.get("arguments", obj.get("parameters", {})))
        if name:
            calls.append(_make(str(name), args, len(calls)))
    if calls:
        return calls

    # 3) Mistral [TOOL_CALLS][{...}]
    m = _MISTRAL_RE.search(content)
    if m:
        try:
            payload = json.loads(m.group(1))
        except json.JSONDecodeError:
            payload = None
        for obj in payload if isinstance(payload, list) else ([payload] if payload else []):
            if isinstance(obj, dict) and obj.get("name"):
                calls.append(_make(str(obj["name"]), _as_args(obj.get("arguments", {})), len(calls)))
    return calls


def merge_tool_calls(native: list[Any], recovered: list[Any]) -> list[Any]:
    """Combine natively-parsed calls with calls recovered from text.

    The server sometimes parses part of a multi-call response and leaks the rest
    into the message content; recovery then sees only the leaked ones, but a
    drifting model may also repeat a call in both channels — so recovered
    duplicates of a native call (same tool, same arguments) are dropped.
    """

    def _key(tc: Any) -> tuple[str, str]:
        raw = tc.function.arguments or "{}"
        try:
            canon = json.dumps(json.loads(raw), sort_keys=True)
        except json.JSONDecodeError:
            canon = raw
        return tc.function.name, canon

    merged = list(native)
    seen = {_key(tc) for tc in merged}
    for tc in recovered:
        if _key(tc) not in seen:
            seen.add(_key(tc))
            merged.append(tc)
    return merged


def strip_tool_call_text(content: str) -> str:
    """Remove leaked tool-call markup from text meant for display/storage."""
    return _STRIP_RE.sub("", content or "").strip()
