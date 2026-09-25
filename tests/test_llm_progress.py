"""Stream progress: the parts of a response that carry no text still get reported.

On a long context, llama.cpp can spend a minute reading new prompt tokens, and a
tool call writing a whole file streams its arguments for minutes — neither goes
through ``on_text``, so without ``on_progress`` both look like a frozen UI.
"""

import types

from localagent.llm import LLMClient


def _chunk(extra=None, tool=None, content=None):
    tool_calls = None
    if tool is not None:
        index, name, args = tool
        fn = types.SimpleNamespace(name=name, arguments=args)
        tool_calls = [types.SimpleNamespace(index=index, id=None, function=fn)]
    delta = types.SimpleNamespace(content=content, tool_calls=tool_calls)
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(delta=delta)], model_extra=extra or {}
    )


def _client(chunks, report_usage=True):
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        return iter(chunks)

    c = LLMClient(
        base_url="http://test", api_key="k", model="m",
        temperature=0.0, max_tokens=16, report_usage=report_usage,
    )
    c.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    return c, seen


def test_prefill_tool_and_timing_events_are_reported():
    chunks = [
        _chunk({"prompt_progress": {"total": 140508, "cache": 137681, "processed": 137681}}),
        _chunk({"prompt_progress": {"total": 140508, "cache": 137681, "processed": 139054}}),
        _chunk({"prompt_progress": {"total": 140508, "cache": 137681, "processed": 140508}}),
        _chunk(tool=(0, "run_shell", "")),
        _chunk(tool=(0, "", '{"command": "ls')),
        _chunk(tool=(0, "", ' -la"}')),
        _chunk({"timings": {"prompt_per_second": 50.9, "predicted_per_second": 6.99,
                            "predicted_n": 207}}),
    ]
    client, sent = _client(chunks)
    events = []

    msg = client.chat([{"role": "user", "content": "hi"}], stream=True, on_progress=events.append)

    assert sent["extra_body"]["return_progress"] is True
    prefill = [e for e in events if e["kind"] == "prefill"]
    # Only the uncached part is work: 2,827 new tokens, not 140k.
    assert [(e["done"], e["total"]) for e in prefill] == [(0, 2827), (1373, 2827), (2827, 2827)]
    tools = [e for e in events if e["kind"] == "tool"]
    assert tools[-1] == {"kind": "tool", "index": 0, "name": "run_shell",
                         "chars": len('{"command": "ls -la"}')}
    assert {"kind": "timings", "prompt_tps": 50.9, "gen_tps": 6.99, "gen_tokens": 207} in events
    assert msg.tool_calls[0].function.arguments == '{"command": "ls -la"}'


def test_progress_is_not_requested_from_servers_that_are_not_llama_cpp():
    client, sent = _client([_chunk(content="hi")], report_usage=False)

    client.chat([{"role": "user", "content": "hi"}], stream=True, on_progress=lambda e: None)

    assert "return_progress" not in (sent.get("extra_body") or {})


def test_a_failing_progress_callback_never_breaks_the_request():
    client, _ = _client([_chunk(tool=(0, "read_file", '{"path": "a"}')), _chunk(content="done")])

    def boom(event):
        raise RuntimeError("display bug")

    msg = client.chat([{"role": "user", "content": "hi"}], stream=True, on_progress=boom)

    assert msg.content == "done" and msg.tool_calls[0].function.name == "read_file"
