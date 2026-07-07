import json

from localagent.toolcalls import merge_tool_calls, recover_tool_calls, strip_tool_call_text


def _args(call):
    return json.loads(call.function.arguments)


def test_qwen_leak_missing_wrapper():
    # The exact failure observed: a tool call without its opening <tool_call> tag.
    leak = "<function=read_file>\n<parameter=path>\nfib.py\n</parameter>\n</function>\n</tool_call>"
    calls = recover_tool_calls(leak)
    assert len(calls) == 1
    assert calls[0].function.name == "read_file"
    assert _args(calls[0]) == {"path": "fib.py"}


def test_qwen_coerces_types():
    txt = "<function=read_file><parameter=path>a.py</parameter><parameter=start_line>3</parameter></function>"
    a = _args(recover_tool_calls(txt)[0])
    assert a == {"path": "a.py", "start_line": 3}  # "3" coerced to int, path stays str


def test_hermes_json():
    txt = '<tool_call>{"name": "run_shell", "arguments": {"command": "ls"}}</tool_call>'
    calls = recover_tool_calls(txt)
    assert calls[0].function.name == "run_shell"
    assert _args(calls[0]) == {"command": "ls"}


def test_mistral():
    txt = '[TOOL_CALLS][{"name": "glob", "arguments": {"pattern": "*.py"}}]'
    calls = recover_tool_calls(txt)
    assert calls[0].function.name == "glob"
    assert _args(calls[0]) == {"pattern": "*.py"}


def test_no_tool_call_returns_empty():
    assert recover_tool_calls("Just a normal answer, nothing to call here.") == []


def test_strip_tool_call_text():
    leak = "Sure.\n<function=read_file><parameter=path>x</parameter></function></tool_call>"
    stripped = strip_tool_call_text(leak)
    assert "function=" not in stripped and "tool_call" not in stripped
    assert stripped == "Sure."


def test_merge_appends_new_calls_after_native():
    native = recover_tool_calls("<function=read_file><parameter=path>a.py</parameter></function>")
    leaked = recover_tool_calls("<function=read_file><parameter=path>b.py</parameter></function>")
    merged = merge_tool_calls(native, leaked)
    assert [_args(c)["path"] for c in merged] == ["a.py", "b.py"]


def test_merge_drops_duplicates_despite_json_formatting():
    # Same tool + same arguments must dedupe even when the JSON encoding differs
    # (key order / whitespace), since one side is server-parsed and one recovered.
    native = recover_tool_calls(
        '<tool_call>{"name": "edit_file", "arguments": {"path": "a.py", "old_string": "x"}}</tool_call>'
    )
    dup = recover_tool_calls(
        '<tool_call>{"name": "edit_file", "arguments": {"old_string": "x", "path": "a.py"}}</tool_call>'
    )
    assert len(merge_tool_calls(native, dup)) == 1
