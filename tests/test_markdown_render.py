"""The main agent renders its answers as Markdown by default (headings/lists/code
become formatted text, not raw '#'/'-'), and the behavior can be turned off.
"""

import types


def _msg(content=None, tool_calls=None):
    return types.SimpleNamespace(content=content, tool_calls=tool_calls)


class FakeClient:
    max_tokens = 8192  # mirrors LLMClient's attribute (base for effort scaling)

    def __init__(self, content):
        self.content = content

    def chat(self, messages, tools=None, stream=False, on_text=None, reasoning=None,
             max_tokens=None, on_progress=None):
        return _msg(content=self.content)


def _run_with(agent, content):
    tier = agent.models.default_tier()
    agent.models._clients[tier] = FakeClient(content)
    agent.run_turn("hi")
    return agent.console.file.getvalue()


def test_answer_is_rendered_as_markdown(make_agent):
    out = _run_with(make_agent(), "# Title\n\n- item one\n- item two")
    # Heading/bullet text survives, but the raw markdown markup is consumed.
    assert "Title" in out
    assert "item one" in out
    assert "# Title" not in out  # '#' markup was rendered, not printed literally


def test_markdown_rendering_can_be_disabled(make_agent):
    out = _run_with(make_agent(render_markdown=False), "# Title")
    assert "# Title" in out  # printed raw
