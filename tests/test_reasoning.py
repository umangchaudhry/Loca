from localagent.reasoning import ReasoningFilter, strip_reasoning


def test_strip_reasoning():
    clean, reasoning = strip_reasoning("<think>secret</think>answer")
    assert clean == "answer"
    assert "secret" in reasoning


def test_strip_none():
    assert strip_reasoning(None) == ("", "")


def test_filter_inline():
    rf = ReasoningFilter()
    out = rf.feed("<think>x</think>hello") + rf.flush()
    assert "".join(t for t, is_r in out if not is_r) == "hello"
    assert "".join(t for t, is_r in out if is_r) == "x"


def test_filter_tag_split_across_chunks():
    rf = ReasoningFilter()
    out = rf.feed("<thi")  # partial opening tag must be held back, not emitted
    out += rf.feed("nk>secret</think>done")
    out += rf.flush()
    assert "".join(t for t, is_r in out if not is_r) == "done"
    assert "secret" not in "".join(t for t, is_r in out if not is_r)
