from localagent import session


def test_save_resume_roundtrip(make_agent, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCA_SESSIONS_DIR", str(tmp_path / "sessions"))
    agent = make_agent()
    agent.main.messages.append({"role": "user", "content": "hi"})
    agent.main.messages.append({"role": "assistant", "content": "hello there"})
    saved = list(agent.main.messages)

    session.save(agent, "mysession")
    assert "mysession" in session.list_sessions()

    # wipe the live conversation, then resume
    agent.main.messages = [agent.main.messages[0]]
    msg = session.resume(agent, "mysession")
    assert "mysession" in msg
    assert agent.main.messages == saved
