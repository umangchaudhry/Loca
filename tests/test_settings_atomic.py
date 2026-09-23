"""Settings writes must not be able to corrupt the file.

Two writers is now normal — the CLI can answer "always allow" while the browser
UI pins a model — and a half-written settings.toml does not fail loudly: it fails
to parse, `_read` returns {}, and the user's permission rules quietly vanish.
"""

from __future__ import annotations

import threading

import pytest

from localagent import settings


@pytest.fixture(autouse=True)
def private_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "GLOBAL_SETTINGS", tmp_path / "settings.toml")
    return tmp_path


def test_a_shorter_write_does_not_leave_the_old_tail_behind():
    settings.set_model_tier("small", "/models/a-very-long-model-name-indeed.gguf")
    settings.set_model_tier("large", "/models/b.gguf")
    settings.set_model_tier("small", None)
    assert settings.load_model_tiers() == {"large": "/models/b.gguf"}
    assert "a-very-long" not in settings.GLOBAL_SETTINGS.read_text()


def test_concurrent_writers_always_leave_a_readable_file():
    settings.append_rule("allow", "run_shell(git status*)", scope="global")

    errors: list[Exception] = []

    def hammer(n: int) -> None:
        try:
            for i in range(25):
                if n % 2:
                    settings.set_model_tier("small", f"/models/{'x' * (i * 7)}.gguf")
                else:
                    settings.append_rule("allow", f"run_shell(cmd{i}*)", scope="global")
        except Exception as exc:  # pragma: no cover - the failure we are ruling out
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    # Whoever wrote last, the file parses and the rule that started it is intact.
    assert settings.load_permission_rules()["allow"]
    assert "run_shell(git status*)" in settings.load_permission_rules()["allow"]


def test_the_two_tables_do_not_evict_each_other():
    settings.append_rule("deny", "run_shell(git push*)", scope="global")
    settings.set_model_tier("large", "/models/big.gguf")
    assert settings.load_model_tiers() == {"large": "/models/big.gguf"}
    assert settings.load_permission_rules()["deny"] == ["run_shell(git push*)"]
