---
name: test-writing
description: Write focused, meaningful tests for new or existing code. Use when asked to add or improve tests.
---

# Test writing

Tests exist to catch regressions and document behavior — not to inflate a count.

1. **Find the existing conventions first.** `glob` for `test_*.py` / `*.test.*`
   / `*_test.go` etc., `read_file` one or two nearby test files, and match their
   style exactly: runner, fixtures, naming, assertion helpers. Never introduce a
   new test framework into a project that has one.
2. **Read the code under test** and list what can go wrong: the happy path, each
   error path, and the edges (empty, zero, one, many, unicode, None/null).
3. **Write one test per behavior**, named for the behavior
   (`test_rejects_expired_token`), not the method (`test_process_2`). Arrange /
   act / assert; keep each test independent — no ordering, no shared mutable
   state.
4. **Assert on outcomes, not implementation.** Prefer checking return values,
   file contents, and errors raised over asserting that internals were called.
   Mock only true boundaries (network, clock, subprocess).
5. **Watch each new test fail or nearly-fail once** if practical (e.g. run it
   against a deliberately broken expectation) — a test that can't fail is
   decoration.
6. **Run the tests** with `run_shell` (e.g. `python -m pytest path/to/test -q`)
   and read the output. All green, including the pre-existing ones.

Report which behaviors are now covered and any you deliberately left uncovered.
