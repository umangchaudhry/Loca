---
name: debug
description: Systematically find and fix a bug from an error, traceback, or wrong behavior. Use when asked to debug or fix a failure.
---

# Debug

Find the cause before touching the fix. Never patch a symptom you can't explain.

1. **Reproduce.** Run the failing thing with `run_shell` (the failing test, the
   command from the report) and read the actual error. If you can't reproduce,
   say so — don't fix blind.
2. **Read the traceback bottom-up.** The last frame in YOUR code is the crime
   scene. `read_file` that spot plus ~30 lines around it.
3. **Trace the bad value backwards.** Where does the wrong value come from?
   `grep` for the function/variable to find callers and writers. Follow the data,
   not your hunch.
4. **State a hypothesis, then test it.** One sentence: "X is None because Y skips
   Z when ...". Confirm it cheaply — add a temporary print/assert, or run a
   narrower command — before editing the real fix.
5. **Fix the cause, minimally.** Edit with `edit_file`. Do not refactor
   surrounding code, do not fix unrelated smells.
6. **Verify.** Re-run the exact reproduction from step 1 and watch it pass. Then
   run the surrounding test file (or suite if cheap) to check for collateral
   damage. Remove any temporary prints you added.

If two hypotheses in a row fail, stop and widen: re-read the error verbatim,
check recent changes (`git log -p --follow <file>` via run_shell), and question
your assumption about what the code is *supposed* to do.
