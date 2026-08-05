---
name: refactor-simplify
description: Simplify or restructure code without changing behavior. Use when asked to refactor, clean up, or reduce duplication.
---

# Refactor / simplify

A refactor changes structure, never behavior. Green before, green after.

1. **Establish the safety net.** Run the tests covering the target code with
   `run_shell` BEFORE touching anything, and record what passes. If there are no
   tests, say so and either add a characterization test first or keep the
   refactor very small.
2. **Map the blast radius.** `grep` for every caller/importer of what you're
   changing. A rename or signature change must update all of them in the same
   pass.
3. **Refactor in small, reversible steps** with `edit_file` — one move per step
   (extract function, inline variable, dedupe two copies, flatten a nested
   conditional). Re-run the affected tests after each step, not just at the end.
4. **Prefer deletion.** Dead code, unused parameters, needless indirection, and
   stale comments go first — the best simplification is less code.
5. **Do not** change public behavior, reformat untouched code, "improve" naming
   conventions project-wide, or mix a bug fix into the refactor. If you find a
   real bug, report it separately.
6. **Verify.** Run the same tests as step 1 and confirm the identical set
   passes. Then re-read the final diff (`git diff` via run_shell) and check every
   hunk is structural, not behavioral.

Report what was simplified, roughly how many lines were removed, and the test
runs proving behavior is unchanged.
