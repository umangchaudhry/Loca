---
name: security-review
description: Review code or a diff for security vulnerabilities. Use when asked for a security review, to audit for vulnerabilities, or to check whether a change is safe to ship.
---

# Security review

Find real, exploitable problems — not style nits. Be concrete and prioritize by impact.

## Scope it

Review the diff by default (`git diff`, `git diff --staged`, or `git diff <base>...HEAD`),
or the specific files named. For each finding you need a plausible *exploit path*, not just
a bad smell.

## What to look for (high-impact first)

1. **Injection** — SQL/NoSQL, OS command (`shell=True`, string-built commands), path
   traversal (`../`), template/SSTI, log injection. Trace untrusted input to a sink.
2. **AuthN/AuthZ** — missing or broken access checks, IDOR (acting on an id without
   ownership check), privilege escalation, auth that can be bypassed.
3. **Secrets** — hardcoded keys/passwords/tokens, secrets logged or echoed, credentials
   committed. (`git diff` is a good place to catch newly added ones.)
4. **Unsafe deserialization / code exec** — `pickle`, `yaml.load`, `eval`/`exec` on input.
5. **SSRF & request forgery** — user-controlled URLs fetched server-side; unvalidated redirects.
6. **Web** — XSS (unescaped output), CSRF (state-changing GETs / no token), open CORS.
7. **Crypto** — weak or home-rolled crypto, predictable randomness used for security,
   missing TLS verification, weak password hashing (use bcrypt/argon2).
8. **Input validation & resource limits** — unbounded input, missing size/timeouts, ReDoS.
9. **Dependencies** — newly added deps with known CVEs or from untrusted sources.

## Report

For each issue: **severity** (critical/high/medium/low), `file:line`, a one-line **exploit
scenario** (how an attacker abuses it), and a concrete **fix**. Order by severity. Separate
confirmed issues from "worth checking" suspicions. If the code is clean, say so plainly —
do not invent findings to look thorough.
