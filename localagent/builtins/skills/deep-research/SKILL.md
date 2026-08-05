---
name: deep-research
description: Research a question across multiple web sources and write a synthesized, cited answer. Use for open-ended questions needing several sources, fact-checking, comparisons, or "what's the current state of X".
---

# Deep research

A repeatable loop for turning a question into a synthesized, **cited** answer
backed by several independent web sources. Your toolset depends on who loaded
this skill (sub-agents are restricted) — use what you actually have:

- `deep_research` (if you have it) — searches the query **plus sub-queries**,
  de-dupes, fetches the top pages, and returns a source-tagged digest in one
  call. **Prefer this** over chaining many calls.
- Otherwise chain `web_search` (list of hits: title, URL, snippet) and
  `web_fetch` (read one page as text): search each sub-query, then fetch the
  2–3 most promising hits per query.

## Steps

1. **Scope it.** If the question is genuinely ambiguous in a way that changes the
   answer (e.g. unspecified region, budget, version), ask once with `ask_user` —
   if you have that tool. Sub-agents don't: state your assumptions and proceed —
   do not stall.

2. **Decompose.** Break the question into 3–5 focused sub-queries that cover
   *different angles* (definition, mechanism, trade-offs, alternatives, recent
   changes), not five rewordings of the same thing.

3. **Gather.** Run your sub-queries with the tools you have (see above). For a
   large topic, if you have `spawn_agents`, fan out — one sub-agent per angle,
   each told to research its slice and return cited findings — then collect
   them. (Sub-agents cannot ask the user, so give each a self-contained task.)

4. **Synthesize.** Write a structured answer (short intro, then sections or bullets).
   Cite every non-obvious claim inline as `[n]`, matching the digest's source numbers.

5. **Cross-verify.** Before trusting a key claim, confirm it appears in **≥2
   independent sources**. Explicitly flag claims that rest on a single source,
   that sources disagree on, or that look outdated. Don't launder a guess as fact.

6. **Close with Sources.** End with a numbered `Sources:` list of the URLs you cited.

## Quality bar

- Distinguish what the sources *say* from your own inference.
- Note gaps ("no source covered X") rather than filling them with speculation.
- Watch dates — for fast-moving topics, prefer recent sources and say so.
- Keep it tight: synthesis over transcription. Don't paste raw page dumps.
