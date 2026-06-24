---
name: deep-research
description: Research a question across multiple web sources and write a synthesized, cited answer. Use for open-ended questions needing several sources, fact-checking, comparisons, or "what's the current state of X".
---

# Deep research

A repeatable loop for turning a question into a synthesized, **cited** answer
backed by several independent web sources. You have these tools:

- `web_search` — quick list of hits (title, URL, snippet).
- `web_fetch` — read one page as text.
- `deep_research` — search the query **plus sub-queries**, de-dupe, fetch the
  top pages, and return a source-tagged digest in one call. **Prefer this** over
  chaining many `web_search`/`web_fetch` calls.

## Steps

1. **Scope it.** If the question is genuinely ambiguous in a way that changes the
   answer (e.g. unspecified region, budget, version), ask once with `ask_user`.
   Otherwise state your assumptions and proceed — do not stall.

2. **Decompose.** Break the question into 3–5 focused sub-queries that cover
   *different angles* (definition, mechanism, trade-offs, alternatives, recent
   changes), not five rewordings of the same thing.

3. **Gather.** Call `deep_research` with the main `query` and your `subqueries`.
   For a large topic, instead fan out with `spawn_agents` — one sub-agent per
   angle, each told to `deep_research` its slice and return cited findings — then
   collect them. (Sub-agents cannot ask the user, so give each a self-contained task.)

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
