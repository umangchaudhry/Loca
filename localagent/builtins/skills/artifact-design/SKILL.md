---
name: artifact-design
description: Design guidance for building a polished, self-contained HTML page meant to be looked at — a visual report, diagram, dashboard, landing page, slide, or data visualization. Use whenever you're about to write an .html file as a deliverable, or the user asks to "make it visual", "build a page/dashboard/diagram", or "make this look good".
---

# Artifact design

When you build an HTML page to be *looked at* (not a plain doc, not code), design it
deliberately. Produce **one self-contained .html file** and open it in a browser to
check it actually looks right. The goal is a page that feels chosen, not templated.

## When to use this

- A visual deliverable: report, architecture/diagram, dashboard, landing page, slide
  deck, data viz — anything whose value is in being *seen*.
- **Skip it** for plain Markdown docs/READMEs, code, or terminal output. Those don't
  need a visual identity.

## 1. Calibrate the treatment (don't over-design)

Match effort to the job — every page gets real craft, but the *kind* differs:

- **Utilitarian-but-polished** (most pages: a plan, memo, report, diagram): real
  typographic hierarchy, considered spacing, a proper palette. No giant flashy hero,
  flourishes kept tasteful and few.
- **Editorial** (a landing page, something the user will keep or share): opinionated,
  a hero that states a thesis, one real aesthetic risk where it serves the work.

A well-composed page is never the wrong answer; an over-designed one sometimes is.

**Honor what's already there first.** If the project has a design system (a theme file,
brand colors, existing component CSS), use it. Precedence: the user's words → the
project's system → your choices.

## 2. Sketch a design plan before writing any HTML

Write a tiny token system, grounded in the subject's own world (its materials,
vernacular, instruments — that's where distinctive choices come from):

- **Color** — 4–6 named hex values. Choose neutrals with a slight hue bias toward the
  accent, not a pure mid-grey (which reads as unconsidered). Pick **one** bold accent
  and spend boldness in that one place; keep everything around it quiet.
- **Type** — 2+ roles: a display/heading face, a body face, optionally a mono for
  data/labels. Set a type scale and stay on it.
- **Layout** — one or two sentences describing the structure.

Then build, deriving every color and type decision from the plan.

## 3. Avoid the AI-generated look

Where nothing is specified, do **not** default to these (they read as machine-made):
warm cream `#F4F1EA` + serif + terracotta; near-black with a lone acid-green or
vermilion pop; a purple→blue gradient hero on white; Inter or Space Grotesk as the
"safe" face; emoji as section markers; everything centered; `rounded-lg` on everything;
an accent bar on rounded cards. If the user explicitly asked for one of these, do it —
their words win. Otherwise spend your freedom elsewhere.

## 4. Fundamentals

- **Typography carries the page**, even when it isn't about type. Keep running text
  near 65 characters wide; give headings `text-wrap: balance`; give uppercase labels a
  little `letter-spacing`.
- **Fonts must not silently fall back.** Web-font CDNs may be blocked or offline, so
  don't link a font URL and hope. Prefer system stacks (`-apple-system, system-ui`;
  `ui-monospace, "SF Mono", Menlo`) or inline a face as a `@font-face` `data:` URI.
- **Let layout do the spacing** — flex/grid with `gap`, not per-element margins that
  collapse or double. Wide content (tables, code, diagrams) goes in its own
  `overflow-x: auto` container so the page body never scrolls sideways. Use
  `font-variant-numeric: tabular-nums` for columns of digits.
- **Color encodes meaning.** Keep semantic state (good / warning / bad) separate from
  the accent hue. For a dashboard, encode state in form too — a pill, a chip, a stripe —
  so what needs attention reads at a glance.
- **Copy is design material.** Name things the way the user recognizes them, active
  voice, specific over clever. No lorem — use real content.
- **Structure encodes information.** Numbered markers (01 / 02 / 03), eyebrows, and
  dividers should reflect something true (an actual sequence), not just decorate.
- **Build clean.** Close every tag, quote attributes, give keyboard focus a visible
  `:focus-visible` state, and respect `prefers-reduced-motion`. For generative or
  decorative graphics use Canvas/WebGL rather than hand-authoring huge SVG paths.

## 5. Make it self-contained

One `.html` file that opens and looks right with **no network**: inline all CSS and JS,
embed images as `data:` URIs. Make it responsive — relative units, flex/grid, and
`max-width: 100%` on media.

## 6. Ship it — then actually look

1. Write the file with `write_file`.
2. Open it so you (and the user) can see it: on macOS, `open path/to/page.html`.
3. **Look at the result** and fix the bugs that hide between source and output —
   overlapping elements, low contrast, a body that scrolls sideways, a font that fell
   back. A page isn't done because the HTML is valid; it's done when it looks right.
