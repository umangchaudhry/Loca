/* Loca web UI.
 *
 * One SSE stream in, a few JSON posts out. The transcript is rebuilt from the
 * event log, so a reload mid-turn replays everything and then keeps streaming
 * (the server hands back every event newer than the last id we saw).
 *
 * There is one layout, always: projects left, transcript middle, mission
 * control right, prompt along the bottom. "No workspace open" is a state of the
 * transcript, not a different page.
 */
(() => {
  "use strict";

  const TOKEN = document.querySelector('meta[name="loca-token"]').content;
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  };
  const CALM = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const stream = $("stream");
  const app = $("app");

  let homeData = null;
  let currentState = null;
  let commands = [];
  let busy = false;
  let mode = "boot";

  // ── api ────────────────────────────────────────────────────────────
  async function post(path, body) {
    try {
      const res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Loca-Token": TOKEN },
        body: JSON.stringify(body || {}),
      });
      return await res.json();
    } catch (err) {
      note("connection lost: " + err, "error");
      return null;
    }
  }

  async function get(path) {
    const join = path.includes("?") ? "&" : "?";
    const res = await fetch(`${path}${join}token=${encodeURIComponent(TOKEN)}`);
    return await res.json();
  }

  function setMode(next) {
    mode = next;
    document.body.dataset.mode = next;
    $("input").placeholder =
      next === "work"
        ? "Ask Loca · / commands · @ attach a file…"
        : next === "opening"
        ? "starting up — type ahead if you like…"
        : "Ask anything · / commands · @ attach a file…";
    setTimeout(() => {
      workPrompt.grow();
      $("input").focus();
    }, 50);
  }

  const bytes = (n) => {
    if (!n) return "—";
    const gb = n / 1073741824;
    return gb >= 1 ? gb.toFixed(1) + " GB" : Math.round(n / 1048576) + " MB";
  };

  function ago(mtime) {
    if (!mtime) return "";
    const secs = Date.now() / 1000 - mtime;
    if (secs < 90) return "now";
    if (secs < 5400) return Math.round(secs / 60) + "m";
    if (secs < 172800) return Math.round(secs / 3600) + "h";
    return Math.round(secs / 86400) + "d";
  }

  // ── stream ─────────────────────────────────────────────────────────
  let answerEl = null;
  let answerBuf = "";
  let answerDirty = false;
  let reasonEl = null;
  const toolEls = new Map();
  const activityRows = [];

  function nearBottom() {
    return stream.scrollHeight - stream.scrollTop - stream.clientHeight < 120;
  }

  function append(node, keepPinned) {
    const pinned = keepPinned !== false && nearBottom();
    stream.appendChild(node);
    if (pinned) stream.scrollTop = stream.scrollHeight;
    return node;
  }

  function note(text, tone) {
    append(el("div", "line " + (tone || "muted"), text));
  }

  // The silent stretches of a turn — the server reading new tool output, or the
  // model writing a tool call's arguments — stream no text, and on a long
  // context either can run for minutes. One quiet line at the foot of the stream
  // says which it is, until real output takes its place.
  let pendingEl = null;

  function showPending(s) {
    if (!(s && s.busy && s.label && (s.phase === "reading" || s.phase === "calling"))) {
      clearPending();
      return;
    }
    if (!pendingEl) pendingEl = el("div", "pending");
    if (stream.lastElementChild !== pendingEl) append(pendingEl);
    pendingEl.textContent = "✻ " + s.label;
  }

  function clearPending() {
    if (pendingEl) pendingEl.remove();
    pendingEl = null;
  }

  function resetStream() {
    pendingEl = null;
    stream.textContent = "";
    openingLine = null;
    answerEl = null;
    answerBuf = "";
    reasonEl = null;
    toolEls.clear();
    activityRows.length = 0;
    fill($("activity"), null, null, "idle");
  }

  // ── the welcome block ──────────────────────────────────────────────
  const GREETINGS = [
    "What are we building?",
    "Where should we start?",
    "Ready when you are.",
    "What's on the workbench?",
    "Point me at something.",
    "What needs untangling?",
    "What's the mission today?",
  ];

  function timeGreeting() {
    const h = new Date().getHours();
    if (h < 5) return "Still up?";
    if (h < 12) return "Good morning.";
    if (h < 18) return "Good afternoon.";
    return "Good evening.";
  }

  let greetTimer = null;
  let rotateTimer = null;

  function typeInto(target, text) {
    clearInterval(greetTimer);
    if (CALM) {
      target.textContent = text;
      return;
    }
    target.textContent = "";
    let i = 0;
    greetTimer = setInterval(() => {
      target.textContent = text.slice(0, ++i);
      if (i >= text.length) clearInterval(greetTimer);
    }, 24);
  }

  function nextGreeting() {
    const target = document.querySelector(".welcome .hello .txt");
    if (!target) return;
    const line = GREETINGS[Math.floor(Math.random() * GREETINGS.length)];
    typeInto(target, `${timeGreeting()} ${line}`);
  }

  function stopGreeting(stop) {
    // Arming the rotation must not clear the typing interval that just started
    // it — that left the greeting frozen a character or two in.
    clearInterval(rotateTimer);
    if (stop) {
      clearInterval(greetTimer);
      return;
    }
    if (!CALM) rotateTimer = setInterval(nextGreeting, 14000);
  }

  function renderWelcome(home) {
    resetStream();
    const box = el("div", "welcome");

    const head = el("div", "line muted", `◆ LOCA v${home.version || ""} — local agent`);
    box.appendChild(head);

    const hello = el("div", "hello");
    hello.appendChild(el("span", "txt"));
    hello.appendChild(el("span", "tick", "▮"));
    box.appendChild(hello);

    box.appendChild(el("div", "said",
      "Everything runs on this machine — no account, no network. Type below to " +
      "start a chat in a scratch space, or open a folder from the left to read " +
      "and edit real files."));

    const row = el("div", "setrow");
    row.id = "homeSettings";
    box.appendChild(row);

    box.appendChild(el("hr", "rule"));
    const keys = el("div", "keys");
    keys.innerHTML =
      "<b>/</b> commands &nbsp; <b>↑</b> history &nbsp; <b>⇧↵</b> newline &nbsp; " +
      "<b>⌘O</b> open a folder &nbsp; <b>⌘B</b> projects &nbsp; <b>⌘J</b> mission control";
    box.appendChild(keys);

    append(box);
    renderHomeSettings(home);
    nextGreeting();
    stopGreeting(false);
  }

  // The same knobs the work view exposes, for the session that has not started
  // yet — clicking one cycles it, and it applies to whatever opens next.
  function renderHomeSettings(home) {
    const row = $("homeSettings");
    if (!row) return;
    row.textContent = "";
    const s = home.settings || {};
    const opts = home.options || {};
    if (s.error) {
      row.appendChild(el("div", "empty", s.error));
      return;
    }
    const chips = [];
    if ((s.tiers || []).length > 1) {
      chips.push({ key: "tier", label: "model", value: s.tier,
                   values: s.tiers.map((t) => t.name),
                   title: (s.tiers.find((t) => t.name === s.tier) || {}).label || "" });
    }
    chips.push({ key: "effort", label: "effort", value: s.effort, values: opts.effort || [],
                 title: "how long it thinks, and how many steps it may take" });
    chips.push({ key: "mode", label: "mode", value: s.mode,
                 values: [...(opts.mode || []), "plan"],
                 title: "ask · allowlist · auto · plan (read-only)" });
    if ((s.tiers || []).length > 1) {
      chips.push({ key: "routing", label: "routing", value: s.routing,
                   values: opts.routing || [], title: "auto picks a tier per message" });
    }

    for (const chip of chips) {
      const btn = el("button", "setchip");
      btn.appendChild(el("span", "k", chip.label));
      btn.appendChild(el("span", "v", chip.value || "—"));
      btn.title = `${chip.title} — click to cycle (${chip.values.join(" · ")})`;
      btn.addEventListener("click", () => {
        const at = chip.values.indexOf(chip.value);
        // One path for every control, so the strip, the ⚙ chip and the live
        // session cannot be left showing different answers.
        applySettings({ [chip.key]: chip.values[(at + 1) % chip.values.length] });
      });
      row.appendChild(btn);
    }
  }

  // ── sidebar: chats and projects ────────────────────────────────────
  // Chats are the conversations that belong to nowhere in particular — they
  // live in the scratch workspace, but that is an implementation detail the
  // sidebar does not need to show. Everything else is grouped by its folder.
  const openGroups = new Set();

  function renderSidebar(projectList, currentPath) {
    homeData = homeData || {};
    const scratchPath = homeData.scratch || "";
    const all = projectList || [];
    const chats = all.find((p) => p.scratch || p.path === scratchPath);
    const projects = all.filter((p) => p !== chats);

    // — chats —
    const chatHost = $("chatList");
    const inScratch = !!currentPath && currentPath === scratchPath;
    // Which row is the open conversation. The server says (the file it was
    // resumed from, else the autosave once there is something in it, else
    // none): guessing "the autosave row" here kept a chat that had just been
    // cleared or deleted highlighted as if it were still open.
    const livePath = (currentState && currentState.live_path) || "";
    const isLive = (conv) => inScratch && !!livePath && conv.path === livePath;
    fill(chatHost, (chats && chats.conversations) || null, (conv) => {
      const row = el("div", "conv" + (isLive(conv) ? " live" : ""));
      row.appendChild(el("span", "t", conv.preview || conv.name));
      row.appendChild(el("span", "when", ago(conv.mtime)));
      row.title = `${conv.messages} messages · ${conv.saved_at}\n${conv.path}`;
      row.addEventListener("click", () => {
        if (inScratch) post("/resume", { path: conv.path });
        else openWorkspace({ scratch: true, resume: conv.path });
      });
      row.appendChild(forgetButton("delete this chat", () =>
        forget({ conversation: conv.path })));
      return row;
    }, "no chats yet");

    // — projects —
    const host = $("projectList");
    host.textContent = "";
    if (!projects.length) {
      host.appendChild(el("div", "empty", "none yet — open a folder"));
      return;
    }
    for (const project of projects) {
      const group = el("div", "projgroup");
      group.dataset.open = openGroups.has(project.path) ? "1" : "0";
      const isCurrent = project.path === currentPath;

      const row = el("button", "proj" + (isCurrent ? " current" : ""));
      row.appendChild(el("span", "ico", "▸"));
      row.appendChild(el("span", "t", project.name));
      row.appendChild(el("span", "when", ago(project.mtime)));
      row.appendChild(forgetButton("forget this project (its folder is untouched)", () =>
        forget({ path: project.path })));
      row.title = `${project.path}\n${project.preview || ""}`;
      row.addEventListener("click", (e) => {
        // The caret expands; the label opens. Both live in one row so the
        // sidebar stays a list rather than a tree of controls.
        if (e.offsetX < 22) {
          const open = group.dataset.open === "1";
          group.dataset.open = open ? "0" : "1";
          if (open) openGroups.delete(project.path);
          else openGroups.add(project.path);
          return;
        }
        openWorkspace({ path: project.path });
      });
      group.appendChild(row);

      const convs = el("div", "convs");
      const fresh = el("div", "conv new");
      fresh.appendChild(el("span", "t", "＋ new conversation"));
      fresh.addEventListener("click", () => {
        if (isCurrent) startNewChat();
        else openWorkspace({ path: project.path });
      });
      convs.appendChild(fresh);
      const liveHere = (currentState && currentState.live_path) || "";
      for (const conv of project.conversations || []) {
        const live = isCurrent && !!liveHere && conv.path === liveHere;
        const line = el("div", "conv" + (live ? " live" : ""));
        line.appendChild(el("span", "t", conv.preview || conv.name));
        line.appendChild(el("span", "when", ago(conv.mtime)));
        line.title = `${conv.messages} messages · ${conv.saved_at}\n${conv.path}`;
        line.addEventListener("click", () => {
          if (isCurrent) post("/resume", { path: conv.path });
          else openWorkspace({ path: project.path, resume: conv.path });
        });
        line.appendChild(forgetButton("delete this conversation", () =>
          forget({ conversation: conv.path })));
        convs.appendChild(line);
      }
      group.appendChild(convs);
      host.appendChild(group);
    }
  }

  // Removing something from the sidebar deletes its saved conversations —
  // that store is the only record it exists — so the row asks first, in place.
  function forgetButton(title, onConfirm) {
    const btn = el("button", "x", "✕");
    btn.title = title;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (btn.dataset.armed === "1") {
        onConfirm();
        return;
      }
      btn.dataset.armed = "1";
      btn.textContent = "sure?";
      setTimeout(() => {
        btn.dataset.armed = "0";
        btn.textContent = "✕";
      }, 3000);
    });
    return btn;
  }

  function forget(body) {
    post("/forget", body).then((res) => {
      if (res && res.home) {
        homeData = Object.assign(homeData || {}, res.home);
        renderSidebar(res.home.projects, currentState ? currentState.workspace : "");
      } else if (res && res.error) note(res.error, "warn");
    });
  }

  // Opening a new chat closes the one on screen: the server clears the agent
  // and sends `cleared`, which redraws the view from empty. While a turn is
  // running it waits for that turn, so say so — nothing visible happens yet.
  function startNewChat() {
    post("/new").then((res) => {
      if (!res) return;
      if (res.error) note(res.error, "warn");
      else if (res.queued) note("(a new chat opens when this turn finishes)", "muted");
    });
  }

  function newChat() {
    const scratchPath = (homeData && homeData.scratch) || "";
    if (currentState && currentState.workspace === scratchPath) startNewChat();
    else openWorkspace({ scratch: true });
  }

  function openWorkspace(opts) {
    post("/open", opts).then((res) => {
      if (res && res.ok === false) note(res.error || "Could not open that folder.", "error");
    });
  }

  $("newChat").addEventListener("click", newChat);
  $("attachBtn").addEventListener("click", () => openPicker(pickerStart(), "file"));
  $("homeBtn").addEventListener("click", () => post("/close"));
  $("browseBtn").addEventListener("click", () => openPicker(pickerStart()));
  $("wsChip").addEventListener("click", () => openPicker(pickerStart()));

  function pickerStart() {
    if (currentState && currentState.workspace) return currentState.workspace;
    return homeData && homeData.cwd;
  }

  // ── @mentions ──────────────────────────────────────────────────────
  // A message attaches a file by pointing at it — `@src/app.py` — which the
  // CLI expands before the turn runs (localagent.mentions). This regex is the
  // server's, so what the chips show is what will actually be attached. A path
  // with spaces is quoted: @"My Notes/todo.md".
  const MENTION = /(?<!\S)@(?:"([^"\n]+)"|(\S+))/g;

  function mentionsIn(text) {
    const out = [];
    for (const m of text.matchAll(MENTION)) {
      const token = m[1] != null ? m[1] : m[2].replace(/[.,;:)]+$/, "");
      // @alice in prose is a name, not a file; the server draws the same line.
      if (!(token.includes("/") || token.includes("."))) continue;
      const end = m[1] != null ? m.index + m[0].length : m.index + 1 + token.length;
      out.push({ token, start: m.index, end });
    }
    return out;
  }

  const mentionToken = (path) => (/\s/.test(path) ? `@"${path}"` : "@" + path);
  const isImagePath = (path) => /\.(png|jpe?g|gif|webp|bmp)$/i.test(path);
  const fileSize = (n) =>
    !n ? "empty" : n < 1024 ? n + " B" : n < 1048576 ? Math.round(n / 1024) + " KB"
                                                    : (n / 1048576).toFixed(1) + " MB";

  // A user line with its mentions picked out.
  function userText(text) {
    const span = el("span");
    let last = 0;
    for (const m of mentionsIn(text)) {
      if (m.start > last) span.appendChild(document.createTextNode(text.slice(last, m.start)));
      span.appendChild(el("span", "mention", text.slice(m.start, m.end)));
      last = m.end;
    }
    span.appendChild(document.createTextNode(text.slice(last)));
    return span;
  }

  // ── markdown ───────────────────────────────────────────────────────
  // Model output is untrusted text: everything is escaped before a single tag
  // is added, and no raw HTML from the model ever reaches innerHTML.
  const esc = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  function inline(s) {
    return s
      .replace(/`([^`]+)`/g, (_, c) => `<code>${c}</code>`)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
      .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, t, href) =>
        /^(https?:|mailto:)/i.test(href)
          ? `<a href="${href}" target="_blank" rel="noopener noreferrer">${t}</a>`
          : `${t} (${href})`
      )
      // Models write <br> inside table cells. It arrives escaped like all other
      // HTML; this re-emits a break of the page's own — the model's tag never
      // reaches the DOM.
      .replace(/&lt;br\s*\/?&gt;/gi, "<br>");
  }

  // ── tables (GFM): a header row, a delimiter row of dashes, then body rows.
  // Model answers lean on tables for comparisons; without this they were a wall
  // of pipes.
  const isTableRule = (line) =>
    line.includes("|") && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(line);

  function splitRow(line) {
    // "\|" is a literal pipe inside a cell, not a cell boundary.
    const inner = line.trim().replace(/\\\|/g, "\u0000P").replace(/^\|/, "").replace(/\|$/, "");
    return inner.split("|").map((c) => c.replace(/\u0000P/g, "|").trim());
  }

  const alignOf = (rule) => (/^:-+:$/.test(rule) ? "c" : /^-+:$/.test(rule) ? "r" : "");

  function table(header, aligns, rows) {
    const cell = (tag, text, i) =>
      `<${tag}${aligns[i] ? ` class="${aligns[i]}"` : ""}>${inline(text)}</${tag}>`;
    // The header sets the column count: short rows are padded, long ones clipped.
    const row = (tag, cells) =>
      `<tr>${header.map((_, i) => cell(tag, cells[i] ?? "", i)).join("")}</tr>`;
    return (
      `<div class="tablewrap"><table><thead>${row("th", header)}</thead>` +
      `<tbody>${rows.map((r) => row("td", r)).join("")}</tbody></table></div>`
    );
  }

  function markdown(src) {
    const fences = [];
    let text = esc(src).replace(/```([\w+-]*)\n?([\s\S]*?)(?:```|$)/g, (_, lang, body) => {
      fences.push(`<pre><code data-lang="${lang}">${body.replace(/\n$/, "")}</code></pre>`);
      return `\u0000F${fences.length - 1}\u0000`;
    });

    const out = [];
    let list = null;
    const closeList = () => {
      if (list) {
        out.push(`</${list}>`);
        list = null;
      }
    };

    const lines = text.split("\n");
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].replace(/\s+$/, "");
      // A fence placeholder is not always alone on its line: while an answer is
      // still streaming the opening ``` sits at the end of a line of prose, and
      // the block that follows has no closing fence yet.
      if (line.includes("\u0000F")) {
        closeList();
        const pieces = line.split(/\u0000F(\d+)\u0000/);
        pieces.forEach((piece, i) => {
          if (i % 2 === 1) out.push(fences[Number(piece)]);
          else if (piece.trim()) out.push(`<p>${inline(piece)}</p>`);
        });
        continue;
      }
      if (!line.trim()) {
        closeList();
        continue;
      }
      if (line.includes("|") && i + 1 < lines.length && isTableRule(lines[i + 1])) {
        closeList();
        const header = splitRow(line);
        const aligns = splitRow(lines[i + 1]).map(alignOf);
        const rows = [];
        let j = i + 2;
        while (j < lines.length && lines[j].trim() && lines[j].includes("|")) {
          rows.push(splitRow(lines[j++]));
        }
        out.push(table(header, aligns, rows));
        i = j - 1;
        continue;
      }
      let m;
      if ((m = line.match(/^(#{1,6})\s+(.*)$/))) {
        closeList();
        const level = Math.min(m[1].length + 1, 3);
        out.push(`<h${level}>${inline(m[2])}</h${level}>`);
      } else if (/^(-{3,}|\*{3,}|_{3,})$/.test(line.trim())) {
        closeList();
        out.push("<hr>");
      } else if ((m = line.match(/^\s*([-*+])\s+(.*)$/))) {
        if (list !== "ul") {
          closeList();
          out.push("<ul>");
          list = "ul";
        }
        out.push(`<li>${inline(m[2])}</li>`);
      } else if ((m = line.match(/^\s*(\d+)[.)]\s+(.*)$/))) {
        if (list !== "ol") {
          closeList();
          out.push("<ol>");
          list = "ol";
        }
        out.push(`<li>${inline(m[2])}</li>`);
      } else if ((m = line.match(/^\s*&gt;\s?(.*)$/))) {
        closeList();
        out.push(`<blockquote>${inline(m[1])}</blockquote>`);
      } else {
        closeList();
        out.push(`<p>${inline(line)}</p>`);
      }
    }
    closeList();
    return out.join("");
  }

  function closeText() {
    if (answerEl) {
      answerEl.classList.remove("cursor");
      flushAnswer();  // re-renders without the caret
    }
    answerEl = null;
    answerBuf = "";
    settleReason();
  }

  function flushAnswer() {
    if (!answerEl) return;
    answerEl.innerHTML = markdown(answerBuf);
    // The caret belongs at the end of the last line of prose, not on a line of
    // its own below the block — so it goes inside the last rendered element.
    if (answerEl.classList.contains("cursor")) {
      (answerEl.lastElementChild || answerEl).appendChild(el("span", "tick", "▮"));
    }
    answerDirty = false;
  }

  function onDelta(text) {
    clearPending();
    if (!answerEl) {
      answerEl = append(el("div", "answer cursor"));
      answerBuf = "";
    }
    answerBuf += text;
    if (!answerDirty) {
      answerDirty = true;
      requestAnimationFrame(() => {
        const pinned = nearBottom();
        flushAnswer();
        if (pinned) stream.scrollTop = stream.scrollHeight;
      });
    }
  }

  // Thinking is captured for every turn and shown as a block you can open.
  // `thinkMode` decides what it does on its own: follow along live, stay shut,
  // or stay open even after the answer arrives.
  let thinkMode = "live";
  try {
    thinkMode = localStorage.getItem("loca.thinking") || "live";
  } catch {
    /* private window: the preference just doesn't persist */
  }

  function reasonSummary(chars, seconds) {
    const size = chars > 1200 ? `${(chars / 1000).toFixed(1)}k chars` : `${chars} chars`;
    return `✻ thinking · ${size}` + (seconds ? ` · ${seconds}s` : "");
  }

  function onReason(text) {
    clearPending();
    if (!reasonEl) {
      reasonEl = append(el("details", "reason"));
      reasonEl.appendChild(el("summary", null, "✻ thinking"));
      reasonEl.appendChild(el("div", "body"));
      reasonEl._started = Date.now();
      reasonEl._chars = 0;
      reasonEl.open = thinkMode === "live" || thinkMode === "open";
    }
    const body = reasonEl.querySelector(".body");
    body.textContent += text;
    reasonEl._chars += text.length;
    reasonEl.querySelector("summary").textContent = reasonSummary(reasonEl._chars);
    body.scrollTop = body.scrollHeight;
    if (reasonEl.open && nearBottom()) stream.scrollTop = stream.scrollHeight;
  }

  function settleReason() {
    if (!reasonEl) return;
    const seconds = Math.max(1, Math.round((Date.now() - (reasonEl._started || 0)) / 1000));
    reasonEl.querySelector("summary").textContent =
      reasonSummary(reasonEl._chars || 0, seconds);
    // "live" means watch it think, then get out of the way once it answers.
    if (thinkMode !== "open") reasonEl.removeAttribute("open");
    reasonEl = null;
  }

  const ARG_ORDER = ["command", "path", "file_path", "file", "pattern", "query",
                     "url", "notebook_path", "name", "prompt", "task"];

  function argSummary(args) {
    if (!args || typeof args !== "object") return "";
    for (const key of ARG_ORDER) {
      if (args[key] != null && String(args[key]).trim()) {
        return String(args[key]).split("\n")[0].slice(0, 160);
      }
    }
    const keys = Object.keys(args);
    if (!keys.length) return "";
    return keys.map((k) => `${k}=${String(args[k]).split("\n")[0].slice(0, 40)}`).join(" ").slice(0, 160);
  }

  function onToolStart(ev) {
    clearPending();
    const row = el("details", "tool");
    row.dataset.state = "run";
    row.id = "tool-" + ev.id;
    const head = el("summary", "head");
    head.appendChild(el("span", "caret", "▸"));
    head.appendChild(el("span", "name", ev.name));
    head.appendChild(el("span", "args", argSummary(ev.args)));
    if (ev.agent) head.appendChild(el("span", "meta", "[" + ev.agent + "]"));
    head.appendChild(el("span", "meta", "running…"));
    row.appendChild(head);
    row.appendChild(el("div", "out", "…"));
    row._args = ev.args;
    toolEls.set(ev.id, row);
    closeText();
    append(row);
    addActivity(ev);
  }

  function onToolEnd(ev) {
    const row = toolEls.get(ev.id);
    if (!row) return;
    row.dataset.state = ev.failed ? "fail" : "done";
    const metas = row.querySelectorAll(".head .meta");
    const last = metas[metas.length - 1];
    if (last) last.textContent = ev.ms >= 1000 ? (ev.ms / 1000).toFixed(1) + "s" : ev.ms + "ms";
    const out = row.querySelector(".out");
    out.textContent = "";
    const argText = JSON.stringify(row._args || {}, null, 2);
    if (argText && argText !== "{}") {
      const pre = el("div");
      pre.appendChild(el("span", "k", "args "));
      pre.appendChild(document.createTextNode(argText));
      out.appendChild(pre);
    }
    const res = el("div");
    res.appendChild(el("span", "k", "result "));
    res.appendChild(document.createTextNode(ev.result || "(no output)"));
    out.appendChild(res);
    endActivity(ev);
  }

  // ── mission control ────────────────────────────────────────────────
  function addActivity(ev) {
    const row = el("div", "act");
    row.appendChild(el("span", "n", ev.name));
    row.appendChild(el("span", "ms", "···"));
    row.dataset.id = ev.id;
    row.title = "show this call in the transcript";
    row.addEventListener("click", () => {
      const target = toolEls.get(ev.id);
      if (!target) return;
      target.open = true;
      target.scrollIntoView({ block: "center", behavior: CALM ? "auto" : "smooth" });
      target.classList.add("flash");
      setTimeout(() => target.classList.remove("flash"), 1400);
    });
    const host = $("activity");
    if (activityRows.length === 0) host.textContent = "";
    host.prepend(row);
    activityRows.unshift(row);
    while (activityRows.length > 20) activityRows.pop().remove();
    $("actMore").textContent = String(activityRows.length);
  }

  function endActivity(ev) {
    const row = activityRows.find((r) => r.dataset.id === ev.id);
    if (!row) return;
    if (ev.failed) row.classList.add("fail");
    row.querySelector(".ms").textContent =
      ev.ms >= 1000 ? (ev.ms / 1000).toFixed(1) + "s" : ev.ms + "ms";
  }

  function fill(host, items, make, emptyText) {
    host.textContent = "";
    if (!items || !items.length) {
      host.appendChild(el("div", "empty", emptyText));
      return;
    }
    for (const item of items) host.appendChild(make(item));
  }

  function gaugeInto(host, pct) {
    if (host.children.length !== 20) {
      host.textContent = "";
      for (let i = 0; i < 20; i++) host.appendChild(el("i"));
    }
    const lit = Math.round((Math.max(0, Math.min(100, pct)) / 100) * 20);
    [...host.children].forEach((cell, i) => {
      cell.className = i < lit ? (pct > 90 ? "max" : pct > 70 ? "hot" : "on") : "";
    });
  }

  function setWorkspace(path) {
    const node = $("workspace");
    node.parentElement.title = (path || "") + "  (click to switch)";
    const parts = (path || "").split("/").filter(Boolean);
    node.textContent = path ? parts[parts.length - 1] : "no folder";
  }

  function renderState(s) {
    if (!s) return;
    currentState = s;
    busy = !!s.busy;
    showPending(s);
    setWorkspace(s.workspace || "");
    document.title = busy ? "✻ Loca" : "Loca";

    const current = (s.tiers || []).find((t) => t.current) || (s.tiers || [])[0];
    $("modelName").textContent = current ? current.label : "no model";
    $("modelDot").dataset.state = busy ? "busy" : current && current.warm ? "warm" : "cold";
    $("settingsLabel").textContent = `${s.plan ? "plan" : s.mode} · ${s.effort}`;
    $("modelMore").textContent = current ? current.name : "—";

    const label = s.label || s.phase || "working";
    $("sPhase").textContent = busy ? label : "idle";
    $("sElapsed").textContent = s.elapsed ? s.elapsed.toFixed(1) + "s" : "—";
    // The server's measured generation speed when it reports one: tokens over
    // the turn's wall time counts prompt reading and tool runs against it.
    $("sRate").textContent = s.gen_tps ? Math.round(s.gen_tps) + " tok/s"
      : s.tokens && s.elapsed ? Math.round(s.tokens / Math.max(s.elapsed, 0.5)) + " tok/s" : "—";
    $("sQueued").textContent = String(s.queued || 0);
    $("sReq").textContent = String((s.usage && s.usage.requests) || 0);
    $("sMsgs").textContent = String(s.messages || 0);
    $("sEffort").textContent = s.effort || "—";
    $("sMode").textContent = (s.plan ? "plan" : s.mode) || "—";
    $("live").title = busy ? "Interrupt (esc)" : "";
    $("live").textContent = busy
      ? `✻ ${label} · ${Math.round(s.elapsed || 0)}s` +
        (s.tokens ? ` · ${s.tokens} tok` : "")
      : "";

    const pct = Math.max(0, Math.min(100, s.context_pct || 0));
    $("ctxPct").textContent = pct.toFixed(0) + "%";
    $("ctxMini").textContent = pct.toFixed(0) + "%";
    $("ctxBar").style.width = pct + "%";
    $("ctxChars").textContent = (s.context_chars || 0).toLocaleString() + " chars";
    gaugeInto($("ctxGauge"), pct);

    // memory
    const mem = s.memory || {};
    if (mem.total) {
      const usedPct = (100 * (mem.used || 0)) / mem.total;
      $("memMore").textContent = `${bytes(mem.used)} / ${bytes(mem.total)}`;
      $("memTotal").textContent = bytes(mem.total);
      $("memBudget").textContent = bytes(mem.budget);
      gaugeInto($("memGauge"), usedPct);
      fill($("memServers"), mem.servers, (srv) => {
        const row = el("div", "srv");
        const st = el("span", "st", srv.state);
        st.dataset.s = srv.state;
        row.appendChild(st);
        row.appendChild(el("span", "t", srv.tier));
        row.appendChild(el("span", "sz", bytes(srv.bytes)));
        row.title =
          `${srv.tier}: ${srv.state} · pid ${srv.pid || "?"} · port ${srv.port || "?"}` +
          `\nctx ${(srv.ctx || 0).toLocaleString()} · restarts ${srv.restarts}` +
          (srv.adopted ? " · adopted" : "");
        return row;
      }, "no model server");
    } else {
      $("memMore").textContent = "—";
    }

    // agents (lanes)
    const lanes = s.lanes || [];
    const workers = lanes.filter((l) => (l.depth || 0) > 0);
    $("agentMore").textContent = workers.length ? `1 + ${workers.length}` : "1";
    fill($("lanes"), lanes, (lane) => {
      const row = el("div", "lane" + (lane.busy ? " busy" : ""));
      row.appendChild(el("span", "tag", lane.depth ? lane.tag || "sub" : "main"));
      row.appendChild(el("span", "t", (lane.tool || "—") + (lane.target ? " " + lane.target : "")));
      row.appendChild(el("span", "ms", lane.busy ? "···" : lane.calls + " calls"));
      row.title = `${lane.calls} tool calls · depth ${lane.depth || 0}`;
      return row;
    }, "just the main agent");

    fill($("tiers"), s.tiers, (t) => {
      const row = el("div", "tier" + (t.current ? " current" : ""));
      const dot = el("span", "dot");
      dot.dataset.state = t.warm ? "warm" : "cold";
      row.appendChild(dot);
      row.appendChild(el("span", "label", `${t.name} · ${t.label}`));
      row.appendChild(el("span", "badge", t.managed ? "local" : "remote"));
      row.title = `use ${t.name} by default`;
      row.addEventListener("click", () => applySettings({ tier: t.name }));
      return row;
    }, "—");

    $("todoMore").textContent = String((s.todos || []).length);
    fill($("todos"), s.todos, (t) => {
      const status = (t.status || "").toLowerCase();
      const row = el("div", "todo " + (status === "completed" || status === "done" ? "done"
        : status === "in_progress" || status === "doing" ? "doing" : ""));
      row.appendChild(el("span", "box",
        status === "completed" || status === "done" ? "☑" : status.startsWith("in") ? "▸" : "☐"));
      row.appendChild(el("span", "t", t.task || t.content || t.title || JSON.stringify(t)));
      return row;
    }, "nothing tracked");

    $("fileMore").textContent = String((s.files || []).length);
    fill($("files"), s.files, (f) => {
      const row = el("div", "file");
      row.appendChild(el("span", "p", f.path));
      row.appendChild(el("span", "n", "×" + f.hits));
      row.title = "click to attach " + f.path;
      row.addEventListener("click", () => workPrompt.insertMention(f.path));
      return row;
    }, "none yet");

    if (s.commands && s.commands.length) commands = s.commands;
  }

  // ── standing instructions (Loca's AGENTS.md layers) ────────────────
  // Two files feed every system prompt; without somewhere to edit them you have
  // to know they exist and open them elsewhere.
  const instrWrap = $("instrWrap");
  let instrLayers = {};
  let instrScope = "global";

  function renderInstructionRail() {
    const host = $("instrLayers");
    const order = ["global", "project"].filter((k) => instrLayers[k]);
    $("instrMore").textContent = order
      .filter((k) => instrLayers[k].exists).length + "/" + order.length;
    fill(host, order, (scope) => {
      const layer = instrLayers[scope];
      const row = el("div", "layer" + (layer.exists ? "" : " unset"));
      row.appendChild(el("span", "t", scope === "global" ? "global" : "this project"));
      row.appendChild(el("span", "sz", layer.exists ? (layer.bytes || 0) + " chars" : "not set"));
      row.title = layer.path;
      row.addEventListener("click", () => openInstructions(scope));
      return row;
    }, "—");
  }

  function loadInstructions() {
    return get("/instructions").then((d) => {
      instrLayers = d.layers || {};
      renderInstructionRail();
      return instrLayers;
    }).catch(() => {});
  }

  function openInstructions(scope) {
    instrScope = instrLayers[scope] ? scope : "global";
    instrWrap.hidden = false;
    paintInstructions();
    setTimeout(() => $("instrText").focus(), 40);
  }

  function paintInstructions() {
    const tabs = $("instrTabs");
    tabs.textContent = "";
    for (const scope of ["global", "project"]) {
      if (!instrLayers[scope]) continue;
      const btn = el("button", null, scope === "global" ? "Global" : "This project");
      btn.setAttribute("aria-pressed", String(scope === instrScope));
      btn.addEventListener("click", () => {
        instrScope = scope;
        paintInstructions();
      });
      tabs.appendChild(btn);
    }
    const layer = instrLayers[instrScope] || {};
    $("instrHelp").textContent = layer.help || "";
    $("instrText").value = layer.text || "";
    $("instrPath").textContent = layer.path || "";
  }

  $("instrCancel").addEventListener("click", () => (instrWrap.hidden = true));
  $("instrSave").addEventListener("click", () => {
    const text = $("instrText").value;
    post("/instructions", { scope: instrScope, text }).then((res) => {
      if (!res || res.ok === false) {
        note((res && res.error) || "could not save", "error");
        return;
      }
      instrLayers = res.layers || instrLayers;
      renderInstructionRail();
      paintInstructions();
      instrWrap.hidden = true;
      note(`saved ${res.path}`, "ok");
      if (res.warning) note(res.warning, "warn");
    });
  });

  // ── models: add, and choose which serves which tier ────────────────
  const modelsWrap = $("modelsWrap");
  let modelData = null;

  function openModels() {
    modelsWrap.hidden = false;
    loadModels();
  }

  function loadModels() {
    return get("/models").then((d) => {
      modelData = d;
      renderModels();
      return d;
    }).catch(() => {});
  }

  $("manageModels").addEventListener("click", openModels);
  $("modelsClose").addEventListener("click", () => (modelsWrap.hidden = true));

  function renderModels() {
    const d = modelData;
    if (!d) return;
    $("modelsExplain").textContent = d.explain || "";
    $("modelsDir").textContent = d.models_dir || "";
    $("ramNote").textContent = d.ram_gb ? `${d.ram_gb} GB of RAM` : "";
    $("hubLink").href = d.hub;

    fill($("modelsInstalled"), d.installed, (m) => {
      const row = el("div", "mrow" + (m.tier ? " assigned" : ""));
      row.appendChild(el("span", "n", m.name));
      row.appendChild(el("span", "sz", (m.bytes / 1e9).toFixed(1) + " GB"));
      if (m.pinned) row.appendChild(el("span", "pin", "pinned"));
      const slots = el("div", "slots");
      for (const tier of d.tiers || ["small", "large"]) {
        const btn = el("button", null, tier);
        btn.setAttribute("aria-pressed", String(m.tier === tier));
        btn.title = `use ${m.name} as the ${tier} model`;
        btn.addEventListener("click", () => {
          row.classList.add("busy");
          post("/model-assign", { tier, path: m.path }).then((res) => {
            if (res && res.ok === false) note(res.error || "could not assign", "error");
            else if (res && res.moved) {
              note(`${tier} is now ${m.name}; ${res.moved.tier} moved to ${res.moved.name}`,
                   "muted");
            }
            if (res && res.warning) note(res.warning, "warn");
            loadModels();
          });
        });
        slots.appendChild(btn);
      }
      row.appendChild(slots);
      row.appendChild(forgetButton(`delete ${m.name} from disk`, () => {
        post("/model-remove", { path: m.path }).then((res) => {
          if (res && res.ok === false) note(res.error || "could not delete", "error");
          else note(`deleted ${m.name}`, "muted");
          loadModels();
        });
      }));
      row.title = m.path;
      return row;
    }, "no .gguf files yet — add one below");

    const auto = $("modelsAuto");
    auto.textContent = "";
    if (d.auto) {
      auto.appendChild(document.createTextNode(
        "chosen automatically: smallest → small, biggest → large, each sized to your RAM"));
    } else {
      auto.appendChild(document.createTextNode("pinned by you · "));
      const reset = el("button", null, "back to automatic");
      reset.addEventListener("click", () => {
        Promise.all((d.tiers || []).map((t) => post("/model-assign", { tier: t, path: "" })))
          .then(loadModels);
      });
      auto.appendChild(reset);
    }

    fill($("modelsCurated"), d.curated, (c) => {
      const row = el("div", "mrow");
      row.appendChild(el("span", "n", `${c.name} — ${c.blurb}`));
      if (c.installed) {
        row.appendChild(el("span", "tag", "installed"));
      } else if (!c.recommended) {
        row.appendChild(el("span", "tag", `needs ${c.ram}`));
      }
      if (!c.installed) {
        const slots = el("div", "slots");
        const btn = el("button", null, c.recommended ? "download" : "download anyway");
        btn.addEventListener("click", () => startDownload(c.repo, c.file));
        slots.appendChild(btn);
        row.appendChild(slots);
      }
      row.title = c.repo;
      return row;
    }, "—");

    renderDownload(d.download);
  }

  function startDownload(repo, file) {
    post("/model-download", { repo, file }).then((res) => {
      if (res && res.ok === false) note(res.error || "could not start", "error");
      else loadModels();
    });
  }

  $("repoFind").addEventListener("click", findRepo);
  $("repoInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      findRepo();
    }
  });

  function findRepo() {
    const repo = $("repoInput").value.trim();
    if (!repo) return;
    fill($("repoFiles"), null, null, "looking…");
    post("/model-search", { repo }).then((res) => {
      if (!res || res.ok === false) {
        fill($("repoFiles"), null, null, (res && res.error) || "could not read that repo");
        return;
      }
      fill($("repoFiles"), res.files, (f) => {
        const row = el("div", "mrow");
        row.appendChild(el("span", "n", f.file));
        row.appendChild(el("span", "sz", f.bytes ? (f.bytes / 1e9).toFixed(1) + " GB" : "—"));
        const slots = el("div", "slots");
        const btn = el("button", null, "download");
        btn.addEventListener("click", () => startDownload(res.repo, f.file));
        slots.appendChild(btn);
        row.appendChild(slots);
        return row;
      }, res.error || "no .gguf files in that repo");
    });
  }

  function renderDownload(dl) {
    const line = $("dlLine");
    line.textContent = "";
    if (!dl || !dl.repo || dl.state === "done") {
      line.textContent = "nothing downloading";
      return;
    }
    if (dl.state === "failed") {
      line.textContent = "download failed: " + (dl.error || "");
      return;
    }
    const pct = dl.total ? Math.min(100, (100 * dl.done) / dl.total) : 0;
    line.appendChild(document.createTextNode(
      `${dl.file || dl.repo} · ${(dl.done / 1e9).toFixed(1)}` +
      (dl.total ? ` / ${(dl.total / 1e9).toFixed(1)} GB ` : " GB ")
    ));
    if (dl.total) {
      const bar = el("span", "dlbar");
      const fillEl = el("span");
      fillEl.style.width = pct + "%";
      bar.appendChild(fillEl);
      line.appendChild(bar);
    }
  }

  $("ctxDetail").addEventListener("click", () => post("/message", { text: "/context" }));
  $("memDetail").addEventListener("click", () => post("/message", { text: "/doctor" }));

  // ── settings sheet ─────────────────────────────────────────────────
  const settingsWrap = $("settingsWrap");

  function openSettings() {
    draft = null;  // start from whatever is in force right now
    settingsWrap.hidden = false;
    renderSettings();
  }
  function closeSettings() {
    settingsWrap.hidden = true;
  }

  $("settingsBtn").addEventListener("click", () =>
    settingsWrap.hidden ? openSettings() : closeSettings());
  $("modelChip").addEventListener("click", () => openSettings());
  $("settingsClose").addEventListener("click", closeSettings);
  settingsWrap.addEventListener("click", (e) => {
    if (e.target === settingsWrap) closeSettings();
  });

  function field(label, options, active, onPick, hint) {
    const wrap = el("div", "field");
    wrap.appendChild(el("label", null, label));
    const group = el("div", "seg-group");
    for (const opt of options) {
      const btn = el("button", null, opt.label);
      btn.setAttribute("aria-pressed", String(opt.value === active));
      btn.addEventListener("click", () => onPick(opt.value));
      group.appendChild(btn);
    }
    wrap.appendChild(group);
    if (hint) wrap.appendChild(el("div", "hintline", hint));
    return wrap;
  }

  const MODE_HINT = {
    ask: "approve every command and write",
    allowlist: "only unknown actions ask",
    auto: "never ask — use with care",
    plan: "read-only: it plans, changes nothing",
  };

  // What the controls currently reflect: the live session when there is one,
  // otherwise what the next session will start with.
  function settingsNow() {
    const live = currentState && mode === "work";
    const s = live ? currentState : (homeData && homeData.settings) || {};
    return {
      mode: live ? (s.plan ? "plan" : s.mode) : s.mode,
      effort: s.effort,
      tier: s.tier,
      routing: s.routing,
      tiers: s.tiers || [],
      options: (live ? currentState.options : homeData && homeData.options) || {},
      live: !!live,
    };
  }

  // The sheet stages changes and applies them on one button, so a half-made
  // decision never reaches the agent.
  let draft = null;

  function renderSettings() {
    const body = $("settingsBody");
    body.textContent = "";
    const now = settingsNow();
    if (!now.options.mode) return;
    if (!draft) draft = { mode: now.mode, effort: now.effort, tier: now.tier, routing: now.routing };

    body.appendChild(field("Permission mode",
      [...now.options.mode, "plan"].map((m) => ({ value: m, label: m })),
      draft.mode, (v) => { draft.mode = v; renderSettings(); },
      MODE_HINT[draft.mode] || ""));
    body.appendChild(field("Thinking",
      [{ value: "live", label: "follow live" },
       { value: "open", label: "always open" },
       { value: "closed", label: "collapsed" }],
      thinkMode,
      (v) => {
        thinkMode = v;
        try {
          localStorage.setItem("loca.thinking", v);
        } catch {
          /* ignore */
        }
        renderSettings();
      },
      "the model's reasoning is always captured — this is just how it opens"));
    body.appendChild(field("Effort",
      (now.options.effort || []).map((e) => ({ value: e, label: e })),
      draft.effort, (v) => { draft.effort = v; renderSettings(); },
      "higher effort thinks longer and allows more steps"));

    if (now.tiers.length > 1) {
      body.appendChild(field("Default model",
        now.tiers.map((t) => ({ value: t.name, label: t.name })),
        draft.tier, (v) => { draft.tier = v; renderSettings(); },
        (now.tiers.find((t) => t.name === draft.tier) || {}).label || ""));
      body.appendChild(field("Routing",
        (now.options.routing || []).map((r) => ({ value: r, label: r })),
        draft.routing, (v) => { draft.routing = v; renderSettings(); },
        "auto picks a tier per message"));
    }

    const changed = ["mode", "effort", "tier", "routing"].some((k) => draft[k] && draft[k] !== now[k]);
    const apply = $("settingsApply");
    apply.disabled = !changed;
    apply.textContent = changed ? "apply" : "no changes";
    $("settingsFoot").textContent = now.live
      ? "applies to this session and to new ones"
      : "applies to the session you open next";
  }

  // Launched from the Dock there is no terminal to Ctrl-C, so quitting has to
  // be in here. Two clicks, like the other destructive controls.
  $("quitBtn").addEventListener("click", (e) => {
    const btn = e.currentTarget;
    if (btn.dataset.armed !== "1") {
      btn.dataset.armed = "1";
      btn.textContent = "really quit?";
      setTimeout(() => {
        btn.dataset.armed = "0";
        btn.textContent = "quit Loca";
      }, 4000);
      return;
    }
    post("/shutdown", {});
    closeSettings();
    resetStream();
    note("Loca has stopped. Close this tab, or launch it again to come back.", "warn");
    if (source) source.close();
  });

  $("settingsApply").addEventListener("click", () => {
    if (!draft) return;
    applySettings(draft).then(() => closeSettings());
  });

  function applySettings(changes) {
    return post("/apply", { changes }).then((res) => {
      if (!res || res.ok === false) {
        if (res && res.error) note(res.error, "error");
        return res;
      }
      if (res.home) homeData = Object.assign(homeData || {}, res.home);
      if (res.state) renderState(res.state);
      else renderIdleRail();
      renderHomeSettings(homeData || {});
      draft = null;
      if (!settingsWrap.hidden) renderSettings();
      return res;
    });
  }

  function cycleSetting(which) {
    const now = settingsNow();
    const list = which === "mode" ? [...(now.options.mode || []), "plan"]
                                  : now.options.effort || [];
    if (!list.length) return;
    const next = list[(list.indexOf(now[which]) + 1) % list.length];
    applySettings({ [which]: next });
  }

  document.querySelectorAll("[data-cycle]").forEach((btn) => {
    btn.addEventListener("click", () => cycleSetting(btn.dataset.cycle));
  });

  // The live status doubles as the stop control for a pointer; Esc is the key.
  $("live").addEventListener("click", () => {
    if (busy && mode === "work") post("/interrupt");
  });

  // ── folder / file picker ───────────────────────────────────────────
  // One dialog, two jobs: choosing a folder to open, and finding a file to
  // attach. The browser cannot hand back a real path from a file input, so
  // the listing comes from the server either way.
  const pickWrap = $("pickWrap");
  let pickAt = "";
  let pickMode = "folder";
  let pickChoice = null; // what was clicked: {path, dir}

  function openPicker(startAt, mode) {
    pickMode = mode || "folder";
    const attaching = pickMode === "file";
    $("pickTitle").textContent = attaching ? "Attach a file" : "Choose a folder";
    $("pickOpen").textContent = attaching ? "attach" : "open this folder";
    $("pickHint").textContent = attaching
      ? "double-click a file to attach it · double-click a folder to enter it"
      : "double-click to enter a folder";
    pickWrap.hidden = false;
    loadDir(startAt || (homeData && homeData.home) || "");
    setTimeout(() => $("pickPath").focus(), 40);
  }
  function closePicker() {
    pickWrap.hidden = true;
  }

  function attachFromPicker(path) {
    closePicker();
    workPrompt.insertMention(path);
  }

  async function loadDir(path) {
    let data;
    try {
      const query = "?path=" + encodeURIComponent(path || "") +
                    (pickMode === "file" ? "&files=1" : "");
      data = await get("/browse" + query);
    } catch {
      return;
    }
    pickAt = data.path;
    pickChoice = null;
    $("pickPath").value = data.path;
    $("pickUp").disabled = !data.parent;

    const roots = $("pickRoots");
    roots.textContent = "";
    for (const root of (homeData && homeData.roots) || []) {
      const btn = el("button", "ghost", root.name);
      btn.addEventListener("click", () => loadDir(root.path));
      roots.appendChild(btn);
    }

    const dirs = $("pickDirs");
    dirs.textContent = "";
    const files = data.files || [];
    if (data.error) dirs.appendChild(el("div", "empty", data.error));
    else if (!data.dirs.length && !files.length) {
      dirs.appendChild(el("div", "empty",
        pickMode === "file" ? "nothing here" : "no sub-folders — open this one"));
    }
    const choose = (row, choice) => {
      $("pickPath").value = choice.path;
      pickChoice = choice;
      [...dirs.children].forEach((n) => n.removeAttribute("aria-selected"));
      row.setAttribute("aria-selected", "true");
    };
    for (const dir of data.dirs) {
      const row = el("div", "d" + (dir.git ? " repo" : ""));
      row.appendChild(el("span", "ico", dir.git ? "◆" : "▸"));
      row.appendChild(el("span", null, dir.name));
      if (dir.git) row.appendChild(el("span", "tag", "git"));
      row.addEventListener("dblclick", () => loadDir(dir.path));
      row.addEventListener("click", () => choose(row, { path: dir.path, dir: true }));
      dirs.appendChild(row);
    }
    for (const file of files) {
      const row = el("div", "d f");
      row.appendChild(el("span", "ico", file.kind === "image" ? "▣" : "▤"));
      row.appendChild(el("span", null, file.name));
      row.appendChild(el("span", "tag", fileSize(file.size)));
      row.addEventListener("dblclick", () => attachFromPicker(file.path));
      row.addEventListener("click", () => choose(row, { path: file.path, dir: false }));
      dirs.appendChild(row);
    }
  }

  $("pickUp").addEventListener("click", () => {
    const parts = pickAt.split("/").filter(Boolean);
    parts.pop();
    loadDir("/" + parts.join("/"));
  });
  $("pickCancel").addEventListener("click", closePicker);
  $("pickOpen").addEventListener("click", () => {
    const path = $("pickPath").value.trim();
    if (pickMode === "file") {
      // A folder chosen here is somewhere to look, not something to attach.
      if (!pickChoice || pickChoice.dir) {
        if (path) loadDir(path);
        return;
      }
      attachFromPicker(path);
      return;
    }
    closePicker();
    if (path) openWorkspace({ path });
  });
  $("pickPath").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      loadDir($("pickPath").value.trim());
    }
  });

  // ── events ─────────────────────────────────────────────────────────
  function handle(ev) {
    switch (ev.kind) {
      case "home":
        loadInstructions();
        homeData = ev.home;
        renderWelcome(ev.home);
        renderSidebar(ev.home.projects, "");
        currentState = null;
        renderIdleRail();
        setMode("home");
        break;
      case "opening": {
        resetStream();
        stopGreeting(true);
        const box = el("div", "line accent");
        box.appendChild(document.createTextNode(
          ev.scratch ? "starting a chat in the scratch space " : `opening ${ev.workspace} `
        ));
        const spin = el("span", "spin");
        spin.appendChild(el("i"));
        spin.appendChild(el("i"));
        spin.appendChild(el("i"));
        box.appendChild(spin);
        openingLine = box;
        append(box);
        setMode("opening");
        break;
      }
      case "opened":
        settleOpening("ready");
        loadInstructions();
        renderState(ev.state);
        renderSidebar((homeData && homeData.projects) || [], ev.state.workspace);
        refreshProjects();
        setMode("work");
        break;
      case "open_failed":
        settleOpening("failed");
        homeData = ev.home;
        renderWelcome(ev.home);
        renderSidebar(ev.home.projects, "");
        setMode("home");
        note(ev.error || "Could not open that folder.", "error");
        break;
      case "user": {
        closeText();
        const node = el("div", "user" + (ev.queued ? " queued" : "") +
                                        (ev.steered ? " steered" : ""));
        node.appendChild(el("span", "mark", "›"));
        node.appendChild(userText(ev.text));
        append(node);
        break;
      }
      case "delta": onDelta(ev.text); break;
      case "reason": onReason(ev.text); break;
      case "break": closeText(); break;
      case "line": closeText(); note(ev.text, ev.tone); break;
      case "tool_start": onToolStart(ev); break;
      case "tool_end": onToolEnd(ev); break;
      case "prompt": showPrompt(ev); break;
      case "prompt_done": dismissPrompt(ev.id); break;
      case "turn_begin": closeText(); break;
      case "turn_end":
        clearPending();
        closeText();
        renderState(ev.state);
        refreshProjects();
        break;
      case "transcript":
        renderTranscript(ev.rows, ev.label, ev.path, ev.detail, ev.unanswered);
        break;
      case "cleared":
        // A new chat: the old transcript belongs to a conversation that is now
        // closed (and kept in the sidebar), so the view starts over.
        closeText();
        renderTranscript([], ev.label, "", "", false);
        renderState(ev.state);
        renderSidebar((homeData && homeData.projects) || [], ev.state.workspace);
        refreshProjects();
        setMode("work");
        break;
      case "state": {
        const was = currentState && currentState.live_path;
        renderState(ev.state);
        if (ev.state && ev.state.live_path !== was) {
          renderSidebar((homeData && homeData.projects) || [], ev.state.workspace);
        }
        break;
      }
      case "ready": renderState(ev.state); banner(ev); break;
      case "model_progress":
        if (modelData) {
          modelData.download = ev;
          if (!modelsWrap.hidden) renderDownload(ev);
        }
        break;
      case "models_changed":
        if (!modelsWrap.hidden) loadModels();
        break;
      case "bell": flashTitle(); break;
      case "open_instructions":
        // Replayed on every reconnect: only a request made just now opens it.
        if (Date.now() / 1000 - (ev.t || 0) < 10) {
          loadInstructions().then(() => openInstructions(ev.scope));
        }
        break;
      default: break;
    }
  }

  // A resumed conversation is not in the event log — it is in the agent's
  // message list — so the server hands it over as rows and they are drawn once.
  // The opening line owns an animated spinner; it has to be retired when the
  // workspace is actually open, or it spins for the rest of the session.
  let openingLine = null;

  function settleOpening(word) {
    if (!openingLine) return;
    const spin = openingLine.querySelector(".spin");
    if (spin) spin.replaceWith(el("span", null, "— " + word));
    openingLine.classList.toggle("error", word === "failed");
    openingLine = null;
  }

  function renderTranscript(rows, label, path, detail, unanswered) {
    resetStream();
    for (const row of rows || []) {
      if (row.kind === "user") {
        const node = el("div", "user");
        node.appendChild(el("span", "mark", "›"));
        node.appendChild(userText(row.text));
        append(node, false);
      } else if (row.kind === "answer") {
        const node = el("div", "answer");
        node.innerHTML = markdown(row.text);
        append(node, false);
      } else if (row.kind === "tool") {
        const tool = el("details", "tool");
        tool.dataset.state = "done";
        const head = el("summary", "head");
        head.appendChild(el("span", "caret", "▸"));
        head.appendChild(el("span", "name", row.name));
        head.appendChild(el("span", "args", argSummary(row.args)));
        tool.appendChild(head);
        const out = el("div", "out");
        const argText = JSON.stringify(row.args || {}, null, 2);
        if (argText && argText !== "{}") {
          const pre = el("div");
          pre.appendChild(el("span", "k", "args "));
          pre.appendChild(document.createTextNode(argText));
          out.appendChild(pre);
        }
        const res = el("div");
        res.appendChild(el("span", "k", "result "));
        res.appendChild(document.createTextNode(row.result || "(no output)"));
        out.appendChild(res);
        tool.appendChild(out);
        append(tool, false);
      }
    }
    if (unanswered) {
      note("(this conversation ended before Loca answered — send a message to carry on)",
           "warn");
    }
    if (label) {
      // The file name is bookkeeping, not something to read every time — kept
      // one click away for when you do want to go and find the file.
      const line = el("div", "line muted reveal");
      line.appendChild(el("span", null, label));
      if (path) {
        const more = el("span", "id", "  · id");
        line.appendChild(more);
        line.title = detail || path;
        line.addEventListener("click", () => {
          more.textContent = more.dataset.open === "1" ? "  · id" : "  · " + path;
          more.dataset.open = more.dataset.open === "1" ? "0" : "1";
        });
      }
      append(line, false);
    }
    stream.scrollTop = stream.scrollHeight;
  }

  function renderIdleRail() {
    for (const [id, text] of [["sPhase", "idle"], ["sElapsed", "—"], ["sRate", "—"],
                              ["sQueued", "0"], ["live", ""]]) {
      $(id).textContent = text;
    }
    $("workspace").textContent = "no folder";
    $("modelName").textContent = (homeData && homeData.settings &&
      (homeData.settings.tiers.find((t) => t.name === homeData.settings.tier) || {}).label) || "—";
    $("modelDot").dataset.state = "cold";
    $("settingsLabel").textContent = homeData && homeData.settings
      ? `${homeData.settings.mode} · ${homeData.settings.effort}` : "—";
    $("sMode").textContent = (homeData && homeData.settings && homeData.settings.mode) || "—";
    $("sEffort").textContent = (homeData && homeData.settings && homeData.settings.effort) || "—";
    fill($("lanes"), null, null, "no session yet");
    const mem = (homeData && homeData.memory) || {};
    if (mem.total) {
      $("memMore").textContent = bytes(mem.total) + " machine";
      $("memTotal").textContent = bytes(mem.total);
      $("memBudget").textContent = bytes(mem.budget);
      gaugeInto($("memGauge"), 0);
      fill($("memServers"), null, null, "no model server yet");
    }
    fill($("tiers"), (homeData && homeData.settings && homeData.settings.tiers) || null, (t) => {
      const row = el("div", "tier");
      const dot = el("span", "dot");
      dot.dataset.state = "cold";
      row.appendChild(dot);
      row.appendChild(el("span", "label", `${t.name} · ${t.label}`));
      return row;
    }, "—");
  }

  function refreshProjects() {
    get("/home").then((home) => {
      homeData = Object.assign(homeData || {}, home);
      renderSidebar(home.projects, currentState ? currentState.workspace : "");
    }).catch(() => {});
  }

  function banner(ev) {
    // Say what the model is actually doing. Announcing a load that is not
    // happening — the usual case, since a warm server gets adopted — made the
    // app look slow when it was instant.
    const state = ev.state || {};
    const tier = state.tier || "";
    const label = ((state.tiers || []).find((t) => t.name === tier) || {}).label || tier;
    const warm = (ev.warm || []).includes(tier);
    const loading = (ev.preloaded || []).includes(tier);
    const status = warm ? "ready" : loading ? "loading — first message waits for it"
                                            : "starts on first use";
    const box = el("div", "line panel");
    box.textContent =
      "LOCA — local agent\n" +
      "workspace: " + (state.workspace || "") + "\n" +
      `model: ${label}${tier && label !== tier ? ` (${tier})` : ""} — ${status}\n` +
      "Type a request, or / for commands.";
    append(box);
  }

  let titleTimer = null;
  function flashTitle() {
    document.title = "◆ Loca — done";
    clearTimeout(titleTimer);
    titleTimer = setTimeout(() => (document.title = busy ? "✻ Loca" : "Loca"), 4000);
  }

  // ── SSE ────────────────────────────────────────────────────────────
  let lastSeq = 0;
  let source = null;

  function connect() {
    if (source) source.close();
    source = new EventSource(`/events?since=${lastSeq}&token=${encodeURIComponent(TOKEN)}`);
    source.onmessage = (msg) => {
      let ev;
      try {
        ev = JSON.parse(msg.data);
      } catch {
        return;
      }
      if (ev.seq <= lastSeq) return;
      lastSeq = ev.seq;
      handle(ev);
    };
    source.onerror = () => {
      source.close();
      setTimeout(connect, 1200);
    };
  }

  // ── prompts (permission asks, menus) ───────────────────────────────
  const modalWrap = $("modalWrap");
  let activePrompt = null;
  let selected = 0;

  function showPrompt(ev) {
    activePrompt = ev;
    selected = ev.default || 0;
    $("modalTitle").textContent = ev.form === "text" ? "Loca is asking" : "Approval needed";
    $("modalCtx").textContent = [ev.context, ev.title].filter(Boolean).join("\n\n");
    const opts = $("modalOpts");
    opts.textContent = "";
    if (ev.form === "text") {
      const input = el("input");
      input.type = "text";
      input.value = ev.default || "";
      input.id = "modalInput";
      const wrap = el("div", "opt");
      wrap.style.display = "block";
      wrap.appendChild(input);
      opts.appendChild(wrap);
      $("modalFoot").textContent = "↵ send · esc cancel";
    } else {
      (ev.options || []).forEach((label, i) => {
        const row = el("div", "opt");
        row.setAttribute("role", "option");
        row.appendChild(el("span", "idx", String(i + 1)));
        row.appendChild(el("span", null, label));
        row.addEventListener("click", () => answer(i));
        row.addEventListener("mousemove", () => {
          selected = i;
          paint();
        });
        opts.appendChild(row);
      });
      $("modalFoot").textContent = "↑↓ or 1-9 to choose · ↵ confirm · esc cancel";
    }
    modalWrap.hidden = false;
    paint();
    const input = $("modalInput");
    if (input) input.focus();
  }

  function paint() {
    if (!activePrompt || activePrompt.form === "text") return;
    [...$("modalOpts").children].forEach((row, i) =>
      row.setAttribute("aria-selected", String(i === selected))
    );
  }

  function answer(value) {
    if (!activePrompt) return;
    const id = activePrompt.id;
    activePrompt = null;
    modalWrap.hidden = true;
    post("/prompt", { id, value });
    $("input").focus();
  }

  function dismissPrompt(id) {
    if (activePrompt && activePrompt.id === id) {
      activePrompt = null;
      modalWrap.hidden = true;
    }
  }

  document.addEventListener("keydown", (e) => {
    if (!activePrompt) return;
    if (e.key === "Escape") {
      e.preventDefault();
      answer(null);
    } else if (activePrompt.form === "text") {
      if (e.key === "Enter") {
        e.preventDefault();
        answer($("modalInput").value);
      }
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const n = (activePrompt.options || []).length;
      selected = (selected + (e.key === "ArrowDown" ? 1 : n - 1)) % n;
      paint();
    } else if (e.key === "Enter") {
      e.preventDefault();
      answer(selected);
    } else if (/^[1-9]$/.test(e.key)) {
      const i = Number(e.key) - 1;
      if (i < (activePrompt.options || []).length) {
        e.preventDefault();
        answer(i);
      }
    }
  }, true);

  // ── the prompt ─────────────────────────────────────────────────────
  // Kept across reloads, as the terminal keeps ~/.loca/history.
  const HISTORY_MAX = 200;
  const history = (() => {
    try {
      const saved = JSON.parse(localStorage.getItem("loca.history") || "[]");
      return Array.isArray(saved) ? saved.filter((x) => typeof x === "string") : [];
    } catch {
      return [];
    }
  })();
  let historyIndex = history.length;

  function remember(text) {
    if (history[history.length - 1] !== text) history.push(text);
    if (history.length > HISTORY_MAX) history.splice(0, history.length - HISTORY_MAX);
    historyIndex = history.length;
    try {
      localStorage.setItem("loca.history", JSON.stringify(history));
    } catch {
      /* private window: history just lasts for this page */
    }
  }

  function attachPrompt({ input, palette, onSubmit, maxHeight, onType, attachRow }) {
    // Palette rows: `label`/`desc` to draw, `apply()` to take — it returns true
    // to keep completing, as picking a folder does — and `exact` when what is
    // typed already is this item, so Enter sends instead of completing.
    let items = [];
    let index = 0;
    let fileReq = 0;
    let fileTimer = null;

    function grow() {
      // A hidden textarea reports scrollHeight 0, so sizing it while its view is
      // still display:none collapses the box and leaves the placeholder clipped.
      if (!input.offsetParent) return;
      input.style.height = "auto";
      input.style.height = Math.min(input.scrollHeight, maxHeight || 176) + "px";
    }

    function close() {
      palette.hidden = true;
      items = [];
    }

    function paintMenu() {
      [...palette.children].forEach((row, i) =>
        row.setAttribute("aria-selected", String(i === index))
      );
      const active = palette.children[index];
      if (active) active.scrollIntoView({ block: "nearest" });
    }

    function paintItems() {
      palette.textContent = "";
      items.forEach((item, i) => {
        const row = el("div", "opt" + (item.cls ? " " + item.cls : ""));
        row.setAttribute("role", "option");
        row.appendChild(el("span", "cmd", item.label));
        row.appendChild(el("span", "desc", item.desc || ""));
        row.addEventListener("mousedown", (e) => {
          e.preventDefault();
          accept(i);
        });
        palette.appendChild(row);
      });
      index = Math.min(index, items.length - 1);
      paintMenu();
      palette.hidden = false;
    }

    // The @token the caret is in: from an `@` after whitespace up to the
    // caret. A quoted path may hold spaces, so an open quote runs to the caret.
    function mentionAtCaret() {
      const head = input.value.slice(0, input.selectionStart);
      const m = /(^|\s)@("[^"\n]*|[^\s"]*)$/.exec(head);
      if (!m) return null;
      const raw = m[2];
      return {
        start: head.length - raw.length - 1,
        end: head.length,
        query: raw.startsWith('"') ? raw.slice(1) : raw,
      };
    }

    function update() {
      const slash = /^\/([\w-]*)$/.exec(input.value);
      if (slash) {
        const q = slash[1].toLowerCase();
        const hits = commands
          .filter((c) => c.name.slice(1).toLowerCase().startsWith(q))
          .slice(0, 40);
        if (!hits.length) {
          close();
          return;
        }
        items = hits.map((c) => ({
          label: c.name + (c.arg ? " " + c.arg : ""),
          desc: c.desc || "",
          exact: input.value.trim() === c.name,
          apply: () => {
            input.value = c.name + " ";
            return false;
          },
        }));
        paintItems();
        return;
      }
      const at = mentionAtCaret();
      if (at) {
        requestFiles(at);
        return;
      }
      close();
    }

    // Files come from the server (the page cannot see the disk), a beat after
    // the last keystroke; a reply for a query the caret has since left is
    // dropped rather than shown.
    function requestFiles(at) {
      const seq = ++fileReq;
      clearTimeout(fileTimer);
      fileTimer = setTimeout(() => {
        get("/files?q=" + encodeURIComponent(at.query)).then((data) => {
          if (seq !== fileReq) return;
          const now = mentionAtCaret();
          if (!now || now.query !== at.query) return;
          const found = (data && data.items) || [];
          if (!found.length) {
            close();
            return;
          }
          items = found.map((f) => ({
            label: mentionToken(f.dir ? f.path + "/" : f.path),
            desc: f.dir ? "folder"
                        : (f.kind === "image" ? "image · " : "") + fileSize(f.size),
            cls: f.dir ? "dir" : f.kind === "image" ? "img" : "file",
            exact: !f.dir && f.path === at.query,
            apply: () => {
              splice(now.start, now.end,
                     f.dir ? mentionToken(f.path + "/") : mentionToken(f.path) + " ");
              return f.dir; // keep completing inside the folder
            },
          }));
          paintItems();
        }).catch(close);
      }, 60);
    }

    function splice(start, end, text) {
      const v = input.value;
      input.value = v.slice(0, start) + text + v.slice(end);
      const caret = start + text.length;
      input.setSelectionRange(caret, caret);
    }

    function accept(i) {
      const item = items[i != null ? i : index];
      if (!item) return;
      const more = item.apply();
      grow();
      input.focus();
      renderAttachments();
      if (more) {
        index = 0;
        update();
      } else {
        close();
      }
    }

    // Put a file into the message at the caret — from the picker or the rail.
    function insertMention(path) {
      const v = input.value;
      const caret = input.selectionStart != null ? input.selectionStart : v.length;
      const before = v.slice(0, caret);
      const after = v.slice(caret);
      const lead = before && !/\s$/.test(before) ? " " : "";
      const tail = after && !/^\s/.test(after) ? " " : after ? "" : " ";
      splice(caret, caret, lead + mentionToken(path) + tail);
      close();
      grow();
      input.focus();
      renderAttachments();
    }

    // One chip per file the message mentions, read back out of the text so a
    // typed @path and a picked one look the same. ✕ takes the mention out.
    function renderAttachments() {
      if (!attachRow) return;
      const found = mentionsIn(input.value);
      attachRow.textContent = "";
      attachRow.hidden = !found.length;
      for (const m of found) {
        const chip = el("span", "chip att");
        const name = m.token.replace(/\/$/, "").split("/").pop() || m.token;
        chip.appendChild(el("span", "ico", isImagePath(m.token) ? "▣" : "▤"));
        chip.appendChild(el("span", null, name));
        chip.title = m.token;
        const rm = el("button", "rm", "✕");
        rm.type = "button";
        rm.title = "remove";
        rm.addEventListener("click", () => {
          const v = input.value;
          let end = m.end;
          if (v[end] === " ") end += 1;
          input.value = v.slice(0, m.start) + v.slice(end);
          grow();
          renderAttachments();
          input.focus();
        });
        chip.appendChild(rm);
        attachRow.appendChild(chip);
      }
    }

    function take() {
      // Lift the text out of the box for sending, leaving it empty.
      const text = input.value.trim();
      if (!text) return "";
      remember(text);
      input.value = "";
      close();
      grow();
      renderAttachments();
      return text;
    }

    function submit() {
      const text = take();
      if (text) onSubmit(text);
    }

    input.addEventListener("input", () => {
      grow();
      index = 0;
      update();
      renderAttachments();
      if (onType) onType();
    });

    input.addEventListener("keydown", (e) => {
      if (!palette.hidden && items.length) {
        if (e.key === "ArrowDown" || (e.key === "Tab" && !e.shiftKey)) {
          e.preventDefault();
          index = (index + 1) % items.length;
          paintMenu();
          return;
        }
        if (e.key === "ArrowUp" || (e.key === "Tab" && e.shiftKey)) {
          e.preventDefault();
          index = (index + items.length - 1) % items.length;
          paintMenu();
          return;
        }
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          // A command or path typed in full and entered should send. Only
          // completing something still partial needs the extra keystroke.
          if ((items[index] || {}).exact) submit();
          else accept();
          return;
        }
        if (e.key === "Escape") {
          e.preventDefault();
          close();
          return;
        }
      }
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submit();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
        // Enter queues for after the turn; ⌘/ctrl-S hands it to the turn that
        // is running, so it can be redirected rather than restarted.
        e.preventDefault();
        const text = take();
        if (text) post(mode === "work" ? "/steer" : "/message", { text });
        return;
      }
      if (e.key === "Escape" && mode === "work") {
        e.preventDefault();
        post("/interrupt");
        return;
      }
      if (e.key === "Tab" && e.shiftKey && mode === "work") {
        e.preventDefault(); // as in the terminal: shift+tab cycles the mode
        cycleSetting("mode");
        return;
      }
      if (e.key === "ArrowUp" && input.selectionStart === 0 && history.length) {
        e.preventDefault();
        historyIndex = Math.max(0, historyIndex - 1);
        input.value = history[historyIndex] || "";
        grow();
        renderAttachments();
        return;
      }
      if (e.key === "ArrowDown" && input.selectionStart === input.value.length && history.length) {
        if (historyIndex < history.length - 1) {
          e.preventDefault();
          historyIndex += 1;
          input.value = history[historyIndex] || "";
          grow();
          renderAttachments();
        }
      }
    });

    return { grow, submit, insertMention };
  }

  const workPrompt = attachPrompt({
    input: $("input"),
    palette: $("palette"),
    attachRow: $("attachRow"),
    onType: () => stopGreeting(true),
    // With no workspace open there is nowhere to run a message yet, so sending
    // opens the scratch space and hands the text straight to it — the first
    // thing typed is never lost, and a slash command works just the same.
    onSubmit: (text) =>
      mode === "work"
        ? post("/message", { text })
        : openWorkspace({ scratch: true, message: text }),
  });

  // ── chrome ─────────────────────────────────────────────────────────
  function panel(which, on) {
    app.dataset[which] = on ? "on" : "off";
    try {
      localStorage.setItem("loca." + which, on ? "on" : "off");
    } catch {
      /* private window: the panel state just doesn't persist */
    }
  }

  $("railBtn").addEventListener("click", () => panel("rail", app.dataset.rail !== "on"));
  $("sideBtn").addEventListener("click", () => panel("side", app.dataset.side !== "on"));

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!modelsWrap.hidden) {
        modelsWrap.hidden = true;
        return;
      }
      if (!instrWrap.hidden) {
        instrWrap.hidden = true;
        return;
      }
      if (!pickWrap.hidden) {
        closePicker();
        return;
      }
      if (!settingsWrap.hidden) {
        closeSettings();
        return;
      }
      // Interrupting must not depend on where focus happens to be (the input
      // handles its own Esc, and a modal prompt claims it first).
      if (!e.defaultPrevented && !activePrompt && busy && mode === "work") {
        e.preventDefault();
        post("/interrupt");
        return;
      }
    }
    if (!(e.metaKey || e.ctrlKey)) return;
    const key = e.key.toLowerCase();
    if (key === "j") {
      e.preventDefault();
      panel("rail", app.dataset.rail !== "on");
    } else if (key === "b") {
      e.preventDefault();
      panel("side", app.dataset.side !== "on");
    } else if (key === "k") {
      e.preventDefault();
      $("input").focus();
    } else if (key === "o") {
      e.preventDefault();
      openPicker(pickerStart());
    } else if (key === "l") {
      e.preventDefault();
      resetStream();
      note("(view cleared — the conversation itself is untouched; /clear resets that)", "muted");
    } else if (key === ",") {
      e.preventDefault();
      openSettings();
    }
  });

  for (const which of ["rail", "side"]) {
    try {
      if (localStorage.getItem("loca." + which) === "off") panel(which, false);
    } catch {
      /* ignore */
    }
  }

  // ── boot ───────────────────────────────────────────────────────────
  function applySnapshot(d) {
    if (!d) return;
    if (d.view === "work") {
      renderState(d.state);
      setMode("work");
      refreshProjects();
    } else if (d.view === "opening") {
      note("opening " + (d.opening || "") + " …", "accent");
      setMode("opening");
      refreshProjects();
    } else {
      homeData = d.home;
      renderWelcome(d.home);
      renderSidebar(d.home.projects, "");
      renderIdleRail();
      setMode("home");
      if (d.error) note(d.error, "error");
    }
  }

  connect();
  loadInstructions();
  get("/state").then(applySnapshot).catch(() => setMode("home"));
  // With no model installed yet (a fresh install of the Mac app), open straight
  // onto the model catalog rather than leaving "no model" to be puzzled over.
  loadModels().then((d) => {
    if (d && !(d.installed || []).length) openModels();
  });
})();
