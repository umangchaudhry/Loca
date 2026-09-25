# Loca web UI

A browser front end for the same agent the CLI runs. It lives entirely in this
folder: `localagent` has no idea it exists, imports nothing from here, and
deleting `webui/` leaves the CLI untouched.

```bash
./webui/loca-ui                      # open the browser on the home screen
./webui/loca-ui --workspace ~/code/x # skip the home screen, open straight into a folder
./webui/loca-ui --port 9000          # pick a port (busy → it picks a free one)
./webui/loca-ui --no-browser         # just print the URL
```

Or, from the repo root: `python -m webui`.

## As a Mac app

The release installer ships a real, self-contained Loca.app — see
[`packaging/README.md`](../packaging/README.md). What follows is the dev
launcher, for running this checkout from the Dock.

```bash
./webui/mac/install.sh              # → ~/Applications/Loca.app
./webui/mac/install.sh /Applications
```

Double-click it, or keep it in the Dock. The bundle is a launcher pointing at
this checkout, not a copy, so pulling new code updates the app.

It starts the server detached and exits immediately — that is what makes a second
double-click work, since macOS will not run the script again while it thinks the
app is still running. A second launch finds the running server (through the URL
it writes to `~/.loca/run/webui.url`) and just opens the browser rather than
starting another one. Output goes to `~/.loca/logs/webui.log`.

Launched from the Dock there is no terminal to Ctrl-C, so the window is the
process: **closing the last tab stops the server** a few seconds later, models
and all, and the next double-click starts a fresh one. A reload reconnects well
inside that window, so it costs nothing. **⚙ settings → quit Loca** does the
same immediately, and so does `kill <pid>` (SIGTERM). Run with `--linger` to
keep the server up with no browser on it (handy from a terminal, where the
printed URL is right there to reopen).

The icon is generated at install time by `webui/mac/make_icon.py`, which writes
the PNGs and hands them to `iconutil`. Pillow would do it in three lines and is
exactly the kind of dependency this project does not take.

No new dependencies. The server is `http.server` from the standard library, the
page is three static files, and there is no build step and nothing loaded from a
CDN — it works with the network off, which is the point of the project.

## What you get

One window, always: **projects** on the left, the **transcript** in the middle,
**mission control** on the right, and the **prompt** across the bottom. Having no
folder open is a state of the transcript, not a different page — a terminal does
not change shape because you have not `cd`'d yet.

Typing while a turn runs queues the message for afterwards; `⌘S` (or ctrl-S) hands
it to the turn *already running*, so a task heading the wrong way can be
redirected without being interrupted and restarted. That one is in the CLI too.

**The prompt is Loca's prompt**, wherever you are. `/` completes slash commands
(built-ins, skills, your own), `↑` walks history, `⇧↵` is a newline, `esc`
interrupts. With nothing open, sending opens a scratch workspace
(`~/.loca/scratch`) and runs what you typed there, so the first thing you type is
never dropped and `/models` works before you have picked a folder.

**Attaching files.** A message attaches a file by pointing at it — `@src/app.py`
— which is the CLI's own syntax, expanded before the turn runs: text is inlined,
images reach the model as images, binaries are described rather than dumped. The
UI's job is finding the path. Type `@` and the palette searches the workspace as
you type: names first, then paths, then anything whose letters appear in order;
a query starting with `/` or `~` browses that folder instead, so a file anywhere
on disk can be pointed at, and picking a folder keeps completing inside it. The
`@attach` button opens the same picker as *Open a folder…*, now listing files;
and a file in the rail's **Files** list is one click from being mentioned. Each
mention becomes a chip above the prompt with an `✕`, read back out of the text
itself so a typed path and a picked one look the same. A path with spaces is
quoted — `@"My Notes/todo.md"` — a form the CLI now accepts too. A mention that
names no file is called out in the transcript instead of silently going to the
model as text.

**Left — chats and projects.** *Chats* are the conversations that belong to
nowhere in particular; they live in the scratch workspace, but that is an
implementation detail the sidebar does not show. `＋ new` starts a fresh one.
*Projects* is every folder worked in before, newest first, read out of Loca's own
session store (each snapshot records its workspace), so folders used from the CLI
show up too. The caret expands a project into its conversations; clicking one
resumes it, clicking the name opens the folder, and `＋ new conversation` starts a
fresh thread in it. Folders that no longer exist are left out — they cannot be
opened, and a list of struck-through names is clutter, not history. A row you no
longer want carries an `✕` on hover that asks once in place and then forgets it;
that deletes its saved conversations (the session store is the only record a
project exists) and never touches the folder itself. Forgetting the workspace you
are currently in closes it and returns you to the welcome screen — refusing would
be a dead end, and leaving it open would let the next autosave bring it straight
back. A turn in flight is the one case that refuses, since it would have to be
interrupted first. Deleting the conversation on screen closes it as well — every
saved copy goes, and the view starts over as a fresh chat in the same workspace
— because only deleting the file left the session holding the chat: the next
autosave wrote it straight back, and a reload showed a conversation the sidebar
said did not exist. The `◆ LOCA` mark closes the workspace at any time.

**`＋ new` (and `/clear`) close the chat on screen and open a fresh one.** The old
conversation is kept and stays in the sidebar; the transcript is redrawn from
empty rather than growing a `/clear` line under the chat it did not clear, and
the highlight moves off the old row. Clicked during a turn it waits for that turn
to finish, and says so.

Which row is *open* is the server's call, sent as `live_path` in the state: the
file the chat was resumed from, else the project's autosave once the chat has
something in it, else none. The page used to guess ("the autosave row, unless
resumed"), which kept a chat that had just been cleared or deleted highlighted.

Loca autosaves one file per project, which the sidebar has to work around:

* **Continuing a resumed conversation writes back into it** — the autosave is
  mirrored to the file the chat came from, so picking a chat out of the sidebar
  and carrying on keeps it as that chat instead of splitting off a second one.
  `/clear` and `＋ new` end the mirroring.
* **A conversation with no file of its own is archived once, when you leave it**
  — it exists only in the shared autosave, which the next turn would overwrite.
  One that already owns a file needs nothing: archiving on every switch is what
  turned two chats into ten files. The archiving happens when the switch or clear
  actually runs, on the worker — done ahead of a turn still in flight, the copy
  would miss that turn.
* **Deleting a conversation deletes every copy of it** — the autosave and its
  archive are one row, and removing only the file the row happened to name left
  the other behind, so the chat came back on the next refresh.
* **Identity comes from the messages, not the timestamp** — the autosave restamps
  `saved_at` every turn, so a copy of it only matches the original for a moment.
  The list fingerprints the message array instead, so two files of one
  conversation are one row.

**Middle — the transcript.** User turns, the model's thinking, tool rows you can
expand for full arguments and output, and the answer rendered as Markdown as it
streams.

Thinking is captured on every turn. The CLI hides it by default because a
terminal has nowhere to put it; a browser does, so it arrives as a block that
opens on click and rests as one line — `✻ thinking · 813 chars · 3s`. Settings
chooses what it does on its own: follow along live and collapse when the answer
starts (the default), stay open, or stay shut. It is not stored — Loca keeps
reasoning out of the conversation on purpose — so a resumed chat has the turns
but not the thinking. Resuming a conversation redraws it: those turns happened
in another process, or before this page was open, so the event log cannot replay
them — the stored messages are turned back into transcript rows instead.

**Right — mission control**, each section a drill-down you can open:

| | |
|---|---|
| **Status** | phase, elapsed, throughput, queued messages |
| **Context** | window used, chars, requests, messages — and `/context` for the full breakdown |
| **Memory** | machine RAM and GPU budget, plus every managed `llama-server`: state, size, pid, port, context, restarts — and `/doctor` |
| **Models** | tiers with a warm/cold dot; click one to make it the default |
| **Agents** | one row per live agent, main and sub-agents alike, with what each is running right now |
| **Models** | tiers with a warm/cold dot, and `manage models` — add, assign, delete |
| **Instructions** | the two standing-instruction files, with an editor |
| **Todo / Files** | the task checklist, and what this session has touched |
| **Activity** | recent tool calls; click one to jump to it in the transcript |

The status strip under the prompt carries context, `mode` and `effort` as
click-to-cycle controls, and the live `✻ writing · 12s · 340 tok` indicator.

`⌘B` projects · `⌘J` mission control · `⌘O` open a folder · `⌘,` settings ·
`⌘S` send into the running turn · `⌘K` focus the prompt · `⌘L` clear the view (the conversation is untouched —
that's `/clear`).

**Settings** — permission mode, plan mode, effort, default model, routing — are
in the `⚙` sheet, with the welcome chips and the status strip as one-click
shortcuts for the two you change most. The sheet stages changes and commits them
on **apply**, so a half-made decision never reaches the agent.

Applying always does both things at once: it runs the CLI's own slash handlers
(`/mode`, `/effort`, `/tier`, `/route`, `/plan`) against the open session *and*
writes the defaults the next session is built with. The two drifting apart was
the confusion this replaces — a change made in a session used to vanish when the
next one started, and a change made without a session never reached the one
already running. The defaults are read back through `load_config`, so they show
what `loca.toml` actually resolves to rather than a blank.

Routing defaults to `auto` when the machine has more than one tier, so the right
model is picked per message without being asked — unless `routing_mode` is set in
`loca.toml` or on the command line, which is an answer and wins.

**Models.** `manage models` in the rail opens a panel that lists what is in your
models folder with the tier each file serves, searches Hugging Face (paste a repo
id or any model URL) and lists its `.gguf` files with sizes, downloads one into
the right place with progress, suggests the curated picks that fit this machine's
RAM, and deletes a model you no longer want.

Loca decides tiers by size on its own — smallest to `small`, biggest to `large`,
each context window fitted to your RAM — so the panel mostly just shows you that.
Pinning exists for when you disagree: it writes a `[models]` table to
`~/.loca/settings.toml`, which the CLI honours too, and takes effect in the open
session immediately. Pinning one slot moves the other if they would otherwise
land on the same file, because two slots holding one model is one tier, not two.
There are only ever two slots; anything else installed sits unassigned and is one
click from either.

**Standing instructions.** Loca loads two memory files into every system prompt:
a user-global `~/.loca/AGENTS.md` and the workspace's own `AGENTS.md` (whatever
`memory_file` is set to). The rail's **Instructions** section shows both and
opens an editor for either — global for habits you always want, project for the
facts about that folder. Saving rebuilds the live session's system prompt, so the
rule applies to the next message rather than the next session. Saves are atomic
and the scope picks the path, never the request.

Reloading the page replays the transcript and keeps streaming: the server keeps
the last few thousand events and the browser reconnects with the last id it saw.

## How it works

```
browser ──POST /message──▶ queue ──▶ Agent.run_turn()  (worker thread)
        ◀──SSE /events─── EventBus ◀── EventConsole / tool wrapper
```

`localagent` writes everything through one Rich `Console` and asks questions
through two call sites. That is the entire surface this package adapts:

* **`bridge.py`** — `EventConsole` is a `Console` that publishes events instead
  of writing text. Streamed answer text and streamed reasoning both arrive as
  `print(text, end="")`; the `style="dim"` the reasoning path passes is what
  tells them apart. `wrap_registry` brackets tool execution, so tool rows carry
  real names, arguments and durations rather than parsed display strings.
  `install_patches` points `repl.select` and `rich.prompt` at the browser.
* **`session.py`** — the browser's `cli._interactive`: same order of operations
  (slash command or turn, live status, interrupt, autosave after every turn),
  with the terminal input area replaced by a queue. One session = one workspace.
* **`manager.py`** — owns the single live session, and the home screen you get
  without one. Opening a folder builds an Agent on a worker thread (it takes tens
  of seconds), so the browser follows `opening` → `opened` events rather than
  holding a request open. Switching folders keeps the models loaded: the new
  agent's server manager adopts the running `llama-server`.
* **`bridge.py`**'s `LaneTracker` — which agent is doing what. A fan-out runs
  sub-agents on parallel threads, so "what is happening" is not one line but
  several; the tool wrapper already knows which runner made each call, so the
  lanes fall out of the calls themselves with no hook into the agent loop.
* **`instructions.py`** — reading and writing the two memory layers.
* **`catalog.py`** — the slash-command catalogue, with or without a session.
  Built-ins are parsed out of the CLI's own help text rather than listed again,
  so completion cannot drift from the commands that exist; with no session the
  global `~/.loca` skills and commands are read directly, which is what lets the
  home prompt complete before an agent exists.
* **`projects.py`** — recent workspaces and the folder picker. Past projects are
  read out of Loca's own session store (every snapshot records its workspace)
  rather than kept in a second list that would drift the moment the CLI was used.
* **`server.py`** — routes, the gates below, and the server's lifetime: each
  open `/events` stream counts as a browser, a reader thread on the socket
  notices the tab hanging up the moment it does (waiting for a keepalive write
  to fail took two intervals — half a minute), and once the last one has been
  gone for `IDLE_GRACE` seconds the server stops itself.
* **`events.py`** — the bus, with replay. Streamed text is coalesced in the
  console bridge into roughly twelve events a second: a model emits a few
  characters at a time, and one SSE message each is thousands per answer, which
  also churns the replay history. Anything that is not streamed text flushes the
  buffer first, so a tool row can never land above the sentence that introduced
  it.

Which model a session starts on follows the situation, unless you pick one in
Settings: a quick chat gets the small model (it is the one worth having warm in a
second), opening a folder gets the large one, and resuming picks up whatever that
conversation was already using. Nothing is loaded until you open something, and
the banner says what the model is actually doing rather than announcing a load
that is not happening.

Two settings are forced for a UI session: `stream = True` and
`render_markdown = False`. The browser renders Markdown itself, and with Rich
rendering it first the answer arrives as finished terminal layout with no
headings, fences or list structure left in it.

## Security

The agent behind this server runs shell commands, so "it only listens on
loopback" is not a boundary on its own — any page you have open can POST to
`127.0.0.1`. Three things make it one, and `tests/test_server.py` pins all three:

* a **per-run token**, generated at startup and served only in the page itself;
* an **Origin check**, so another site cannot drive the agent even if the token
  leaks;
* a **Host check**, which closes off DNS rebinding.

The page also ships a strict `Content-Security-Policy` and escapes model output
before rendering it, so nothing the model writes can execute in the page. The one
tag it honours is `<br>` (models put it in table cells), re-emitted as a break of
the page's own after escaping; `tests/test_markdown_js.py` runs the renderer under
node to pin this.

Permission prompts behave exactly as in the terminal, including "always allow"
and its scope picker — they are the CLI's own code, asked through a dialog.

## Tests

```bash
pytest webui/tests -q
```

They cover the console classification (including the markup-safety cases the CLI
cares about), tool events, the prompt channel, the slash-command catalogue,
recent-project discovery, the folder picker, the instruction layers, and the
HTTP gates. They do not need a model.

## Known edges

* One workspace at a time per server. Switching closes the old session; run a
  second `loca-ui` on another port if you want two open at once.
* Esc lands at the next bytecode boundary, so a turn blocked reading from the
  model stops once the next token arrives — the same behaviour as the CLI.
* If the port you ask for is busy the server takes a free one instead; the URL
  it prints is the real one.
