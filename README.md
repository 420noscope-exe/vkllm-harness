# vkllm harness

A desktop app for getting work done with models on a vkllm server, built with
Rust and Iced. vkllm speaks the Ollama HTTP API, so this also works against a
plain Ollama server. Runs on Linux, macOS and Windows.

![A Project Session: the orchestrator's session in the middle, its agents on the right, and one agent asking to run a command](assets/screenshot.png)

## What works now

- **Settings** (bottom left): set the server address, such as `127.0.0.1:11434`.
  `http://` is added if you leave it out. Saving (Enter or "Save and connect")
  reconnects and reloads models, and Settings stays open to show the result.
- **Tabs** (above the left pane): "Agents" lists your Agent Sessions, where
  you work one-on-one with a model. "Projects" lists your Project Sessions,
  where an orchestrator hands work to agents.
- **Left pane**: "New Session +" followed by every saved Agent Session, newest
  first. On the Projects tab, "New Project +" followed by every Project Session.
- **New session view**: greeting, model dropdown (text models from
  `/api/tags`; image and embedding models are left out), prompt
  box and Send button. Sending starts an Agent Session.
- **Message boxes**: Enter sends, Shift+Enter starts a new line. The box grows
  to about eight lines, then scrolls with a scrollbar. Pasted text keeps its line breaks.
- **Session view**: replies stream in from `/api/chat` and render as markdown
  (headings, lists, code blocks, tables, links). Stop ends a reply early.
  Drag over any text in the session to select it, across messages too, and
  copy with Ctrl+C. Double-click selects a word, triple-click a line, and
  Shift+click extends the selection.
- **Attachments**: "+ > Attach files…", dragging files onto the window, or
  passing file paths on the command line. Images (png, jpg, webp, gif, bmp,
  up to 20 MB) go to vision models; text files (up to 1 MB) are sent inline.
  Other binary files are refused with a message.
- **Image generation**: image models (flux2-klein, z-image-turbo, or any
  model whose `/api/show` capabilities include `image`) appear in the model
  dropdown marked "(image)". Sessions with them send your prompt to
  `/api/generate`, show step progress, and display the PNG with a
  "Save image…" button. Image size and step count are set per session in the
  session settings pane.
- **Session settings pane** (right, toggled from the session header): change the
  session's model, grant or remove folders, choose whether to ask before
  commands run, delete the session. Granted folders stay until removed.
- **Folder access and commands**: once a session has a granted folder, the model
  gets four tools: `list_directory`, `read_file`, `write_file` and
  `run_command`. Commands start through `std::process::Command` with no
  shell unless the model runs one explicitly. By default you approve each
  command or file write (Allow, Always allow in this session, or Deny). The model
  needs tool support (for example qwen3, gpt-oss, llama3.2).

- **Web pages**: "+ > Add web page…" fetches a page you type or paste and
  attaches it as Markdown (scripts, styles, navigation and footers are left
  out; up to 100,000 characters). Addresses without `http://` or `https://`
  get https, except IP addresses, `localhost` and `.local`/`.lan` names,
  which get http. Pages you add are fetched whatever the session's web setting.
- **Web access for the model**: off for every new session. Turn it on with
  "+ > Let the model use the web" or in the session settings pane, and the model
  gets a `fetch_url` tool (pages come back as Markdown, cut to 40,000
  characters). It asks first like commands do, unless you turned that off.
  The model may only fetch public internet addresses: localhost, private
  and link-local ranges (like 192.168.x.x) are refused, every redirect is
  checked again, and the connection goes to the address that was checked.
- **Sift**: the model gets `web_search` and `read_search_result`,
  backed by your Sift server (`/api/v1/search` and
  `/api/v1/page`). Set its address in Settings (default `127.0.0.1:8080`);
  Settings shows whether it answers. Settings also picks how the model reads a result: the copy
  Sift stored (default, offline) or the live page as Markdown (falls back
  to the stored copy; only URLs in the index). Live reads follow the model's
  public-only rules, except that a page indexed at a private IP or under one
  of "Your network's domains" in Settings (default `localhost, local, lan`)
  may be read from that same host and port; redirects never go to any other
  local address. Searches that find nothing are retried
  with simpler queries (no filler words or version numbers, then fewer words). On for new sessions; switch it
  off per session from "+" or the session settings pane. Searches never leave the
  Sift server you set, and need no approval.
- **MCP servers**: give the models tools from
  [MCP](https://modelcontextprotocol.io) servers. See [below](#mcp-servers).
- **Context meter**: between the reply box and Send, a bar shows how much of
  the model's context window the session uses (for example `12.3k / 32.8k`).
  The window size comes from the server: `/api/ps` while the model is
  loaded (else a `num_ctx` parameter from `/api/show`, or the size saved with
  the session). Until the server has reported it, the meter shows only the count.
  The count is the server's `prompt_eval_count + eval_count` from the last
  reply plus an estimate (about four characters per token) for messages
  added since, or the estimate for the whole session when that is larger: a
  server that reuses a cached prompt counts only the tokens it read anew.
  Hover it for the numbers.
- **Auto-compact**: before a request that would start at 80% of the window or
  more, the model summarizes the older messages. From then on it is sent your
  first message word for word (the original task), the summary, and the
  recent messages (up to a quarter of the window, never splitting a tool call
  from its results). The saved session keeps every message; a line in the session
  marks where the model's full view starts, with "Show summary". Click the
  meter to compact sooner.

### Projects

A project has a name, a goal, a model for the orchestrator and a model for its
agents. You talk to the orchestrator; it starts agents for the work, and you
can follow and answer each of them.

- **Orchestrator**: gets `create_agent`, `message_agent`, `check_agents` and
  `stop_agent` on top of the usual tools. Agents work at the same time, up to
  six at once, each in its own session. When one finishes, the app sends its last
  reply to the orchestrator, which then goes on by itself. An orchestrator that
  only keeps checking on working agents is ended until the next report.
- **Right pane, Agents**: every agent and what it is doing. Open one to read its
  session, write to it, stop it or delete it. An agent waiting for approval also
  shows above the orchestrator's message box, with the same buttons.
- **Right pane, Memory**: `project_memory.md`, notes that every session in the
  project sees. You can edit it, agents can add to it, and the orchestrator can
  also rewrite it. It is a plain file, so any editor works too.
- **Right pane, Project settings**: name, goal, both models, web and search
  access, folders, and whether to ask before commands run. They apply to the
  orchestrator and all agents. "Always allow" also covers the whole project.
- You can write to the orchestrator or an agent while it works; it reads the
  message before its next step.
- **Stop** on the orchestrator holds back agents' reports until you write or
  press Continue. "Stop orchestrator and agents" stops everything. The tool round
  limit in Settings also limits how often the orchestrator may start by itself
  before you write again.
- The orchestrator's model has to be good at using tools. Very small ones, like
  llama3.2:1b, usually aren't.
- Requests go to the server as they come. If the orchestrator's and the agents'
  models don't fit in its memory together, it has to swap them, which is slow;
  using one model for both avoids that.

### MCP servers

Add servers in Settings, then turn them on where you want them: under "+", or
in the session or project settings. Every server is off until you do that.

- **Adding**: "Add server…" takes a command that starts a program on this
  computer, or the address of a Streamable HTTP server. "Add from clipboard"
  reads the `{"mcpServers": …}` JSON that servers show in their instructions.
  "Check" starts a server once and lists its tools.
- **Folders**: `{folders}` in a command stands for the session's granted folders,
  for example `npx -y @modelcontextprotocol/server-filesystem {folders}`.
- **Tokens**: set them as environment variables or headers. They are kept in
  `mcp.json`, beside `settings.json`, which only you can read on Linux and
  macOS. A value like `${GITHUB_TOKEN}` is read from the harness's own
  environment instead, so that the token isn't in the file.
- **Approval**: every call shows the server, the tool and its arguments, and asks
  first like commands do. "Always allow this tool" covers that one tool.
  Turning off "Ask before running" covers MCP tools too.
- **Running**: a server starts with the first message that needs it, and stops
  when you turn it off, delete the session, close the app, or haven't used it for
  15 minutes. The sessions of a project share their servers.
- **Not supported yet**: signing in to a server through the browser (OAuth), the old
  SSE transport, MCP prompts and resources, and passing pictures from
  a tool on to the model.

**What a server can reach.** The harness can't confine a program it starts:
a server on this computer runs with your rights, so by itself it can open files
outside the granted folders and use the network, even in a session without web
access. Only add servers you trust. What the harness does do:

- Models can't add, change or turn on servers.
- Programs start under the same guards as commands: elevation is refused, and they
  stop with everything they started, also when the harness is killed.
- A model's call to a server on this computer is refused when an argument is a
  path outside the granted folders. A path inside a longer text isn't noticed.
- A server's program gets only a few basic environment variables (such as `PATH`
  and `HOME`) and the ones you set, and runs in an empty folder of its own.
- Headers are only sent to the server's own address, and over plain http only
  within your network (IP addresses, single names, and the domains in Settings
  under "Your network's domains").

### Safety rules for tools

- Every path is resolved (following symlinks) and must be inside a granted
  folder. Commands run in a granted folder, and absolute paths in their
  arguments must also be inside one.
- Elevation is never allowed: sudo, su, doas, pkexec, runas, gsudo and
  similar are refused, as the program or inside its arguments (for example
  `sh -c "sudo ..."` or PowerShell `-Verb RunAs`). If the harness itself runs
  as root or administrator, it refuses to run any command.
- On Linux, commands start with `no_new_privs`, so setuid programs can't gain
  privileges. On Windows, programs that need elevation fail instead of
  showing a UAC prompt.
- Commands get no stdin, stop after 120 seconds, and output is capped at 32 KB
  (the first 4 KB and the last 28 KB, so errors at the end are kept).
- Each command runs in its own process group (a job object on Windows). When
  it exits, times out, or you press Stop, delete the session or close the
  window, everything it started is stopped too, so a window or server left
  behind (for example by `sh -c "cargo run &"`) can't keep the session waiting.
  If the harness itself is killed, its commands die with it.
- GUI apps and servers never exit on their own, so `run_command` takes an
  optional `stop_after_seconds` (1-120): the program is stopped after that
  long and the model is told it was still running, which shows it started
  without crashing. The model can't see or click the window; it should check
  behaviour with builds and tests.
- A model whose tool calls only fail or repeat earlier ones is stopped after
  five such rounds in a row, whatever the tool round limit.
- This is a guard against mistakes, not a full sandbox: a program you allow
  can still read files outside the folder by itself. Keep "Ask before
  running" on for models you don't trust.
- Sessions and settings are saved as JSON:
  - Linux: `~/.config/vkllm-harness/settings.json`, `~/.local/share/vkllm-harness/sessions/`
    and `~/.local/share/vkllm-harness/projects/`
  - macOS: `~/Library/Application Support/vkllm-harness/`
  - Windows: `%APPDATA%\vkllm-harness\`
  - Set `VKLLM_HARNESS_HOME` to keep everything in one folder instead.

## Build and run

Needs Rust 1.88 or newer (`rustup update`).

```sh
cargo run --release
```

On Linux you may need the usual windowing libraries, for example on
Debian/Ubuntu: `sudo apt install libxkbcommon-x11-0 libwayland-client0 libvulkan1`.

## Trying it without a server

`tools/mock_server.py` is a tiny fake server that lists two models and streams
back a markdown reply. It also calls the first tool of an MCP server you turned
on. It reports a 4096-token context window, so the
context meter fills and auto-compact runs after a few messages:

```sh
python3 tools/mock_server.py 18434
# then set the address to 127.0.0.1:18434 in Settings
```

## Sampling defaults

Every `/api/chat` request sends `num_ctx: 131072` (the server's default is
32,768) and, for models whose vendor publishes recommended sampling values,
those values: Gemma 4 (temperature 1.0, top_p 0.95, top_k 64), Nemotron
(temperature 1.0, top_p 0.95) and Qwen4 (temperature 1.0, top_p 0.95,
top_k 20, min_p 0, presence_penalty 0). Other models get the server's
defaults. The values live in `src/sampling.rs`.

## Checking against a real server

`examples/live_check.rs` runs the model list, a streamed reply, the tool loop
in a temporary folder (tools are approved automatically), a `fetch_url`
round, the private-address refusals, the elevation guards and an image
generation, without the UI:

```sh
cargo run --example live_check -- localhost:11434 qwen3-coder:30b x/z-image-turbo:latest
```

`examples/context_check.rs` shows what the server reports about a model's
context window and token counts, and has the model write a compaction
summary of a made-up tool run:

```sh
cargo run --example context_check -- localhost:11434 gemma4:26b
```

## Layout

- `src/api.rs`: Ollama-compatible client (model list, streamed replies).
- `src/sampling.rs`: per-model sampling options and context size.
- `src/store.rs`: settings and session persistence.
- `src/attach.rs`: loading attachments.
- `src/context.rs`: the context meter's count and auto-compact.
- `src/tools.rs`: the model's tools and the folder and elevation checks.
- `src/search.rs`: the Sift client.
- `src/mcp.rs`: the MCP servers the user set up; `src/mcp/client.rs` runs them and
  calls their tools.
- `src/web.rs`: fetching pages, HTML to Markdown, the public-address check.
- `src/selectable.rs`: session text the mouse can select.
- `src/project.rs`: a project's settings, prompts and tools.
- `src/app/projects.rs`: running a project's sessions, and the Projects tab.
- `src/app/mcp.rs`: MCP servers in Settings and in sessions.
- `src/app.rs`: Iced state, update logic and views (the binary).
- `src/theme.rs`: colors, typefaces and the few styles that differ from iced's.
- `src/lib.rs`: everything else, also used by `examples/live_check.rs`.

## License

Copyright (C) 2026 Pasquale Nicola Popolizio.

vkllm harness is free software: you can redistribute it and/or modify it
under the terms of the GNU Affero General Public License as published by the
Free Software Foundation, either version 3 of the License, or (at your option)
any later version. See [LICENSE](LICENSE). Settings > About shows the notice
and the full license text in the app.

The crates it is built from are under permissive licenses (MIT, Apache-2.0,
BSD and similar) or MPL-2.0, all compatible with the AGPL; their licenses and
notices are collected in [THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md).
The fonts in `assets/fonts` are Open Sans (Apache-2.0) and Noto Sans Mono (SIL
Open Font License 1.1); their licenses are beside them.
After changing dependencies, run `python3 tools/third_party_licenses.py` to
refresh that file and `cargo deny check licenses` (see `deny.toml`) to check
nothing incompatible came in. If you give the program to someone else, give
them its source code too (or a written offer of it), as the license requires.
