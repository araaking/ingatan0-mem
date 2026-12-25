# Set up Ingatan in Claude Code

Two pieces: the MCP server (the eight tools) and the hooks (capture and brief injection).
The server alone works. The hooks add the automatic brief at session start and the
safety-net capture of turns.

Marks used below: **verified** means it was checked against the Claude Code hook docs
(https://code.claude.com/docs/en/hooks) or a real hooks file (notes in
[HOOK_FINDINGS.md](HOOK_FINDINGS.md)). **not verified** means it was not checked, or it is
standard behaviour that was not tested with Ingatan. The hook commands themselves are
covered by the test suite, and they were run in real headless Claude Code sessions on
2026-12-06 (see "Verified" below); an interactive session has not been tested, so report
anything that behaves differently.

## 1. Install and give the project a scope

```
uv tool install ingatan          # or: pip install ingatan
```

From a checkout use `uv tool install D:\path\to\ingatan0-mem` instead. The hooks need an `ingatan` command on the `PATH`
that Claude Code starts (whether a bare command name is found on Windows is *not verified*).

In the project folder create `.ingatan.toml` (`ingatan init` writes it):

```toml
business = "tokoku"
agent = "claude-code"
```

The hooks look for it from the folder Claude Code was opened in (`CLAUDE_PROJECT_DIR`), walking
up to the nearest parent; that is also where the MCP server finds it. The `cwd` field counts only
when that folder has no `.ingatan.toml`, because it follows every `cd` of the agent's shell. A
turn is always stored in the business it was typed in, wherever the shell is when it ends.
A hook never acts on a `.ingatan.toml` whose choice of business or agent was not reported yet
(a hook's warnings reach nobody): until one `ingatan` command has been run in that folder
(for example `ingatan status`), which reports and records the choice, it injects and captures
nothing and writes the reason to `capture-errors.log`. `ingatan init` records the file it
writes at once, so a file written by hand is the case that needs the command.
`INGATAN_BUSINESS` and `INGATAN_AGENT` override each field. A project with no scope at all is
left alone: the hooks print nothing and exit 0.

## 2. The MCP server

Project file `.mcp.json` (shared with the team, or use `--scope local` for yourself):

```json
{
  "mcpServers": {
    "ingatan": {
      "command": "ingatan",
      "args": ["serve"]
    }
  }
}
```

Or from a terminal:

```
claude mcp add --scope project ingatan -- ingatan serve
```

Add `"env": { "INGATAN_BUSINESS": "tokoku", "INGATAN_AGENT": "claude-code" }` if you do not
use `.ingatan.toml`. **verified** against the Claude Code MCP page
(https://code.claude.com/docs/en/mcp, read on 2026-11-23 through a summarizing fetch, not
quoted word for word): a project-scoped server lives in `.mcp.json` at the project root, under
the top-level key `mcpServers`, with `command`, `args` and `env` per server; an entry with no
`type` is read as a stdio server; and in an interactive session Claude Code asks for approval
before it uses a project-scoped server. *not verified*: the page gives the pattern
`claude mcp add [options] <name> -- <command> [args...]` but no project-scoped stdio example,
so the command above was not run. Check with `/mcp` inside Claude Code. *not verified*: the
exact tool prefix Claude Code shows (`mcp__ingatan__brief` is the usual form).

`ingatan setup --client claude-code` makes the same change to `.mcp.json` for you: it shows
the difference, asks before it writes (`--yes` answers for a script), keeps every other
server in the file, and changes nothing when the entry is already there. An `ingatan` entry
that already starts the server in a way of your own (`uvx ingatan serve`, a full path to the
program, a URL of the HTTP mode) is left as it is and named in the output: remove it first if
you want the default back.

**For every project** (`ingatan setup --all`, or `--client claude-code --scope global`) the server
goes into Claude Code's own state file, `~/.claude.json`, and the hooks into
`~/.claude/settings.json`. A running Claude Code may write both at any moment, so Ingatan adds its
entry while it holds Claude Code's own lock (`<file>.lock`), to the content the file has then, and
leaves every other byte as it is. Checked with Claude Code 2.1.358: three `claude mcp add` commands
against about 150 of these writes, six times, lost no entry on either side. With
`CLAUDE_CONFIG_DIR` set, the files in that folder are used. By hand:
`claude mcp add --scope user ingatan -- ingatan serve`.

## 3. The hooks

`ingatan hooks install` adds them to this project's `.claude/settings.json` (or, with
`--user`, to `~/.claude/settings.json` for all projects). It shows the change and asks
first (`--yes` skips the question); everything else in the file, other hooks included, is
kept, and an event that already calls `ingatan hook` is left alone. To do it by hand, put
this in `~/.claude/settings.json` (all projects) or `.claude/settings.json` (one project):

```json
{
  "hooks": {
    "SessionStart": [
      {
        "matcher": "startup|resume|clear|compact|fork",
        "hooks": [
          { "type": "command", "command": "ingatan", "args": ["hook", "session-start"], "timeout": 30 }
        ]
      }
    ],
    "UserPromptSubmit": [
      {
        "hooks": [
          { "type": "command", "command": "ingatan", "args": ["hook", "user-prompt"], "timeout": 15 }
        ]
      }
    ],
    "Stop": [
      {
        "hooks": [
          { "type": "command", "command": "ingatan", "args": ["hook", "stop"], "timeout": 30 }
        ]
      }
    ],
    "PostToolUse": [
      {
        "matcher": "Bash|PowerShell",
        "hooks": [
          { "type": "command", "command": "ingatan", "args": ["hook", "post-tool-use"], "timeout": 15, "async": true }
        ]
      }
    ],
    "PostToolUseFailure": [
      {
        "matcher": "Bash|PowerShell",
        "hooks": [
          { "type": "command", "command": "ingatan", "args": ["hook", "post-tool-use-failure"], "timeout": 15 }
        ]
      }
    ],
    "PreCompact": [
      {
        "hooks": [
          { "type": "command", "command": "ingatan", "args": ["hook", "pre-compact"], "timeout": 30 }
        ]
      }
    ],
    "SubagentStart": [
      {
        "hooks": [
          { "type": "command", "command": "ingatan", "args": ["hook", "subagent-start"], "timeout": 15 }
        ]
      }
    ]
  }
}
```

An install made by an earlier version has only the first three: run `ingatan hooks install`
(or `ingatan setup`) again to add the rest. It also widens the older `Bash|PowerShell` matcher
of Ingatan's PostToolUse hook. `ingatan hooks status` and `ingatan doctor` name
the events that are missing.

What each one does:

| Event | Command | Effect |
|---|---|---|
| SessionStart | `ingatan hook session-start` | Prints `{"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "<ingatan-context>...</ingatan-context>"}}`. On `startup`, `clear` and `fork` the brief ends with up to three episodes to digest. On `compact` and `resume` the brief is injected again without the episodes. On `compact` and `clear` the list of facts already shown restarts from the new brief, since earlier ones may have left the context. The brief is built once, with its budget capped so that the output fits `HOOK_OUTPUT_MAX_CHARS` (9,000 chars); episodes are offered only when they are shown. The ids of facts already shown go to `<data home>/pending/<session_id>.served` (pruned after seven days, like pending prompts). |
| UserPromptSubmit | `ingatan hook user-prompt` | Strips balanced `<private>`, `<ingatan-context>`, and `<system-reminder>` blocks first, then stores the redacted prompt in `<data home>/pending/<session_id>.json` (or `<session_id>.<prompt_id>.json` when `prompt_id` is present). If `[hooks] inject_recall = true` (opt-in), also returns up to 3 word-index recall hits wrapped in `<ingatan-context>`. Otherwise prints nothing. A prompt that Claude Code submits itself (`<task-notification>` and similar blocks, a slash command without arguments) is not stored and never an instruction. A prompt that is an explicit memory instruction ("remember: ...", "from now on ...", "ingat bahwa ...") is also saved as a business fact (a proposal under `require_approval`) and the reply names its id and the undo command; `[hooks] directives = false` turns this off. |
| Stop | `ingatan hook stop` | Pairs the stored prompt (the file of its own `prompt_id` when the payload has one, else the session's file) with `last_assistant_message` (stripped of `<private>`, `<ingatan-context>`, and `<system-reminder>` blocks) and records one episode; per-prompt files of interrupted turns that are more than ten minutes older than the one claimed are removed. The answer to a prompt that Claude Code submitted itself is added to the last turn a person typed in that session. Prints nothing. Skipped when `stop_hook_active` is true, no prompt is stored, or the user text is empty after stripping. |
| PostToolUse | `ingatan hook post-tool-use` | Shell commands only. Keeps a receipt of a successful test, lint, build or check command (command, exit code; no output). Runs in the background, so a successful call does not wait for it; the receipt of the very last command of a headless run can be lost. |
| PostToolUseFailure | `ingatan hook post-tool-use-failure` | Shell commands only. Keeps a receipt of the failed command with the redacted end of its error (160 characters). After 3 failures of the same command within 5 shell calls of a session, adds up to 2 matching rules, procedures or other facts as `additionalContext`. |
| PreCompact | `ingatan hook pre-compact` | Saves the turn in progress as an episode, which Stop then completes. Prints nothing (PreCompact output would become compaction instructions). |
| SubagentStart | `ingatan hook subagent-start` | Gives a new subagent the pinned facts, rules and procedures (at most 2,000 characters; no episodes, nothing counted as used). Forks are skipped. |

**Turns that Stop never saved.** A prompt whose Stop was killed, whose session crashed or
whose database could not be written stays in `<data home>/pending/`. A later `session-start`
or `stop` of the same business saves it as an episode of the original agent: with the reply
when Stop had stored it or the transcript still has it, else with the reply
`[reply not captured]`. A prompt file of a session is left alone until the session has been
silent for an hour (its own files and its transcript), or until that session is resumed. A
Stop that comes after all completes the rescued episode instead of adding another. At most
five files per run, within the hook's deadline. A file written by an older version names no
agent: it is saved only when the episodes of that session name one, else removed after seven
days. Prompts that are entirely `<private>` are never stored.

Stored text: only the user prompt and Claude's final reply, stripped of `<private>...</private>`,
`<ingatan-context>...</ingatan-context>`, and `<system-reminder>...</system-reminder>` blocks,
redacted, and cut at 2000 characters each. Turns whose user text is empty after stripping
`<private>` blocks are silently skipped (and never written to `pending/`). Thinking and file
contents are never read, and of tool calls only the shell commands described under tool
receipts below. If `last_assistant_message` is missing,
the hook falls back to the last text block of the last assistant line of `transcript_path`.

Stop is not installed as a background hook (no `"async": true`). Claude Code ends a headless
run (`claude -p`) without waiting for a background hook and kills it, so the capture never
finished there. The cost is that Stop holds up the end of every turn until the capture
returns: about one second on the Windows test machine (the UserPromptSubmit hook already runs
before each prompt at about the same cost).

**Coming from 0.1.0:** that version wrote the Stop hook with `"async": true`, and in a
headless run it captured nothing. The fix is in 0.1.1: upgrade Ingatan to 0.1.1 or later, then run `ingatan hooks install` again
(with `--user` if you installed it there). It removes `async` from an Ingatan Stop hook that
has it, says why, and keeps everything else in the file; a second run reports nothing to
change. A hook of someone else keeps its own settings.

Every hook exits 0 and prints nothing but the output above. A failure (locked database, bad
input, no brief) is appended to `<data home>/capture-errors.log` (capped at 256 KiB, dropping
the oldest complete lines) and the session goes on. A project without `.ingatan.toml` and
without the env variables is skipped silently.

Check capture health any time with `ingatan hooks status` (or `ingatan doctor`, which runs the
same read-only `capture` check): it inspects hook installation in `.claude/settings.json` and
`~/.claude/settings.json` (including warning if an old `"async": true` Stop hook remains),
pending-turn backlog, missing hook events, last captured episode, `ingatan` on `PATH`, and recent errors in
`capture-errors.log`.

### Tool receipts, subagents and failure recall

All three are on by default. Turn one off in `<data home>/config.toml` (a project
`.ingatan.toml` can turn it off for that project, not back on), or with the variable:

```toml
[hooks]
tool_receipts = false    # INGATAN_TOOL_RECEIPTS=0
subagent_brief = false   # INGATAN_SUBAGENT_BRIEF=0
failure_recall = false   # INGATAN_FAILURE_RECALL=0
```

Receipts feed `ingatan consolidate`, which turns repeated failures into `procedure` facts.
They are not offered as episodes to digest, are capped apart from conversation turns (200
pending), are purged like episodes, and `forget` deletes those that quote the fact. Failure
recall uses the word index only, and shows a fact only when it shares at least three telling
words with the command and its error. `pending/<session_id>.failures` holds call numbers and
hashes, never a command or an error.

Each of these hooks starts one `ingatan` process per shell command or subagent. PostToolUse
runs in the background; the others are waited for.

### Opt-in: usage reminder and facts about the edited file

Both are off by default, because neither has a measured benefit. Turn them on in
`<data home>/config.toml` (a project `.ingatan.toml` can only turn them off):

```toml
[hooks]
usage_reminder = true   # INGATAN_USAGE_REMINDER=1
file_recall = true      # INGATAN_FILE_RECALL=1
```

**`usage_reminder`**: at the 8th and, once more, at the 24th prompt of a session that has
called no Ingatan tool or `ingatan recall` command, UserPromptSubmit adds one line saying that
stored memory exists and naming `recall` and `remember`. Nothing is added when the store has
nothing visible to the agent, is damaged or is read-only, or when `inject_recall` is on. It
has to see calls of Ingatan's own tools: run `ingatan hooks install` after turning it on, which
adds them to the PostToolUse matcher (`mcp__ingatan__.*`). While it is off they start no process.

**`file_recall`**: run `ingatan hooks install` after turning it on; it adds a `PreToolUse` hook
(matcher `Edit|Write|MultiEdit|NotebookEdit`) only then. Before an edit, up to two rules,
procedures or facts that name the file are added as context, each once per session. A mention
must match the end of the path on a folder boundary, and a generic base name (`index.ts`,
`__init__.py`, `README.md`, `config.json`, ...) counts only with its folder. Word match only;
the call is never blocked or approved. It costs one short process per edit.

### Opt-in per-prompt recall (`[hooks] inject_recall = true`)

By default, `UserPromptSubmit` prints nothing. To inject relevant facts automatically on each
prompt, enable it in `<INGATAN_HOME>/config.toml` or via the environment:

```toml
# ~/.ingatan/config.toml (home config or INGATAN_INJECT_RECALL=1 only)
[hooks]
inject_recall = true
```

For trust-boundary safety, a project `.ingatan.toml` cannot enable `inject_recall`. When
enabled, `UserPromptSubmit` runs a fast word-index recall (`provider = "none"`, `touch = false`)
for prompts of at least 20 characters, skips facts already shown in the brief or earlier in
the session, neutralizes any embedded `<ingatan-context>` tags inside fact text, and injects
up to 3 hits (capped at 1,200 characters) wrapped in `<ingatan-context>...</ingatan-context>`.

## 4. Import Claude Code project memory

If you already have notes in Claude Code's own project memory folder
(`~/.claude/projects/<encoded-cwd>/memory/*.md`), import them into Ingatan as searchable
notes:

```
ingatan ingest --claude-memory
```

Each Markdown file is ingested with a 64 KiB cap, symlink escape checks, secret redaction,
idempotent file hashing, and YAML frontmatter `name`/`description` converted into an H1
heading.

### Verified

- PostToolUse (successful calls only; no exit code in a Bash `tool_response`),
  PostToolUseFailure (top-level `error` starting `Exit code N`, `is_interrupt`), PreCompact,
  SubagentStart and its `additionalContext`, and tool-name matchers: checked against the hook
  docs, not yet in a real session.
- Events, stdin fields (`session_id`, `cwd`, `source`, `prompt`, `last_assistant_message`,
  `stop_hook_active`, `transcript_path`), and that SessionStart cannot block.
- SessionStart accepts plain stdout or the JSON `hookSpecificOutput.additionalContext` form
  (Ingatan uses the JSON form). Matcher values: `startup`, `resume`, `clear`, `compact`, `fork`.
- Stop fires once per turn, not on an interrupt. `async: true` runs a hook in the background
  without enforcing `timeout`, which is why Ingatan does not use it for Stop (see above). The
  `command` plus `args` form is used by claude-mem.
- 2026-12-06, real headless sessions (`claude -p`) on Claude Code 2.1.330, Windows 11, hooks
  written by `ingatan hooks install`, a scratch data folder. With Stop installed as in the
  guide: three turns (a new session, the same session resumed, another new session) were all
  captured with the right prompt and the right reply, the pending folder was empty
  afterwards, the third session's brief listed the two earlier episodes under "Episodes to
  digest", and `capture-errors.log` had no line. SessionStart injected the brief and the
  model answered a question from it. With the 0.1.0 package, whose Stop hook was async, two
  of two turns were not captured and nothing was logged.
- Exit 0 never blocks; exit 2 does on some events, which is why these hooks never use it.
- Transcript recipe for the last assistant text (one local transcript).

### Not verified

- Not tested: an interactive (non-headless) session, the compact and clear flows, macOS and
  Linux sessions, and the MCP server started by Claude Code in the same session. In an
  interactive session the process stays alive between turns, so the old async hook probably
  finished there, but that was not observed.
- Stdin encoding of hook processes on Windows. The hooks read bytes and decode UTF-8
  (invalid bytes replaced, a BOM dropped); tests cover this with Indonesian text but not on a
  real Windows hook run.
- Whether a bare `ingatan` (or `uv run ...`) works as `command` on Windows.
- Whether SessionStart output has a size cap, so a large brief might be cut (Ingatan caps its
  own `SessionStart` output at `HOOK_OUTPUT_MAX_CHARS = 9,000` characters to stay safely below
  the ~10,000-character drop threshold).
- Whether every prompt that Claude Code starts on its own is recognised: the tags are the ones
  found in 2.1.358 (`integrations/_prompts.py`); a new kind is stored like a typed prompt.
- Where settings files live and how hooks merge across them. If both a user and a project file
  declare the hooks, they may run twice; keep them in one place.
- A payload without `prompt_id` pairs per session id, where a rare mispair is possible if
  prompts are queued; with `prompt_id` in both payloads each prompt has its own file.
