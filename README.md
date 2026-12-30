<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/udaykanthr/agentchanti/main/docs/branding/banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/udaykanthr/agentchanti/main/docs/branding/banner-light.png">
    <img src="https://raw.githubusercontent.com/udaykanthr/agentchanti/main/docs/branding/banner-light.png" alt="AgentChanti — Autonomous Coder" width="640">
  </picture>
</p>

<p align="center">
  <b>An AI coding agent that tells you when it did <i>not</i> verify your code.</b><br>
  Plans, codes, reviews and tests — then says what actually checked the result, and what didn't.
</p>

<p align="center">
  <a href="https://pypi.org/project/agentchanti/"><img src="https://img.shields.io/pypi/v/agentchanti?cacheSeconds=300" alt="PyPI version"></a>
  <a href="https://github.com/udaykanthr/agentchanti/actions/workflows/ci.yml"><img src="https://github.com/udaykanthr/agentchanti/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/LLM-Local%20%2B%20Cloud-orange" alt="Local + Cloud">
  <img src="https://img.shields.io/badge/providers-Ollama%20%7C%20LM%20Studio%20%7C%20OpenAI%20%7C%20Gemini%20%7C%20Claude-blueviolet" alt="Multiple Providers">
</p>

<p align="center">
  <a href="#the-problem-with-all-tasks-completed-successfully">Why</a> ·
  <a href="#quick-start-demo">Demo</a> ·
  <a href="#installation">Install</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#rag-architecture">RAG</a> ·
  <a href="#optional-external-tools-over-mcp">MCP</a> ·
  <a href="documentation.md">Docs</a>
</p>

```bash
pipx install agentchanti   # or: pip install agentchanti
agentchanti --help
```

Full installation options (pipx, venv, editable, convenience scripts) are [further down](#installation).

---

## The problem with "All tasks completed successfully"

Every coding agent will tell you it finished. Almost none will tell you whether
anything independent agreed.

AgentChanti separates two questions that most tools collapse into one:

| | |
|---|---|
| **Completed** | the plan ran, every step's own check passed |
| **Verified** | something the agent did **not** write in this run agreed |

When those answers differ, it says so on the last line rather than rounding up:

```
~  Tasks completed — but nothing independent verified them.
   1 pre-existing test file(s) survived but none could be run
```

```
✓  All tasks completed successfully!
   Verified by pre-existing-tests.
```

Three rules make that claim mean something:

- **A test the run wrote cannot prove the run worked.** Evidence counts only
  from your own `acceptance_cmds`, a pre-existing test the run left
  byte-identical, or a contract written before any code existed — and if the
  agent edits that contract, it stops counting.
- **A check the agent authored may never fail your code.** It can earn a green
  verdict; it can't convict. Generated contracts have failed working programs
  over README phrasing, a POSIX-only signal sent on Windows, and a race against
  the first rendered frame — each verified afterwards by hand, and the code was
  right every time.
- **Nothing you had before the run can be lost.** The project is copied before
  the agent reads a single file; `agentchanti --restore` puts it back. No git
  required.

Measured on an 8-task benchmark with external probes the agent never sees —
ground truth 7/8, and **zero false greens**: not one run claimed success over an
artifact that failed its checks.

> Every claim above is an engineering log, not a slogan: `CLAUDE.md` records the
> measured incident behind each one, including the ones where this tool was
> wrong and how that was found.

---

## Quick-Start Demo

<p align="center">
  <img src="https://raw.githubusercontent.com/udaykanthr/agentchanti/main/docs/demo.gif" alt="AgentChanti in action — Global KB registry + live agent pipeline">
</p>

Full 7-minute walkthrough on YouTube — installation, configuration step-by-step, main features, and a first end-to-end task run (recorded against v0.1.1):

<p align="center">
  <a href="https://www.youtube.com/watch?v=DOUavSTMobI"><img src="https://img.youtube.com/vi/DOUavSTMobI/0.jpg" alt="7-minute quick-start walkthrough" width="480"></a>
</p>

## What is AgentChanti?

AgentChanti is a **command-line tool and Python library** that takes a plain English description of a coding task and autonomously builds the software for you using a team of specialized AI agents:

| Agent | Role |
|-------|------|
| **Planner** | Breaks your task into numbered, actionable steps |
| **Coder** | Writes clean, idiomatic code for each step |
| **Reviewer** | Checks code for bugs, style issues, and correctness |
| **Tester** | Generates and runs unit tests to verify everything works |

Supports local LLMs ([Ollama](https://ollama.com), [LM Studio](https://lmstudio.ai)) and cloud providers (OpenAI, Google Gemini, Anthropic Claude).

It also ships with a built-in RAG system: before any agent writes code, the most
relevant functions, classes and docs are retrieved from your codebase and
injected as context — so even a local 7B model in Ollama understands your
project's structure and conventions. Teams can add internal docs, ADRs and
coding standards to the Global KB and every run picks them up. See
[RAG Architecture](#rag-architecture).

### Safety: an undo that does not depend on git

The project is copied **before** the first agent reads anything, and
`agentchanti --restore` puts it back:

```bash
agentchanti --restore     # needs no config, provider or API key
```

Copies live in `~/.agentchanti/projects/`, outside the project, so a command
that empties the folder cannot take the undo with it. They hold everything
your project does, `.env` included. The newest 10 are kept per project.

Restore is additive — it never deletes what the run added. Build output and
dependency trees (`node_modules`, `.venv`, `.next`, `dist`) are skipped, and a
tree past the size bounds is refused outright rather than half-copied, because
a partial snapshot that looks complete is worse than none.

This exists because guards are not guarantees. A run once read an uncommitted
Next.js project as an empty directory and scaffolded over it; the scan and the
destructive-command refusal that now prevent that are both in place, and this
is the backstop for whatever they miss.

### Agent Loop

When the provider supports native tool calling (Ollama with llama3.1/qwen2.5-coder+, OpenAI, Anthropic), CODE and TEST steps run as a **bounded tool-calling loop**: the model reads files, edits, runs commands and tests, observes the real output, and self-corrects — capped at `agent_loop_max_turns` (default 8) so cost stays predictable. A step only counts as done once its verification command actually passes. Failed shell commands and failed steps get one bounded recovery loop instead of hard-failing the pipeline.

This is on by default; set `agent_loop: false` in `.agentchanti.yaml` to use the classic generate→review→retry pipeline, which also remains the automatic fallback for models without tool support. A/B benchmarks (see `benchmarks/`) show parity on success rate with ~14% fewer tokens.

Ground truth in those benchmarks is never the pipeline's own opinion: each task
carries `success_cmds` that run in an isolated workdir, and the harness prints
the pipeline's claim and the measured result as separate columns — because a
tool grading its own homework is the failure mode this project is built
around.

### Beyond the CLI — Use It as a Service

AgentChanti ships as both a CLI and a **Python library**, so it can be embedded directly into any service:

```python
# Inside a Flask endpoint — trigger the full agent pipeline on a PR event
from agentchanti import run_task

@app.route("/pr-review", methods=["POST"])
def on_pull_request():
    result = run_task(task="Generate unit tests for the changed files", auto=True)
    return {"status": result.status, "files": result.files_written}
```

The **plugin system** (`StepPlugin` base class) lets teams extend the pipeline with custom steps beyond code generation:

| Example Plugin | What It Does |
|----------------|--------------|
| PR test generator | Auto-generates tests when a PR is opened |
| Image validator | Validates assets against design specs using a vision model |
| Deployment gate | Runs lint, security scan, or compliance checks before deploy |
| Custom linter | Enforces team-specific coding standards as a pipeline step |

Plugins are discovered automatically from your config or via setuptools entry points — no changes to the core pipeline needed.

### Built-in RAG — Any LLM Understands Your Codebase

AgentChanti includes a **4-phase RAG system** that automatically indexes your project and injects relevant context into every agent prompt — so even a small local model running offline has deep awareness of your internal code and docs:

- **Code graph** — tree-sitter parses your codebase into a symbol graph (functions, classes, imports, call edges) across 11 languages
- **Semantic search** — every function and class is embedded into a local SQLite vector store; agents retrieve the most relevant symbols before writing any code
- **Global KB** — add your internal docs, ADRs, and coding standards; every agent picks them up automatically
- **Error dictionary** — maps known error patterns to fixes so agents self-correct without extra LLM calls

All storage is local SQLite — no cloud vector database required. Works fully offline with local LLMs.

---

## RAG Architecture

AgentChanti uses a **4-phase Retrieval-Augmented Generation (RAG)** system to give every agent deep awareness of your codebase. Before any code is written, the system automatically indexes your project and injects the most relevant context into each LLM prompt.

```
┌──────────────────────────────────────────────────────────────┐
│                     Your Coding Task                         │
└──────────────────┬───────────────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────────┐
│  Phase 1: Code Graph        Tree-sitter AST parsing          │
│  ───────────────────        Classes, functions, imports,     │
│                             call edges → NetworkX graph      │
├──────────────────────────────────────────────────────────────┤
│  Phase 2: Semantic KB       Embed symbols → SQLite vectors   │
│  ────────────────────       Cosine similarity search         │
│                             Graph-enriched results           │
├──────────────────────────────────────────────────────────────┤
│  Phase 3: Global KB         Error-fix dictionary (regex)     │
│  ──────────────────         Coding patterns, ADRs            │
│                             Behavioral instructions          │
├──────────────────────────────────────────────────────────────┤
│  Phase 4: Context Builder   Intent detection (error/review)  │
│  ────────────────────────   Retrieve → rank → budget (4000t) │
│                             Inject into agent prompt         │
└──────────────────┬───────────────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────────┐
│              Planner / Coder / Reviewer / Tester             │
└──────────────────────────────────────────────────────────────┘
```

| Phase | What It Does | Storage |
|-------|-------------|---------|
| **Code Graph** | Parses AST with tree-sitter (11 languages), builds a directed graph of symbols and call edges | `graph.pkl` + `index.db` |
| **Semantic KB** | Embeds functions/classes into vectors, enables natural-language search over your code | `vectors.db` (SQLite) |
| **Global KB** | Maps error patterns to fixes, stores coding best practices and behavioral rules | `global_kb.db` (SQLite) |
| **Context Builder** | Assembles retrieved context per-step with token budgeting and priority ranking | In-memory |

Additional capabilities:
- **Project Orientation** — auto-detects language, framework, test runner, and directory structure; injects as a grounding block in every prompt
- **Runtime Watcher** — monitors file changes during execution and triggers incremental re-indexing in the background
- **Smart Startup** — < 10ms for unchanged projects; incremental or full re-index only when needed

All storage is local SQLite — no external vector database required. See [documentation.md](documentation.md#rag-architecture) for the full technical deep-dive.

---

## Getting Started

### Prerequisites

- **Python 3.10+** ([python.org](https://www.python.org/downloads/))
- **Git** ([git-scm.com](https://git-scm.com/))
- A local LLM server ([Ollama](https://ollama.com), [LM Studio](https://lmstudio.ai)) **or** a cloud API key (OpenAI, Gemini, Anthropic)

### Installation

**Option 1: pipx (recommended for end users)**

`pipx` installs CLI tools into isolated environments and puts them on
your `PATH` — no virtualenv to activate, no `pip install` polluting
your global site-packages.

```bash
pipx install agentchanti
agentchanti --help
```

To upgrade later: `pipx upgrade agentchanti`. To install pre-release
builds straight from `main`: `pipx install
git+https://github.com/udaykanthr/agentchanti.git`.

**Option 2: Clone and install (for contributors / latest code)**

```bash
git clone https://github.com/udaykanthr/agentchanti.git
cd agentchanti

python3 -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

python -m pip install -e ".[dev]"   # includes pytest + ruff for tests
agentchanti --help
```

**Option 3: Convenience scripts**

If you'd rather not type the venv steps yourself, the repo ships
helper scripts that do the same thing:

```bash
git clone https://github.com/udaykanthr/agentchanti.git
cd agentchanti

# Linux / macOS
chmod +x install.sh && ./install.sh

# Windows
./install.bat

source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows
```

> **Why no `curl | bash` installer?** AgentChanti is a Python package,
> not a single static binary. The standard Python tooling (`pipx`,
> `pip`) already handles isolated installs, version pinning, and
> upgrades — wrapping that in a shell script downloaded over HTTPS
> would add an attack surface without adding any value.

### Running on a local small model

The built-in defaults are sized for a cloud model on a large task. If you
are serving a 7B–14B locally through Ollama or LM Studio, two settings
are worth changing before your first run:

```yaml
context_window: 20000            # match what the server actually loaded
max_output_tokens: 1024          # local only — see the warning below
planner_max_output_tokens: 8192
```

`context_window` is never sent to the server — AgentChanti budgets
prompts with it. Set it higher than the context the model was loaded with
and it will build prompts the model cannot hold.

Two traps worth knowing up front:

- **A context length the machine cannot hold is not a clean error.**
  Measured 2026-10-22, a 12B loaded at a 120k context answered a
  29-token prompt with nothing but `<unused24>` repeated, at 0.6 t/s and
  at every temperature. Reloaded at 20k: 22 t/s and correct output. If a
  local model emits repeated special tokens, lower the context at load
  time and reload before suspecting the model file.
- **`max_output_tokens: 1024` is a local-only setting.** On a cloud
  reasoning model the cap bounds hidden reasoning *and* the answer
  together, so a low cap returns empty replies — measured on
  `gpt-5.6-terra` at `reasoning_effort: high`, 521 tokens billed and no
  visible text, at the 16384 default.

Full table and reasoning: [Tuning for local small models and small
tasks](documentation.md#tuning-for-local-small-models-and-small-tasks).

### Optional: external tools over MCP

AgentChanti can reach a **live external application** through a [Model
Context Protocol](https://modelcontextprotocol.io) server — a running
Blender session, a FreeCAD document, anything with an MCP server in front
of it. The agent then edits that application directly, instead of writing
a script and hoping.

This is **opt-in and costs nothing when unused.** The SDK is an extra, not
a dependency, so a plain install never downloads it:

```bash
pipx install agentchanti            # no MCP SDK
pipx install "agentchanti[mcp]"     # with it
# already installed? pipx inject agentchanti mcp
# from a clone:      python -m pip install -e ".[mcp]"
```

Nothing is installed behind your back, and nothing is fetched on first
use: a run that configures no server never imports the SDK, and its
prompts are byte-identical to a build without the extra. If you *do*
configure a server and the extra is missing, the run says so once and
carries on without external tools:

```
[MCP] the `mcp` package is not importable (ModuleNotFoundError);
      install it with `pip install agentchanti[mcp]`
```

Servers are declared in `.agentchanti.yaml`:

```yaml
mcp:
  servers:
    - name: blender
      transport: stdio                  # or: http
      command: python
      args: ["path/to/your_mcp_server.py"]
      timeout: 130
      # Which tools the agent may call. REQUIRED unless you set
      # `read_only: true` — a server fronting an app that can execute
      # arbitrary code is not read-only, and the allow list is you
      # naming exactly what is permitted.
      allow: [execute_code, get_scene_info]
```

Two optional keys are worth setting for anything that holds state you
care about, because the project's usual safety nets are made of files and
git, and a live application has neither:

```yaml
      # A read that fingerprints the application's state. Without it the
      # stall detector cannot tell "the agent changed nothing" from "the
      # gate is broken", and stays silent by construction.
      state_probe: 'mcp:blender__get_scene_info {}'

      # How to snapshot and restore. Declared by you, because there is no
      # general way to snapshot an arbitrary system -- saving a .blend,
      # dumping a database and exporting a browser profile share no
      # vocabulary. `{path}` is substituted with a run-scoped file.
      # BOTH halves are required: half a pair looks like an undo and is
      # not one, so it is warned about and ignored.
      snapshot:
        capture: 'mcp:blender__execute_code {"code": "import bpy\nbpy.ops.wm.save_as_mainfile(filepath=r\"{path}\", copy=True)"}'
        restore: 'mcp:blender__execute_code {"code": "import bpy\nbpy.ops.wm.open_mainfile(filepath=r\"{path}\")"}'
```

Nothing is **ever** restored automatically — a run that fails can still
leave the application in exactly the state you wanted. Recovery is
explicit:

```bash
agentchanti --restore
```

A plan step may also make a tool call its `verify:` gate, in the same
syntax, so a step that does its work through an external tool is measured
by one:

```
verify: mcp:blender__execute_code {"code": "import bpy\nassert 'Tree' in bpy.data.objects"}
```

> **Independent evidence for a tool-only task.** The seeded acceptance
> contract is a *file* check and cannot judge a live application, so a run
> whose artifact exists only inside another program has nothing outside
> itself to verify it. Supply `acceptance_cmds` that reads the application
> and compares against a baseline recorded **before** the run — a gate the
> run writes sees only the end state and so can never express "this did
> not change".

---

## Usage

```bash
agentchanti "<task description>" [options]
```

### Quick Examples

```bash
# With Ollama
agentchanti "Create a Flask REST API with CRUD" --provider ollama --model deepseek-coder-v2:16b

# With OpenAI
OPENAI_API_KEY="sk-..." agentchanti "Build a CLI tool" --provider openai --model gpt-4o-mini

# With Gemini
GEMINI_API_KEY="..." agentchanti "Build a REST API" --provider gemini --model gemini-2.5-flash

# With Claude
ANTHROPIC_API_KEY="sk-ant-..." agentchanti "Build a CLI tool" --provider anthropic --model claude-sonnet-4

# Non-interactive (CI/scripts)
agentchanti "Generate unit tests" --auto --no-git --no-report
```

### All Options

| Flag | Description | Default |
|------|-------------|---------|
| `"task"` | The coding task to perform (required) | — |
| `--prompt-from-file` | Read task description from a file | — |
| `--provider` | `ollama`, `lm_studio`, `openai`, `gemini`, `anthropic` | `lm_studio` |
| `--model` | Model name | `deepseek-coder-v2-lite-instruct` |
| `--embed-model` | Embedding model name | `nomic-embed-text` |
| `--language` | Override auto-detected language | auto-detect |
| `--config` | Path to `.agentchanti.yaml` config file | auto-discover |
| `--auto` | Non-interactive mode (auto-approve plan) | off |
| `--no-embeddings` | Disable semantic embeddings | off |
| `--no-stream` | Disable streaming responses | off |
| `--no-git` | Disable git checkpoint/rollback | off |
| `--no-diff` | Disable diff preview before writing | off |
| `--no-cache` | Disable step-level caching | off |
| `--clear-cache` | Clear step cache before running | off |
| `--no-knowledge` | Disable project knowledge base | off |
| `--no-search` | Disable web search agent | off |
| `--no-kb` | Disable KB context injection | off |
| `--report` / `--no-report` | Enable/disable HTML report | on |
| `--resume` | Force resume from checkpoint | off |
| `--fresh` | Ignore checkpoint, start fresh | off |
| `--generate-yaml` | Generate `.agentchanti.yaml` and exit | off |

### Knowledge Base Commands

Manage the project knowledge base via `agentchanti kb`:

```bash
agentchanti kb embed                 # Embed symbols into the vector store
agentchanti kb search "query"        # Semantic search over KB
agentchanti kb query find-callers X  # Find all callers of a function
agentchanti kb error-lookup "msg"    # Look up error fixes
agentchanti kb health                # Show KB health report
agentchanti kb update                # Pull global KB updates
```

See [documentation.md](documentation.md) for the full list of KB commands.

### MCP Commands

Inspect and health-check the servers declared under `mcp:` — without
spending a run, and **without a provider or an API key**, since someone
asking why their server is not working should not be asked for credentials
to find out:

```bash
agentchanti mcp list              # every server: transport, fence, health
agentchanti mcp get <name>        # one server in full, offered vs withheld
agentchanti mcp add <name> ...    # add one, with the fence discovered
agentchanti mcp add-json <name> '{...}'   # incl. snapshot / state_probe
agentchanti mcp remove <name>     # take one out again
agentchanti mcp list --no-health  # read the config only, start nothing
```

Both connect briefly, list the server's tools, and stop. They exit non-zero
when a server fails its check, so they are usable from CI. `list` names the
config file it read, which matters because `.agentchanti.yaml` is found
CWD-first and **never merged** — a project file shadows a home one entirely.

What they are built to answer, each of which otherwise costs a whole run to
discover:

```
  thing  [FAILED — offers nothing; see the warnings]
      stdio: python server.py
      allow: do_it
      no snapshot — no undo — `agentchanti --restore` cannot put this
        system back, because there is no general way to snapshot one
      no state_probe — the stall detector is blind to it ...
```

A server given neither `allow:` nor `read_only: true` is **rejected at
load** rather than merely limited, so it is reported as unusable and the
exit is non-zero.

<details>
<summary><b>Adding, removing and scoping servers</b></summary>

To add one:

```bash
agentchanti mcp add blender -- python blender_server.py
agentchanti mcp add thing --allow read_x read_y -- npx my-mcp-server
agentchanti mcp add api --transport http https://x.test/mcp \
    -H 'Authorization: Bearer ...' --read-only
```

With neither `--allow` nor `--read-only`, `add` **starts the server once and
lists its tools**, so the fence is chosen from what the server actually
offers rather than guessed — and nothing is written until you choose. With
no terminal to ask at, it prints the ready-made flag and writes nothing.

`snapshot:` and `state_probe:` take a JSON document rather than three more
flags, because their values are `mcp:` tool calls carrying JSON payloads
that no shell quotes comfortably:

```bash
agentchanti mcp add-json blender '{"transport":"stdio","command":"python",
  "args":["blender_server.py"],"allow":["execute_code","get_scene_info"],
  "state_probe":"mcp:blender__get_scene_info {}",
  "snapshot":{"capture":"...","restore":"..."}}'
```

And to take one out again:

```bash
agentchanti mcp remove blender
```

`add` **only ever inserts lines** and `remove` **only ever deletes the
item's own** — comments, key order, quoting and formatting are left exactly
as they were, so `add` followed by `remove` returns the file byte for byte
to what it was. Both refuse rather than guess when the file's shape is
ambiguous (flow-style `servers: [...]`, or `mcp:` written as a bare list),
printing the block for you to paste instead. The result is then verified by
re-reading the file through the same loader the pipeline uses.

`-s/--scope` is `project` (the default) or `user`:

```bash
agentchanti mcp add shared --scope user --read-only -- python shared.py
```

A `user` server lives in `~/.agentchanti.yaml` and is offered in **every**
project. This is the one section of the config that merges across the two
files — everything else stays first-file-wins, where a provider resolved
half from one file and half from another would be worse than one source.
Project entries take precedence on a name collision, and the duplicate is
reported rather than silently dropped. `mcp list` marks where each server
came from, and `remove` edits the file the server actually came from unless
you name a scope.

There is no `local` scope: agentchanti has no per-project private store,
only the file itself.

</details>

---

## Documentation

For full documentation including architecture details, configuration reference, library API, plugin system, and troubleshooting, see **[documentation.md](documentation.md)**.

For external tools over MCP — installing the extra, adding and checking a server, the allow list, snapshots and undo — see **[docs/mcp.md](docs/mcp.md)**.

---

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Run the tests and the linter: `python -m pytest tests/ -v` and `ruff check .`
4. Commit and push
5. Open a pull request

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Disclaimer

> **This is a personal project by [Uday Kanth](https://github.com/udaykanthr).** It is not affiliated with, endorsed by, sponsored by, or in any way officially connected with my current or past employer(s), or any of their subsidiaries, clients, or affiliates. All opinions, code, and design decisions in this project are my own and do not represent the views or intellectual property of any organization I am or have been associated with. This project was built entirely on my own time using my own resources.
