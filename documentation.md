# AgentChanti Documentation

Complete reference for the AgentChanti multi-agent AI coding system.

## Table of Contents

1. [Architecture](#architecture)
   - [Agent Pipeline](#agent-pipeline)
   - [Execution Pipeline](#execution-pipeline)
   - [Step Classification & Handling](#step-classification--handling)
   - [Failure Diagnosis](#failure-diagnosis)
2. [CLI Reference](#cli-reference)
   - [All Options](#all-options)
   - [Examples](#examples)
3. [Configuration](#configuration)
   - [Priority Order](#priority-order)
   - [YAML Config File](#yaml-config-file)
   - [Tuning for local small models and small tasks](#tuning-for-local-small-models-and-small-tasks)
   - [Environment Variables](#environment-variables)
4. [LLM Provider Setup](#llm-provider-setup)
   - [Ollama](#ollama)
   - [LM Studio](#lm-studio)
   - [OpenAI & Cloud Providers](#openai--cloud-providers)
   - [Google Gemini](#google-gemini)
   - [Anthropic Claude](#anthropic-claude)
   - [Embedding Models](#embedding-models)
5. [RAG Architecture](#rag-architecture)
   - [Overview](#overview)
   - [Phase 1: Code Graph](#phase-1-code-graph)
   - [Phase 2: Local Semantic KB](#phase-2-local-semantic-kb)
   - [Phase 3: Global KB](#phase-3-global-kb)
   - [Phase 4: Context Assembly](#phase-4-context-assembly)
   - [Project Orientation](#project-orientation)
   - [Startup & Runtime Lifecycle](#startup--runtime-lifecycle)
   - [Data Flow](#data-flow)
6. [Key Features](#key-features)
   - [TUI Plan Editor](#tui-plan-editor)
   - [Diff-Aware Editing](#diff-aware-editing)
   - [Knowledge Base (KB)](#knowledge-base-kb)
   - [KB CLI Commands](#kb-cli-commands)
   - [Web Search Agent](#web-search-agent)
   - [Step Caching](#step-caching)
   - [Persistent Embeddings](#persistent-embeddings)
   - [Cost Tracking & Budgets](#cost-tracking--budgets)
   - [Checkpoint & Resume](#checkpoint--resume)
   - [Git Integration](#git-integration)
   - [HTML Reports](#html-reports)
   - [Protected Files](#protected-files)
7. [Library API](#library-api)
8. [Plugin System](#plugin-system)
9. [Supported Languages](#supported-languages)
10. [Troubleshooting](#troubleshooting)
11. [External Tools over MCP](mcp.md) — separate guide

---

## Architecture

### Agent Pipeline

AgentChanti runs a sequential pipeline of four specialized agents. Each extends the `Agent` base class and calls `self.llm_client.generate_response(prompt)`.

| Agent | Role | What It Does |
|-------|------|--------------|
| **Planner** | Software Architect | Breaks the task into numbered, actionable steps with dependency info |
| **Coder** | Senior Developer | Writes clean, idiomatic code for each step |
| **Reviewer** | Code Reviewer | Checks code for bugs, style issues, and correctness |
| **Tester** | QA Engineer | Generates and runs unit tests to verify the code works |
| **Search** | Research Assistant | Performs web searches for latest docs, error fixes, and best practices |

The pipeline is orchestrated from two entry points:
- **CLI path**: `orchestrator/cli.py:main()` — parses args, builds agents, runs the pipeline
- **Library path**: `api.py:run_task()` — programmatic entry point returning `TaskResult`

Both share the same execution engine in `orchestrator/pipeline.py`.

### Execution Pipeline

```
                    +-----------+
    Your Task ----->|  Planner  |-----> Step-by-step plan
                    +-----------+
                          |
              [Plan Approval / TUI Editor]
                          |
              +-----------+-----------+
              |           |           |
         +--------+  +--------+  +--------+
         | Step 1 |  | Step 2 |  | Step 3 |   (parallel if independent)
         +--------+  +--------+  +--------+
              |
     +--------+--------+
     |                  |
 +-------+        +----------+
 | Coder |------->| Reviewer |-----> Pass? Move on
 +-------+   ^    +----------+       Fail? Retry with feedback
              |
              +--- up to 3 retries
              |
     (still failing?)
              |
     +------------------+
     | Failure Diagnosis |-----> Diagnose root cause
     +------------------+        Apply fix, retry
              |
     +------------------+
     |     Tester       |-----> Generate tests
     +------------------+        Run tests
              |                  Fix code if tests fail
         [Checkpoint]            (saved after each step)
              |
     +------------------+
     |   HTML Report    |-----> Self-contained report
     +------------------+
```

**Detailed flow:**

1. **Scan** — Reads your project structure and key files
2. **Knowledge** — Loads learnings from previous runs and KB context
3. **Plan** — Planner agent creates numbered steps with dependency info
4. **Approve** — You review the plan (approve / TUI edit / text edit / replan)
5. **Wave Building** — Steps are grouped into dependency waves for parallel execution (via `build_step_waves()`)
6. **Execute** — Each step is classified and executed by type
7. **Diagnose** — If a step fails after retries, the LLM analyzes why and applies a fix
8. **Checkpoint** — Progress is saved after each successful step
9. **Learn** — Extracts patterns and conventions from the run
10. **Report** — Generates an HTML report with stats, diffs, and step breakdown
11. **Git** — On completion, offers to commit; on failure, offers to rollback

### Step Classification & Handling

Each step is classified via LLM into one of these types (`classification.py:_classify_step()`):

| Type | Handler | What Happens |
|------|---------|--------------|
| **CMD** | `_handle_cmd_step()` | Extracts and runs a shell command via `Executor.run_command()` |
| **CODE** | `_handle_code_step()` | Coder writes code -> Reviewer checks -> retry loop (up to 3x) -> diagnosis on failure |
| **TEST** | `_handle_test_step()` | Tester generates tests -> runs them -> Coder fixes failures |
| **IGNORE** | skipped | Non-actionable steps (meta-comments, summaries) |
| **PLUGIN** | custom handler | Matched to registered plugin via `can_handle()` |

### Failure Diagnosis

**External service failures** (diagnosis skipped — not fixable by code):
- MongoDB (27017), PostgreSQL (5432), MySQL (3306), Redis (6379), RabbitMQ (5672), Elasticsearch (9200)
- Generic connection refused / timeout patterns

**System-level issues** (diagnosis skipped — require manual setup):
- Missing runtimes: Python, Node.js, Java, Ruby, .NET, Docker
- Missing package managers: pip, npm, maven, gradle

**Code bugs** (diagnosis runs, up to 2 retries):
1. LLM analyzes error + code context
2. LLM proposes a fix
3. Fix is applied to file memory
4. Step is re-run
5. If still failing: next retry or halt

---

## CLI Reference

### All Options

```bash
agentchanti "<task description>" [options]
```

**Core:**

| Flag | Description | Default |
|------|-------------|---------|
| `"task"` | The coding task to perform (positional, required) | — |
| `--prompt-from-file FILE` | Read task description from a text file | — |

**Provider & Model:**

| Flag | Description | Default |
|------|-------------|---------|
| `--provider` | LLM provider: `ollama`, `lm_studio`, `openai`, `gemini`, `anthropic` | `lm_studio` |
| `--model` | Model name to use | `deepseek-coder-v2-lite-instruct` |
| `--embed-model` | Embedding model name | `nomic-embed-text` |
| `--language` | Override auto-detected language (e.g. `python`, `javascript`) | auto-detect |

**Feature Toggles:**

| Flag | Description | Default |
|------|-------------|---------|
| `--no-embeddings` | Disable semantic embeddings | off |
| `--no-stream` | Disable streaming responses | off |
| `--no-git` | Disable git checkpoint/rollback | off |
| `--no-diff` | Disable diff preview before writing files | off |
| `--no-cache` | Disable step-level caching | off |
| `--clear-cache` | Clear step cache before running | off |
| `--no-knowledge` | Disable project knowledge base | off |
| `--no-search` | Disable web search agent for planning and diagnosis | off |
| `--no-kb` | Disable KB context injection (debugging) | off |
| `--report` / `--no-report` | Enable/disable HTML report generation | on |

**Execution Mode:**

| Flag | Description | Default |
|------|-------------|---------|
| `--auto` | Non-interactive mode: auto-approve plan, skip all prompts | off |
| `--resume` | Force resume from last checkpoint | off |
| `--fresh` | Ignore any existing checkpoint and start fresh | off |

**Configuration:**

| Flag | Description | Default |
|------|-------------|---------|
| `--config` | Path to `.agentchanti.yaml` config file | auto-discover |
| `--generate-yaml` / `--generate-config` | Generate a `.agentchanti.yaml` file with current settings and exit | off |

### Examples

```bash
# Simple Python script
agentchanti "Create a Python script that reads a CSV and generates a bar chart"

# Web application with Ollama
agentchanti "Build a Flask REST API with CRUD" --provider ollama --model deepseek-coder-v2:16b

# Using OpenAI
OPENAI_API_KEY="sk-..." agentchanti "Build a CLI tool" --provider openai --model gpt-4o-mini

# Using Google Gemini
GEMINI_API_KEY="..." agentchanti "Build a REST API" --provider gemini --model gemini-2.5-flash

# Using Anthropic Claude
ANTHROPIC_API_KEY="sk-ant-..." agentchanti "Build a CLI tool" --provider anthropic --model claude-sonnet-4

# JavaScript / Node.js project
agentchanti "Create an Express.js REST API with JWT auth" --language javascript

# Working on existing project (auto-scans directory)
cd my-project/ && agentchanti "Add input validation to all API endpoints"

# Non-interactive mode (CI/scripts)
agentchanti "Generate unit tests for all modules" --auto --no-git --no-report

# Read task from file
agentchanti --prompt-from-file task.txt --provider ollama --model codellama:13b

# Resume a failed run
agentchanti "same task" --resume

# Start fresh, clearing cache
agentchanti "Refactor the database layer" --fresh --clear-cache

# Generate a configuration file
agentchanti --generate-yaml
agentchanti --provider openai --model gpt-4o-mini --generate-yaml
```

---

## Configuration

### Priority Order

Settings are resolved in this priority (highest first):
1. **CLI arguments**
2. **Environment variables**
3. **`.agentchanti.yaml`** (project root, then home directory)
4. **Built-in defaults**

### YAML Config File

Create `.agentchanti.yaml` in your project root or home directory. Use `agentchanti --generate-yaml` to generate one with defaults.

```yaml
# ── General ─────────────────────────────────────────────
provider: lm_studio              # ollama | lm_studio | openai | gemini | anthropic
model: deepseek-coder-v2-lite-instruct
context_window: 8192
stream: true
budget_limit: 5.0                # halt if cost exceeds $5.00 (0 = unlimited)
planner_context_chars: 6000

# ── Service URLs ────────────────────────────────────────
ollama_base_url: "http://localhost:11434/api/generate"
lm_studio_base_url: "http://localhost:1234/v1"

# ── Cloud Provider API Keys ────────────────────────────
openai:
  api_key: "sk-your-key-here"
  base_url: "https://api.openai.com/v1"

gemini:
  api_key: "your-gemini-api-key"
  base_url: "https://generativelanguage.googleapis.com/v1beta"

anthropic:
  api_key: "sk-ant-your-key-here"
  base_url: "https://api.anthropic.com/v1"

# ── Embeddings ──────────────────────────────────────────
embedding_model: nomic-embed-text
embedding_top_k: 5
embedding_cache_dir: .agentchanti    # SQLite cache location

# ── Per-Agent Model Overrides ───────────────────────────
models:
  planner: deepseek-coder-v2:16b     # smarter model for planning
  coder: qwen2.5-coder:7b            # fast model for coding
  reviewer: deepseek-coder-v2:16b    # smarter model for reviews
  tester: qwen2.5-coder:7b           # fast model for tests

# ── Custom Prompt Suffixes ──────────────────────────────
prompts:
  planner_suffix: "Focus on small, incremental steps."
  coder_suffix: "Always use type hints. Follow PEP 8."
  reviewer_suffix: "Check for SQL injection and XSS."
  tester_suffix: "Use pytest fixtures. Aim for 90% coverage."

# ── Web Search ──────────────────────────────────────────
search_enabled: true
search_provider: duckduckgo          # duckduckgo | google | bing
search_api_key: ""
search_api_url: ""
search_max_results: 3
search_max_page_chars: 3000

# ── Knowledge Base (KB) ────────────────────────────────
kb:
  enabled: true
  max_context_tokens: 4000
  auto_index_on_start: true
  watcher_debounce_seconds: 1.0
  verbose_logging: false

kb_registry_owner: udaykanthr
kb_registry_repo: agentchanti-kb-registry
kb_registry_auto_update: true

# ── Diff-Aware Editing ─────────────────────────────────
editing:
  diff_mode: true
  min_confidence_threshold: 0.60
  context_lines: 5
  fuzzy_match_window: 3
  validate_syntax_after_patch: true
  track_metrics: true
  fallback_on_syntax_error: true
  chunk_mode: true
  slim_context: true
  reviewer_diff_mode: true
  max_chunk_files: 3

# ── Step Caching ────────────────────────────────────────
step_cache_ttl_hours: 24

# ── HTML Reports ────────────────────────────────────────
report_dir: .agentchanti/reports

# ── Checkpoint ──────────────────────────────────────────
checkpoint_file: .agentchanti_checkpoint.json

# ── LLM Behavior ───────────────────────────────────────
llm_max_retries: 3
llm_retry_delay: 2.0
max_output_tokens: 16384         # ceiling per reply, not a spend
planner_max_output_tokens: 32768 # floored at max_output_tokens

# ── Custom Pricing (per 1M tokens) ─────────────────────
pricing:
  gpt-4o: {input: 2.50, output: 10.00}
  gpt-4o-mini: {input: 0.15, output: 0.60}
  gemini-2.5-flash: {input: 0.15, output: 0.60}
  gemini-2.5-pro: {input: 1.25, output: 10.00}
  claude-sonnet-4: {input: 3.00, output: 15.00}
  claude-haiku-4: {input: 0.80, output: 4.00}

# ── Plugins ─────────────────────────────────────────────
plugins:
  - my_package.plugins.LintPlugin
  - my_package.plugins.DeployPlugin
```

### Tuning for local small models and small tasks

The defaults are sized for a cloud model on a large task. A local 7B–14B
served by Ollama or LM Studio has a much smaller context and no hidden
reasoning channel, so a different set is better — and three of these
settings have been measured doing damage when left at the wrong value.

| Setting | Default | Local small model | Why |
|---|---|---|---|
| `context_window` | `8192` | **match what the server loaded** | AgentChanti never sends this to the server; it budgets prompts with it (`CONTEXT_WINDOW * 0.8` for CODE-step context, `* 0.3` for slim context). Set higher than the loaded context and it builds prompts the model cannot hold. |
| `max_output_tokens` | `16384` | `1024`–`4096` for small tasks | A ceiling, not a spend — a reply that fits costs the same. Lowering it only helps by bounding a runaway local model. See the warning below before using it with a cloud model. |
| `planner_max_output_tokens` | `32768` | `8192` | Floored at `max_output_tokens`, so lowering that alone does not lower this. A plan cut at the cap is **discarded and regenerated**, so this must leave room inside the loaded context. |
| `agent_loop_max_turns` | `8` | `8`–`10` | Each turn re-sends the conversation. A small model needing more turns is usually a sign the step is too large, not that the budget is. |
| `review_mode` | `full` | `full` | Cheap locally — there is no per-token bill. |

A local 12B on a 20k context, for a single-file task:

```yaml
provider: lm_studio
model: your-local-model
context_window: 20000            # whatever the server is loaded with
max_output_tokens: 1024
planner_max_output_tokens: 8192
agent_loop: true
agent_loop_max_turns: 10
```

> **Do not carry `max_output_tokens: 1024` over to a cloud model.** On a
> provider that bills hidden reasoning against the output budget (OpenAI
> `gpt-5.x` with `reasoning_effort`, Anthropic extended thinking) the cap
> bounds reasoning *and* answer together. Measured on `gpt-5.6-terra` at
> `reasoning_effort: high`: 521 completion tokens billed and **empty
> text**, three identical retries, then the step died — at the 16384
> default. The client's reasoning-burn detector treats a cap hit with
> under 25% visible output as a burn, which at 1024 is 256 tokens, so a
> high-effort model trips it on nearly every call. This matters most for
> `models.escalation`, which is the last resort before a step fails.

#### Context length is a load-time setting, and getting it wrong is not a clean error

The context length that matters is the one **the server loaded the model
with**, not `context_window` in this file. Ask for more than the machine
can hold and llama.cpp does not refuse — it allocates a KV cache that
does not fit, and the model emits garbage from the first token.

Measured 2026-10-22 on `gemma-4-12b-it-qat` in LM Studio, loaded at a
120k context on a machine that could not hold the cache:

```
prompt: "Say the single word: hello"     (29 prompt tokens)
output: '<unused24><unused24><unused24>...'   (every token, at temp 0.1 and 1.0)
        0.6 tokens/sec
```

`<unused24>` is a reserved slot in Gemma's vocabulary. Reloading the same
model at a 20k context fixed it outright — 22 t/s, `truncated = 0`, zero
graph reallocations, and coherent output. Nothing about the prompt, the
sampler or the output cap was involved: a 29-token prompt failed, and the
output was identical at two temperatures.

So if a local model produces repeated special tokens or one repeated
word, **lower the context length at load time and reload** before
suspecting the model file or the client. A prompt-length problem gets
worse with longer prompts; this one does not care.

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| **Core** | | |
| `PROVIDER` | `lm_studio` | LLM provider override |
| `DEFAULT_MODEL` | `deepseek-coder-v2-lite-instruct` | Default model name |
| `CONTEXT_WINDOW` | `8192` | Model context window size (tokens) |
| `STREAM_RESPONSES` | `true` | Enable/disable streaming |
| `BUDGET_LIMIT` | `0.0` | Cost limit in USD (0 = unlimited) |
| `PLANNER_CONTEXT_CHARS` | `6000` | Max chars for planner context |
| **Service URLs** | | |
| `OLLAMA_BASE_URL` | `http://localhost:11434/api/generate` | Ollama API endpoint |
| `LM_STUDIO_BASE_URL` | `http://localhost:1234/v1` | LM Studio API endpoint |
| `OPENAI_API_KEY` | — | API key for OpenAI-compatible providers |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI API base URL |
| `GEMINI_API_KEY` | — | API key for Google Gemini |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta` | Gemini API base URL |
| `ANTHROPIC_API_KEY` | — | API key for Anthropic Claude |
| `ANTHROPIC_BASE_URL` | `https://api.anthropic.com/v1` | Anthropic API base URL |
| **Embeddings** | | |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model name |
| `EMBEDDING_TOP_K` | `5` | Number of files to retrieve for context |
| `EMBEDDING_CACHE_DIR` | `.agentchanti` | Directory for persistent embedding cache |
| **Search** | | |
| `SEARCH_ENABLED` | `true` | Enable web search agent |
| `SEARCH_PROVIDER` | `duckduckgo` | Search provider (duckduckgo, google, bing) |
| `SEARCH_API_KEY` | — | API key for search provider |
| `SEARCH_API_URL` | — | Custom search API URL |
| `SEARCH_MAX_RESULTS` | `3` | Max search results per query |
| `SEARCH_MAX_PAGE_CHARS` | `3000` | Max chars fetched per page |
| **Knowledge Base** | | |
| `KB_ENABLED` | `true` | Enable KB context injection |
| `KB_MAX_CONTEXT_TOKENS` | `4000` | Max tokens for KB context |
| `KB_AUTO_INDEX_ON_START` | `true` | Auto-index on startup |
| `KB_WATCHER_DEBOUNCE_SECONDS` | `1.0` | File watcher debounce delay |
| `KB_VERBOSE_LOGGING` | `false` | Enable verbose KB logging |
| `KB_REGISTRY_OWNER` | `udaykanthr` | GitHub registry owner |
| `KB_REGISTRY_REPO` | `agentchanti-kb-registry` | GitHub registry repo |
| `KB_REGISTRY_AUTO_UPDATE` | `true` | Auto-update global KB from registry |
| **Editing** | | |
| `EDITING_DIFF_MODE` | `true` | Enable diff-aware editing |
| `EDITING_MIN_CONFIDENCE` | `0.60` | Min confidence for fuzzy matching |
| `EDITING_CONTEXT_LINES` | `5` | Context lines around edits |
| `EDITING_FUZZY_MATCH_WINDOW` | `3` | Fuzzy match search window |
| `EDITING_VALIDATE_SYNTAX` | `true` | Validate syntax after patching |
| `EDITING_TRACK_METRICS` | `true` | Track edit success metrics |
| `EDITING_FALLBACK_ON_SYNTAX_ERROR` | `true` | Fallback to full rewrite on syntax error |
| `EDITING_CHUNK_MODE` | `true` | Enable chunk-based editing for large files |
| `EDITING_SLIM_CONTEXT` | `true` | Minimize context sent to LLM |
| `EDITING_REVIEWER_DIFF_MODE` | `true` | Send diffs to reviewer instead of full files |
| `EDITING_MAX_CHUNK_FILES` | `3` | Max files per chunk edit |
| **Other** | | |
| `REPORT_DIR` | `.agentchanti/reports` | HTML report output directory |
| `STEP_CACHE_TTL_HOURS` | `24` | Step cache TTL in hours |
| `LLM_MAX_RETRIES` | `3` | Max retries on LLM failure |
| `LLM_RETRY_DELAY` | `2.0` | Base delay (seconds) between retries |
| `CHECKPOINT_FILE` | `.agentchanti_checkpoint.json` | Checkpoint file path |

---

## LLM Provider Setup

### Prerequisites

- **Python 3.10+** ([python.org](https://www.python.org/downloads/))
- **Git** ([git-scm.com](https://git-scm.com/))

- A local LLM server **or** a cloud API key (see providers below)

AgentChanti supports five LLM providers. Choose one or configure multiple.

### Ollama

Easiest way to run LLMs locally.

1. Install from [ollama.com](https://ollama.com)
2. Pull a model:
   ```bash
   ollama pull deepseek-coder-v2:16b   # 16GB+ RAM/VRAM
   ollama pull qwen2.5-coder:7b        # 8GB RAM/VRAM
   ollama pull nomic-embed-text         # embedding model (optional)
   ```
3. Start server: `ollama serve`
4. Run:
   ```bash
   agentchanti "task" --provider ollama --model deepseek-coder-v2:16b
   ```

### LM Studio

GUI-based local LLM server with OpenAI-compatible API.

1. Download from [lmstudio.ai](https://lmstudio.ai)
2. Load a model and click **Start Server** (Local Server tab)
3. Run (LM Studio is the default provider):
   ```bash
   agentchanti "task"
   ```

### OpenAI & Cloud Providers

Works with any OpenAI-compatible API (OpenAI, Groq, Together.ai, etc.).

```bash
export OPENAI_API_KEY="sk-your-key-here"
agentchanti "task" --provider openai --model gpt-4o-mini
```

Or configure in `.agentchanti.yaml`:
```yaml
openai:
  api_key: "sk-your-key-here"
  base_url: "https://api.openai.com/v1"  # or Groq, Together.ai, etc.
```

**Example with Groq:**
```bash
export OPENAI_API_KEY="gsk_your-groq-key"
export OPENAI_BASE_URL="https://api.groq.com/openai/v1"
agentchanti "task" --provider openai --model llama-3.1-70b-versatile
```

### Google Gemini

Native Gemini REST API support.

```bash
export GEMINI_API_KEY="your-gemini-api-key"
agentchanti "task" --provider gemini --model gemini-2.5-flash
```

Or configure in `.agentchanti.yaml`:
```yaml
gemini:
  api_key: "your-gemini-api-key"
  base_url: "https://generativelanguage.googleapis.com/v1beta"
```

Get an API key from [Google AI Studio](https://aistudio.google.com/). Gemini also supports embeddings via `text-embedding-004`.

### Anthropic Claude

Native Anthropic Messages API support.

```bash
export ANTHROPIC_API_KEY="sk-ant-your-key-here"
agentchanti "task" --provider anthropic --model claude-sonnet-4
```

Or configure in `.agentchanti.yaml`:
```yaml
anthropic:
  api_key: "sk-ant-your-key-here"
  base_url: "https://api.anthropic.com/v1"
```

Get an API key from the [Anthropic Console](https://console.anthropic.com/). Anthropic does not provide an embedding API — use `--no-embeddings` or configure a different provider for embeddings.

### Embedding Models

Embeddings enable smarter file retrieval for context. Cached in SQLite (`.agentchanti/embeddings.db`).

```bash
# Ollama:
ollama pull nomic-embed-text

# Disable:
agentchanti "task" --no-embeddings
```

---

## RAG Architecture

AgentChanti implements a **4-phase Retrieval-Augmented Generation (RAG)** system that dynamically injects relevant context into every LLM prompt. This allows agents to understand your codebase, recall error fixes, and follow project-specific conventions without you manually providing context.

### Overview

```
┌──────────────────────────────────────────────────────────────┐
│                     Your Coding Task                         │
└──────────────────┬───────────────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────────┐
│  Phase 1: Code Graph        Tree-sitter AST parsing          │
│  ───────────────────        Classes, functions, imports,      │
│                             call edges → NetworkX graph       │
├──────────────────────────────────────────────────────────────┤
│  Phase 2: Semantic KB       Embed symbols → SQLite vectors   │
│  ────────────────────       Cosine similarity search          │
│                             Graph-enriched results            │
├──────────────────────────────────────────────────────────────┤
│  Phase 3: Global KB         Error-fix dictionary (regex)     │
│  ──────────────────         Coding patterns, ADRs             │
│                             Behavioral instructions           │
├──────────────────────────────────────────────────────────────┤
│  Phase 4: Context Builder   Intent detection (error/review)  │
│  ────────────────────────   Retrieve → rank → budget (4000t) │
│                             Inject into agent prompt          │
└──────────────────┬───────────────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────────┐
│              Planner / Coder / Reviewer / Tester             │
└──────────────────────────────────────────────────────────────┘
```

### Phase 1: Code Graph

**Files:** `kb/local/graph.py`, `kb/local/parser.py`, `kb/local/indexer.py`, `kb/local/manifest.py`

Tree-sitter parses your source files into an AST and extracts structured symbols:

| Extracted | Details |
|-----------|---------|
| **Classes** | Name, line range, docstring, base classes |
| **Functions/Methods** | Name, parameters, return type, docstring, parent class |
| **Variables** | Name, type hint, scope (module/class/function) |
| **Imports** | Module names and aliases |
| **Function Calls** | Call sites within functions |

**Supported languages:** Python, JavaScript, TypeScript, Java, C, C++, Go, Rust, Ruby, PHP, C#.

These symbols are assembled into a **NetworkX directed multi-graph** with five node types (`FILE`, `MODULE`, `CLASS`, `FUNCTION`, `VARIABLE`) and six edge types (`CONTAINS`, `CALLS`, `INHERITS`, `IMPORTS`, `REFERENCES`, `OVERRIDES`).

**Key graph operations:**

| Method | What It Does |
|--------|-------------|
| `get_related_symbols(name, depth)` | Returns 1-hop neighbors of a symbol |
| `impact_analysis(file_path)` | Finds all downstream dependents of a file |
| `add_parsed_file(parsed)` | Idempotent: adds/updates a file's symbols in the graph |

**Indexing pipeline:**
- **Full index** (`Indexer.full_index()`): Walks the project (respecting `.gitignore`), parses every supported file, builds the graph, persists to `graph.pkl` + `index.db` + `graph_meta.json`.
- **Incremental index** (`Indexer.update_file(path)`): Hash-based change detection. Only re-parses files whose content hash differs from the stored hash.

**Storage location:** `.agentchanti/kb/local/`

```
.agentchanti/kb/local/
├── graph.pkl           # Pickled NetworkX DiGraph
├── index.db            # SQLite manifest (files, symbols, hashes)
├── graph_meta.json     # Metadata (last_indexed, file_count, symbol_count)
└── vectors.db          # Phase 2: SQLite vector store
```

### Phase 2: Local Semantic KB

**Files:** `kb/local/embedder.py`, `kb/local/sqlite_vector_store.py`, `kb/local/searcher.py`

Converts code symbols into vector embeddings for natural-language search.

**Symbol chunking:** Each function and class from the Phase 1 graph becomes a `SymbolChunk` — a formatted text block containing the symbol's language, file path, signature, docstring, and body code. Each chunk receives a deterministic UUID5 ID (`{file_path}:{symbol_name}:{line_start}`) for idempotent upserts.

**Embedding generation:**
- Processed in batches of 100
- Concurrency is throttled for local LLMs (max_workers=1 for Ollama/LM Studio to avoid KV cache thrashing; max_workers=5 for cloud APIs)
- Up to 3 retries with exponential backoff on API errors

**Vector storage:** Zero-config SQLite backend (`sqlite_vector_store.py`):

```sql
CREATE TABLE vectors (
    point_id TEXT PRIMARY KEY,
    vector   BLOB NOT NULL,
    payload  TEXT NOT NULL DEFAULT '{}'
);
```

Payload contains: `file`, `language`, `symbol_type`, `symbol_name`, `parent_class`, `line_start`, `line_end`, `last_modified`, `loc`.

**Search:** Cosine similarity computed with NumPy (fallback: pure Python). Supports payload-based filtering on language, symbol type, and file path.

**Semantic search pipeline** (`Searcher.search(query, filters, top_k)`):

1. Embed the natural-language query using the same model/provider as stored vectors
2. Fetch `top_k * 2` candidates from vector store with cosine similarity
3. Apply payload filters (language, symbol_type, file path)
4. Deduplicate by `(file, symbol_name, line_start)`
5. **Graph enrichment**: For each result, call `graph.get_related_symbols(name, depth=1)` to add 1-hop neighbors from Phase 1
6. **Fallback**: If the vector store is unavailable or empty, falls back to keyword-based graph search

**Search result:**

```python
@dataclass
class SearchResult:
    symbol_name: str
    symbol_type: str       # "function" | "method" | "class"
    file: str
    line_start: int
    line_end: int
    code_snippet: str      # Actual source lines
    score: float           # Cosine similarity (0-1)
    related_symbols: list  # 1-hop graph neighbors
```

### Phase 3: Global KB

**Files:** `kb/global_kb/store.py`, `kb/global_kb/error_dict.py`, `kb/global_kb/seeder.py`

A pre-bundled knowledge base of error patterns, coding best practices, and behavioral instructions.

**Error dictionary** (`error_dict.py`):

```sql
CREATE TABLE errors (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    error_type    TEXT NOT NULL,
    language      TEXT NOT NULL,
    pattern       TEXT NOT NULL,      -- Regex pattern
    cause         TEXT,
    fix_template  TEXT NOT NULL,
    severity      TEXT DEFAULT 'error',
    tags          TEXT,               -- Comma-separated
    source        TEXT DEFAULT 'core'
);
```

Lookup strategy (in priority order):
1. **Exact match** on `error_type`
2. **Regex pattern match** on the error message
3. **Fuzzy tag match** on error components

Pre-seeded with common errors for Python, JavaScript, TypeScript, Java, Go, Rust, and C#.

**Global vector store** (`store.py`): Stores and searches over four categories of knowledge:
- **Patterns** — Best practices, design patterns, architectural guidance
- **ADRs** — Architecture Decision Records
- **Docs** — General documentation
- **Behavioral** — Agent instructions injected into every step

**Storage:** `.agentchanti/kb/global_kb/core/global_kb.db` (SQLite)

**Seeding:** Automatically populated on first run via `KBStartupManager`. Markdown documents (with frontmatter: title, category, language, tags) are chunked, embedded, and stored in the global vector store.

**Registry updates:** The global KB can be updated from a GitHub registry (`agentchanti-kb-registry`) via `agentchanti kb update`.

### Phase 4: Context Assembly

**Files:** `kb/context_builder.py`

The `ContextBuilder` is the single entry point that orchestrates all retrieval and produces the final context block injected into LLM prompts.

**Intent detection:** The step description is scanned for keywords to determine which KB layers to activate:

| Intent | Trigger Keywords | KB Layers Activated |
|--------|-----------------|-------------------|
| **Error** | error, exception, failed, traceback, bug, fix, debug, crash | Error dictionary (Phase 3) |
| **Review** | review, refactor, improve, clean, optimize, pattern, quality | Global patterns (Phase 3) |
| **Default** | (always) | Local semantic search (Phase 2), graph expansion (Phase 1), behavioral instructions (Phase 3) |

**Assembly pipeline** (`ContextBuilder.build_context(task, current_file, max_tokens)`):

1. Detect intent from task description
2. **Semantic search** (Phase 2): Query vector store with the task description (top_k=8)
3. **Graph expansion** (Phase 1): For top 3 results, extract 1-hop related symbols
4. **Error lookup** (Phase 3): If error intent detected, query error dictionary
5. **Global patterns** (Phase 3): If review intent detected, semantic search over global KB (top_k=3)
6. **Behavioral instructions** (Phase 3): Always included

**Token budget management** (default: 4000 tokens): Results are trimmed by priority (highest = last to trim):

1. Behavioral instructions (highest priority)
2. Error fixes
3. Local symbols (top 3)
4. Global patterns
5. Related symbols
6. Local symbols (remaining)

**Formatted output injected into prompts:**

```
=== KNOWLEDGE BASE CONTEXT ===

[BEHAVIORAL INSTRUCTIONS]
... (behavioral docs)

[RELEVANT CODE FROM THIS PROJECT]
File: path/to/file.py (lines 10-30)
... (code snippet)
Related: symbol1, symbol2, ...

[ERROR FIX PATTERNS]
Error: AttributeError
Cause: ...
Fix: ...

[CODING PATTERNS]
Title: ...
Content: ...

=== END KNOWLEDGE BASE CONTEXT ===
```

**Relevant file selection** (`ContextBuilder.get_relevant_files()`): Used by the Coder agent to identify which files to focus on. Combines semantic search results, graph impact analysis on changed files, and graph expansion — then sorts by score and returns top-k.

### Project Orientation

**File:** `kb/project_orientation.py`

Detects the project "DNA" once per session and caches the result as a `ProjectProfile`:

| Detected Property | Sources |
|------------------|---------|
| Language | Config files (`package.json`, `pyproject.toml`, `go.mod`, etc.), Phase 1 graph distribution, filesystem patterns |
| Framework | React, Next.js, Vue, Flask, Django, FastAPI, Spring, etc. |
| Source/Test roots | Directory structure analysis |
| Test framework | Jest, Vitest, pytest, unittest, etc. |
| Entry points | `main.py`, `index.ts`, `App.tsx`, etc. |

The profile is formatted as a **mandatory grounding block** prepended to every LLM prompt:

```
=== PROJECT CONTEXT (read carefully before acting) ===

Project: my-app v1.0.0
Language: typescript
Framework: nextjs

DIRECTORY STRUCTURE (CRITICAL — always use these paths):
  Project root:  /path/to/project
  Source files:   /path/to/project/src
  Test files:    /path/to/project/__tests__
  Entry points:  src/index.tsx

COMMANDS:
  Run tests:  npm run test

TEST FRAMEWORK: jest, vitest

STRICT RULES — you MUST follow these:
  1. NEVER create files outside /path/to/project/src unless explicitly told to.
  2. ALL new source files must use .ts or .tsx extension.
  3. ALL test files must use the project's test framework: jest, vitest.
  4. NEVER use a different language. This is a typescript project.

=== END PROJECT CONTEXT ===
```

### Startup & Runtime Lifecycle

**Startup** (`kb/startup.py`): The `KBStartupManager` runs at CLI launch and makes smart decisions to minimize startup time:

| Condition | Action | Latency Target |
|-----------|--------|---------------|
| Global KB missing | Seed all (one-time) | Blocking |
| No local index + blank project | Skip (RuntimeWatcher handles) | < 10ms |
| No local index + files exist | Full index + embed | Blocking |
| 0 files changed | Nothing | < 10ms |
| 1-50 files changed | Incremental update | Background |
| > 50 files or > 60min stale | Full re-index | Background |

**Runtime Watcher** (`kb/runtime_watcher.py`): A daemon thread that monitors file changes during agent execution:

- **Incremental mode** (existing project): Watches for file changes via `watchdog`, triggers `Indexer.update_file()` + re-embed for each changed file
- **Creation mode** (blank/new project): Watches for the first file creation, then triggers a full index and switches to incremental mode
- **Debouncing**: 1-second default debounce to avoid rapid re-indexing on editor auto-saves

### Data Flow

End-to-end flow showing how RAG integrates into the agent pipeline:

```
1. CLI Start
   └─→ KBStartupManager.run()
       ├─→ Seed global KB (if first run)
       ├─→ Full/incremental local index (if needed)
       └─→ Start RuntimeWatcher (background daemon)

2. Pipeline Initialization
   └─→ ContextBuilder created with project_root + llm_client
       └─→ Lazy-loads Phase 1 graph + Phase 2 searcher

3. Project Orientation
   └─→ ProjectOrientation.get_profile()
       └─→ Detect language, framework, test runner, directories
       └─→ Cache ProjectProfile for session

4. Per-Step Execution
   └─→ For each step in the plan:
       ├─→ Prepend ProjectProfile grounding block
       ├─→ ContextBuilder.build_context(step_text)
       │   ├─→ Phase 2: Semantic search over local vectors
       │   ├─→ Phase 1: Graph expansion (1-hop neighbors)
       │   ├─→ Phase 3: Error lookup (if error intent)
       │   ├─→ Phase 3: Global patterns (if review intent)
       │   ├─→ Phase 3: Behavioral instructions (always)
       │   └─→ Token budget trimming (4000 tokens)
       ├─→ Inject formatted context into agent prompt
       └─→ Call Planner / Coder / Reviewer / Tester

5. Runtime Updates
   └─→ RuntimeWatcher detects file changes
       └─→ Incremental re-index + re-embed (background)
       └─→ Next step sees updated context
```

**Key files reference:**

| Component | File | Purpose |
|-----------|------|---------|
| AST Parser | `kb/local/parser.py` | Tree-sitter extraction (11 languages) |
| Code Graph | `kb/local/graph.py` | NetworkX directed multi-graph |
| Indexer | `kb/local/indexer.py` | Full & incremental indexing |
| Manifest | `kb/local/manifest.py` | SQLite file/symbol tracking |
| Embedder | `kb/local/embedder.py` | Symbol embedding orchestrator |
| Vector Store | `kb/local/sqlite_vector_store.py` | SQLite cosine similarity search |
| Searcher | `kb/local/searcher.py` | Semantic search + keyword fallback |
| Error Dict | `kb/global_kb/error_dict.py` | Error-fix pattern lookup |
| Global Store | `kb/global_kb/store.py` | Global KB query interface |
| Seeder | `kb/global_kb/seeder.py` | Sample data population |
| Context Builder | `kb/context_builder.py` | Context assembly pipeline |
| Orientation | `kb/project_orientation.py` | Project profile detection |
| Startup | `kb/startup.py` | Smart initialization manager |
| Watcher | `kb/runtime_watcher.py` | File change monitoring |

---

## Key Features

### TUI Plan Editor

When the planner generates a plan, you can interactively edit it before execution:

| Key | Action |
|-----|--------|
| **Arrow keys** | Navigate steps |
| **e** | Edit a step's text |
| **d** | Delete a step |
| **a** | Add a new step |
| **Shift+K / Shift+J** | Reorder steps up/down |
| **Enter** | Approve and start execution |

Falls back to a text editor (notepad/vi) on unsupported terminals.

### Diff-Aware Editing

When enabled (`editing.diff_mode: true`), the Coder generates diffs instead of full file content. This reduces LLM context usage and improves accuracy on large files.

**Components:**
- **ScopeResolver** — Extracts code scopes (functions, classes) using tree-sitter
- **ContextSlicer** — Creates file slices with context lines around edits
- **DiffParser** — Parses LLM-generated diffs into structured patches
- **PatchApplier** — Applies patches with fuzzy matching and fallback
- **ChunkEditor** — Splits large files into chunks for per-chunk editing
- **Metrics** — Tracks edit success rates and confidence scores

Configure in `.agentchanti.yaml` under the `editing:` section.

### Knowledge Base (KB)

A four-phase system that provides context to agents:

**Phase 1: Code Graph** — Tree-sitter based AST parsing. Extracts classes, functions, imports, and definitions. Builds a symbol index for the project.

**Phase 2: Local Semantic KB** — Indexes code symbols using embeddings. Semantic search with file/directory filters for fast lookup during step execution.

**Phase 3: Global KB** — Error dictionary (maps error patterns to fixes), ADRs, language-specific patterns. Bundled with codebase + auto-updated from GitHub registry.

**Phase 4: Context Builder** — Single entry point for all KB injection. Called per-step to gather local symbols, related symbols, error fixes, global patterns, and behavioral instructions.

**Additional components:**
- **Project Orientation** — Detects project DNA (language, framework, package manager) and injects it as a grounding block in every LLM prompt
- **Runtime Watcher** — Monitors file changes during execution and triggers incremental indexing
- **Startup Manager** — Smart initialization with < 10ms target for common case

**Embedding:** The semantic layer (Phase 2) uses a local SQLite vector store for embeddings. No external services required.

### KB CLI Commands

The Knowledge Base is managed via the `agentchanti kb` subcommand.

```bash
agentchanti kb <command> [options]
```

#### Phase 1 — Local Code Graph

| Command | Description | Options |
|---------|-------------|---------|
| `kb index` | Full re-index of the current project | `--watch` — start file watcher after indexing |
| `kb status` | Show graph metadata summary | — |
| `kb query find-callers <name>` | Find all callers of a function/method | — |
| `kb query find-callees <name>` | Find all callees of a function/method | — |
| `kb query find-refs <name>` | Find all references to a symbol | — |
| `kb query impact <file_path>` | Show impact analysis for a file | — |
| `kb query symbol <name>` | Look up a symbol definition | — |

#### Phase 2 — Semantic Layer (requires Docker)

| Command | Description | Options |
|---------|-------------|---------|
| `kb embed` | Embed project symbols into the vector store | `--incremental` — only embed changed symbols |
| `kb search <query>` | Semantic search over the KB | `--top-k N` (default: 10), `--filter KEY=VALUE` |


#### Phase 3 — Global Knowledge Base

| Command | Description | Options |
|---------|-------------|---------|
| `kb seed` | Seed global KB with sample data (dev) | `--no-embed` — skip embedding step |
| `kb version` | Show current global KB version | — |
| `kb error-lookup <message>` | Look up error fixes in global KB | `--language` — filter by language |
| `kb global-search <query>` | Search the global knowledge base | `--category`, `--language`, `--top-k N` (default: 5) |
| `kb update` | Pull updates from GitHub registry | `--check` — check only, `--category` — specific category |

#### Health & Metrics

| Command | Description | Options |
|---------|-------------|---------|
| `kb health` | Show overall KB health report | `--json` — machine-readable output |
| `kb edit-stats` | Show DiffEdit performance statistics | `--last-n N` (default: 50) — recent edits to include |

#### Example Workflow

```bash
# First time: index the project and embed
agentchanti kb index
agentchanti kb embed

# Query the code graph
agentchanti kb query find-callers "run_task"
agentchanti kb query impact "agentchanti/api.py"

# Semantic search
agentchanti kb search "how does step classification work" --top-k 5

# Look up an error
agentchanti kb error-lookup "ModuleNotFoundError: No module named 'flask'" --language python

# Update global KB from registry
agentchanti kb update

# Check overall health
agentchanti kb health
```

### Web Search Agent

A non-LLM agent that performs web searches during planning and diagnosis phases.

- Fetches latest documentation, error fixes, and best practices
- Uses DuckDuckGo by default (also supports Google, Bing)
- Returns formatted search results and page excerpts
- Disable with `--no-search`

Configure in `.agentchanti.yaml`:
```yaml
search_enabled: true
search_provider: duckduckgo
search_max_results: 3
search_max_page_chars: 3000
```

### Step Caching

Hashes step inputs (step text + language + file memory) and caches LLM responses. Re-running the same task skips completed steps instantly.

- Cache location: `.agentchanti/cache/`
- Default TTL: 24 hours (configurable via `step_cache_ttl_hours`)
- Clear cache: `agentchanti "task" --clear-cache`
- Disable: `agentchanti "task" --no-cache`

### Persistent Embeddings

Project file embeddings are cached in a SQLite database (`.agentchanti/embeddings.db`). Unchanged files are never re-embedded, saving ~30s per run on large projects.

### Cost Tracking & Budgets

Monitors token usage and calculates costs for cloud providers.

- **Budget enforcement**: Set `budget_limit` in config. The system halts if exceeded.
- **Pricing**: Configured via the `pricing` dictionary in YAML. Default prices for common models are built-in.
- **Reporting**: Total cost is displayed in terminal output and HTML reports.

### Checkpoint & Resume

Saves progress after each successful step. Resume exactly where you left off after interruption.

**Checkpoint file** (`.agentchanti_checkpoint.json`):
- Stores: task, steps, completed step index, file memory, step results, language

**Usage:**
```bash
# Auto-detects checkpoint and prompts to resume
agentchanti "same task"

# Force resume
agentchanti "same task" --resume

# Start fresh, ignoring checkpoint
agentchanti "same task" --fresh
```

### Git Integration

Creates a safety net before execution.

- **Checkpoint branch**: `agentchanti/pre-{slug}-{timestamp}` created before execution
- **On success**: Offers to commit changes with message `AgentChanti: {task}`
- **On failure**: Offers to rollback to the checkpoint branch
- Disable with `--no-git`

### HTML Reports

Auto-generated after every run in `.agentchanti/reports/`. Contains:
- Task summary, token usage, and cost
- Step-by-step execution status with icons
- Colored unified diffs for all modified files
- Dark theme, self-contained HTML

Disable with `--no-report`.

### Protected Files

AgentChanti protects certain files from being overwritten:

**Lock files (never touched):**
- `package-lock.json`, `yarn.lock`, `pnpm-lock.yaml`
- `go.sum`, `Cargo.lock`, `Gemfile.lock`
- `composer.lock`, `Pipfile.lock`, `poetry.lock`

**Manifests (smart merge only — additive deps, no removals):**
- `package.json`, `requirements.txt`, `go.mod`, `Cargo.toml`, `Gemfile`

---

## Library API

Use AgentChanti programmatically for backend integration, CI pipelines, or custom tooling.

```python
from agentchanti import run_task, TaskResult

result: TaskResult = run_task(
    task="Create a Python CLI calculator",
    provider="ollama",
    model="deepseek-coder-v2:16b",
    language="python",
    auto=True,           # non-interactive (default for library)
    no_git=True,         # default for library use
)

print(f"Success: {result.success}")
print(f"Files written: {result.files_written}")
print(f"Plan steps: {result.plan_steps}")
print(f"Token usage: {result.token_usage}")
print(f"Log file: {result.log_file}")

if not result.success:
    print(f"Error: {result.error}")
```

### `run_task()` Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `task` | `str` | required | The coding task description |
| `provider` | `str` | `"lm_studio"` | LLM provider |
| `model` | `str \| None` | `None` | Model name (uses config default) |
| `embed_model` | `str \| None` | `None` | Embedding model name |
| `language` | `str \| None` | `None` | Override auto-detected language |
| `no_embeddings` | `bool` | `False` | Disable semantic embeddings |
| `no_git` | `bool` | `True` | Disable git integration |
| `no_kb` | `bool` | `False` | Disable KB context |
| `auto` | `bool` | `True` | Non-interactive mode |
| `config_path` | `str \| None` | `None` | Path to config file |
| `working_dir` | `str \| None` | `None` | Working directory for the task |

### `TaskResult` Fields

| Field | Type | Description |
|-------|------|-------------|
| `success` | `bool` | Whether the pipeline completed successfully |
| `files_written` | `list[str]` | Paths of all files created or modified |
| `plan_steps` | `list[str]` | The executed plan steps |
| `token_usage` | `dict` | Token counts (`total`, `prompt`, `completion`, `cost`) |
| `log_file` | `str` | Path to the detailed log file |
| `error` | `str \| None` | Error message if pipeline failed |

---

## Plugin System

Extend AgentChanti with custom step type handlers.

### Creating a Plugin

```python
from agentchanti.plugins import StepPlugin, PluginContext

class LintPlugin(StepPlugin):
    name = "LINT"

    def can_handle(self, step_text: str) -> bool:
        return "lint" in step_text.lower() or "format" in step_text.lower()

    def handle(self, step_text: str, ctx: PluginContext) -> tuple[bool, str]:
        success, output = ctx.executor.run_command("ruff check . --fix")
        return success, output if not success else ""
```

### `PluginContext` Fields

| Field | Type | Description |
|-------|------|-------------|
| `executor` | `Executor` | File I/O and command execution |
| `memory` | `FileMemory` | Thread-safe file tracking |
| `display` | `CLIDisplay` | Terminal UI access |
| `llm_client` | `Any` | LLM client for generating responses |
| `step_idx` | `int` | Current step index |
| `task` | `str` | Original task description |
| `language` | `str \| None` | Detected language |

### Registering Plugins

**Via config file:**
```yaml
plugins:
  - my_package.plugins.LintPlugin
  - my_package.plugins.DeployPlugin
```

**Via setuptools entry points:**
```toml
# pyproject.toml
[project.entry-points."agentchanti.plugins"]
lint = "my_package.plugins:LintPlugin"
```

---

## Supported Languages

AgentChanti auto-detects your project's language from file extensions and task keywords.

| Language | Test Framework | File Extensions | Task Keywords |
|----------|---------------|-----------------|---------------|
| Python | pytest | `.py` | flask, django, fastapi |
| JavaScript | Jest / Vitest | `.js`, `.jsx` | node, express, react |
| TypeScript | Jest / Vitest | `.ts`, `.tsx` | angular, nest |
| Go | go test | `.go` | golang, gin |
| Rust | cargo test | `.rs` | cargo, tokio |
| Java | mvn test | `.java` | spring, maven |
| Ruby | RSpec | `.rb` | rails, sinatra |
| C++ | — | `.cpp`, `.hpp` | — |
| C | — | `.c`, `.h` | — |
| C# | — | `.cs` | dotnet |
| Swift | — | `.swift` | — |
| Kotlin | — | `.kt` | — |
| PHP | — | `.php` | — |
| Scala | — | `.scala` | — |
| R | — | `.r`, `.R` | — |
| Lua | — | `.lua` | — |
| Bash | — | `.sh` | — |
| PowerShell | — | `.ps1` | — |

**Test runner auto-detection**: For JS/TS projects, AgentChanti checks for `vitest.config.*`, `jest.config.*`, and `package.json` devDependencies to select the correct runner.

Override with `--language`:
```bash
agentchanti "Build a REST API" --language go
```

---

## Troubleshooting

### "Connection refused" or "Connection error"
Your LLM server isn't running. Start Ollama (`ollama serve`) or LM Studio (Local Server tab → Start Server).

### Streaming errors / socket timeouts
```bash
agentchanti "task" --no-stream
```

### "Empty response" after retries
The model may be too small or the context overflowing. Try a larger model, increasing `context_window`, or `--no-embeddings`.

On a **cloud reasoning model** this usually means the opposite — the
output budget is too *small*. Hidden reasoning is billed against
`max_output_tokens`, so a low cap can be spent entirely on reasoning with
no visible text left; the log says `Response hit the output-token limit`
or reports a burn with few visible tokens. Raise `max_output_tokens` or
lower `reasoning_effort`. See
[Tuning for local small models and small tasks](#tuning-for-local-small-models-and-small-tasks).

### Local model returns repeated special tokens or one repeated word
Output like `<unused24><unused24>...`, `!!!!!!`, or one word forever is a
**load-time context problem**, not a prompt, sampler or client problem.
A context length the machine cannot hold gives llama.cpp a KV cache that
does not fit, and it produces garbage from the first token rather than
failing cleanly. Lower the context length in Ollama / LM Studio, reload
the model, and set `context_window` in `.agentchanti.yaml` to match.

Two things identify it quickly: generation is far slower than the model
should be, and a trivially short prompt fails the same way as a long one
at any temperature. Measured 2026-10-22 on a 12B at a 120k context —
0.6 t/s and pure `<unused24>` on a 29-token prompt; reloaded at 20k,
22 t/s and correct output.

### Authentication errors (OpenAI / Gemini / Anthropic)
Ensure your API key is set via environment variable or `.agentchanti.yaml`:
```bash
export OPENAI_API_KEY="sk-..."
export GEMINI_API_KEY="..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

### Anthropic: no embeddings
Anthropic doesn't offer an embedding API. Use `--no-embeddings` or configure a different provider's embedding model.

### Plan has too many / wrong steps
Use the plan approval prompt: **A** (approve), **E** (TUI editor), **T** (text editor), **R** (replan).

### Resuming a failed run
```bash
agentchanti "same task" --resume       # force resume
agentchanti "same task" --fresh        # start over
```

### Cache issues (stale results)
```bash
agentchanti "task" --clear-cache       # clear before running
agentchanti "task" --no-cache          # disable caching entirely
```

---

## Project Structure

```
agentchanti/
  agentchanti/
    agents/
      base.py                  # Agent base class with custom prompt suffix support
      planner.py               # PlannerAgent — creates step-by-step plans
      coder.py                 # CoderAgent — writes source code
      reviewer.py              # ReviewerAgent — reviews code quality
      tester.py                # TesterAgent — generates unit tests
      search.py                # SearchAgent — web search for docs and error fixes
    llm/
      base.py                  # LLMClient base with retry + streaming
      ollama.py                # Ollama HTTP client
      lm_studio.py             # LM Studio (OpenAI-compatible) client
      openai_client.py         # Cloud LLM client (any OpenAI-compatible API)
      gemini_client.py         # Google Gemini native API client
      anthropic_client.py      # Anthropic Claude native API client
    orchestrator/
      __init__.py              # Package init with backward-compatible exports
      cli.py                   # CLI entry point with argparse
      memory.py                # FileMemory — thread-safe file tracking
      classification.py        # Step classification (CMD/CODE/TEST/IGNORE)
      step_handlers.py         # Step execution handlers
      diagnosis.py             # Failure diagnosis and fix application
      pipeline.py              # Wave-based parallel/sequential execution
    kb/
      cli.py                   # KB subcommand entry point
      context_builder.py       # Single entry point for KB context injection
      project_orientation.py   # Project DNA detection and grounding
      runtime_watcher.py       # File change monitoring during execution
      startup.py               # Smart KB initialization manager
      local/
        graph.py               # Tree-sitter based code graph
        ...                    # Semantic indexing, search
      global_kb/
        ...                    # Error dictionary, ADRs, patterns
    editing/
      scope_resolver.py        # Code scope extraction (tree-sitter)
      context_slicer.py        # File slicing with context
      diff_parser.py           # LLM diff parsing
      patch_applier.py         # Fuzzy patch application
      chunk_editor.py          # Large file chunk editing
      metrics.py               # Edit success tracking
    plugins/
      __init__.py              # StepPlugin base class + PluginContext
      registry.py              # Plugin discovery (config + entry points)
    executor.py                # File I/O, command execution, plan parsing
    cli_display.py             # Terminal UI, progress bars, token tracking
    config.py                  # YAML config + env vars + defaults
    api.py                     # Library API: run_task() + TaskResult
    diff_display.py            # Colored diff preview before file writes
    embedding_store.py         # In-memory vector store
    embedding_store_sqlite.py  # Persistent SQLite-backed vector store
    step_cache.py              # Hash-based LLM response cache with TTL
    knowledge.py               # Cross-run project knowledge base
    report.py                  # HTML report generator
    tui_editor.py              # Curses-based interactive plan editor
    language.py                # Language detection + test framework mapping
    project_scanner.py         # Project scanner for planner context
    checkpoint.py              # Save/restore pipeline state for resume
    git_utils.py               # Git checkpoint, commit, rollback
    __init__.py                # Public API exports (run_task, TaskResult)
  tests/
    test_flow.py               # Core agent flow tests
    test_embeddings.py         # Embedding store + FileMemory tests
  setup.py                     # Package configuration
  install.sh                   # Linux/macOS installer
  install.bat                  # Windows installer
```
