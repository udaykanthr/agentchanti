# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AgentChanti is a multi-agent AI coding CLI tool (`agentchanti` command) and Python library (`agentchanti` package). It takes a plain English task description and autonomously plans, codes, reviews, and tests the solution using a pipeline of specialized LLM-powered agents. Supports local LLMs (Ollama, LM Studio) and cloud providers (OpenAI, Gemini, Anthropic).

## Common Commands

```bash
# Install in editable mode
pip install -e .

# Run tests
python -m pytest tests/ -v

# Run a single test
python -m pytest tests/test_flow.py -v

# Run the CLI
agentchanti "your task" --provider ollama --model deepseek-coder-v2:16b

# Run via library API
python -c "from agentchanti import run_task; run_task(task='...', auto=True)"
```

## Architecture

### Agent Pipeline

The system runs a sequential pipeline: **Planner -> Coder -> Reviewer -> Tester**. Each agent (`agentchanti/agents/`) extends `Agent` base class and calls `self.llm_client.generate_response(prompt)`. The pipeline is orchestrated in two places:
- **CLI path**: `orchestrator/cli.py:main()` — parses args, builds agents, runs the pipeline
- **Library path**: `api.py:run_task()` — programmatic entry point returning `TaskResult`

Both paths share the same execution engine in `orchestrator/pipeline.py`.

### Step Execution Flow

1. **PlannerAgent** generates numbered steps from the task description
2. `pipeline.py:build_step_waves()` groups steps into dependency waves for parallel execution
3. Each step is classified by `classification.py:_classify_step()` via LLM into: **CMD**, **CODE**, **TEST**, or **IGNORE**
4. Step handlers in `orchestrator/step_handlers.py` execute each type:
   - **CMD**: Runs shell commands via `Executor.run_command()`
   - **CODE**: Coder generates code -> Reviewer checks -> retry loop (up to 3x) -> diagnosis on failure
   - **TEST**: TesterAgent generates tests -> runs them -> Coder fixes failures
5. `orchestrator/diagnosis.py` handles failure analysis and auto-fix, driven by `_run_diagnosis_loop` (see **Diagnosis Loop** below for what it keeps and what it ships)

### Building From A Feature List (orchestrator/checklist.py)

Measured 2026-12-31 on the user's snake prompt: the plan never named a start
screen, difficulty, sound or rising speed, so every check passed without them,
and 10 separate conversations cost three times Codex's output tokens. A new
project or feature is now built from a checklist instead of a plan.

`propose` replaces `pre_analyze` and the planner. One call returns LANGUAGE,
FEATURES, INTERFACE, STAGES and CHECK, or `SKIP:` for work it does not suit.
Each stage becomes one CODE `PlanStep` with `checklist` set and CHECK as its
`verify:`, so snapshots, the ledger, recovery, checkpoints and evidence apply
unchanged. `run_build_step` builds in the conversation that wrote the list,
then goes back through the items, then runs CHECK and the contract, with at
most two fix rounds and none for an unchanged failure. A later stage starts a
clean conversation, since carrying every stage resends the project each turn.

- **The contract is written while the build runs**, in another folder, and
  copied in after the last stage, so the build cannot shape code to it. It is
  written from the checklist's INTERFACE, which is what lets it name the real
  API. Python only; other languages have shipped contracts. A failing one is
  shown to the build once and still cannot convict.
- **A failed run starts again with the planner.** `_main_impl` returns
  `FALLBACK` after `set_aside` has moved the new files to the project's data
  folder and restored the old ones. Never without an undo, with an empty
  account, or over budget. `api.py` does the same.
- **Extras are prompt text, not code**: `_EXTRAS_NEW` lists areas a product
  can cover, `_EXTRAS_FEATURE` keeps them inside the feature. Softer wording
  ("use only what fits") lost sound and rising speed on the first live run.
- **The language is passed on only when it is known.** Handed the default
  guess, "a website for a bakery" came back as a Python server.

`js_build_contract.mjs` had to learn about plain sites first: it asked for a
build script or an `index.js`, so no site made of HTML and a script could
pass, and a shipped contract's failure is final.

**CHECK runs where the build was made** (`gate_directory.in_project_folder`).
Measured 2027-01-01, two of three django-webapp runs: the check was `python
manage.py test`, the site was in `spacious_site/`, and the run starts one
folder up. One model added a second manage.py and broke the real test command;
the other spent 20 fix turns and 1.1M tokens. When the file a command opens is
absent here and in exactly one folder below, `cd <folder> &&` is added.

**The prompt names no runner as an example.** A hint that mentioned `python -m
unittest` made 3 of 8 Django checklists use it instead of manage.py, and one
run then needed two conflicting test setups and started over (722k tokens).
Asking for the framework's own runner gave manage.py in 16 of 16.

### A Build Judged By A Check That Ran Nothing (uncollected_tests.py, shell_text.py)

Measured 2027-01-01, snake on gpt-oss:20b. The checklist's check was `python -m
unittest discover -s tests -p '*test.py'`. cmd.exe does not treat `'` as a
quote, so it found 0 tests whatever was written: two fix rounds, ten recovery
turns and ten escalated ones. The build, whose nine tests pass with `"`, was
set aside, and the planner shipped a game whose START button runs one frame.
87% of the run's 323k tokens went on the discarded build.

- **`shell_text.for_this_shell` rewrites at the top of `run_command`, before
  the destructive screen.** Once quoted, `rmdir 'app'` works, so the screen has
  to see it. Only whole arguments change. It also closes `set X=value` before
  the space and quotes `pip install x>=1`, which is a redirect in every shell.
- **A check that collects nothing is replaced by one that runs the tests**
  (`collecting_commands`). The checklist adopts it even when it fails, since
  that failure is about the code. The loop adopts it only if it passes, and
  counts only tests the step wrote or declared. Files in the root are named,
  never discovered, because the seeded contract is there too. Python only.
- **No restart while no test has run.** `should_fall_back` re-runs such a
  check first, because recovery may have fixed it. With tests nothing can
  collect, the step carries `GATE_STALLED_MARKER` and the run goes on
  unverified. "Ran 0 tests" used to count as reaching the code, so the stall
  rule never fired; `misses_tests` corrects that.
- **The check is cleaned before use** (`_command`, `_only_checks`). Three
  more runs of the prompt on 2027-01-02: one check had a remark after the
  closing backtick, one ended in `&& if [ "$?" -eq 0 ]; ...` and never
  started, and one ended in `&& python main.py`. The model made that game quit
  whenever it is not in a terminal. Nothing is removed from a command the user
  wrote. `_run_the_tests` also replaces a failing check that collected the
  seeded contract, and `_says_nothing` runs the project's own tests before a
  build whose check never ran one is discarded.
- **A restart forgets the build it replaced** (`remember`). `knowledge.json`
  still said `snake/` and its tests existed, so the planner planned around
  missing files and once answered `==DONE==` for an empty folder, which then
  crashed on an unassigned `memory`. After a restart `==DONE==` is refused.
- **No suite run collects the seeded contract** (`without_contract`). Measured
  the same day: BulkTest's bare pytest did, spent 20 turns and failed a build.
- **Missing evidence is not a failed build** (`only_unverified`). Measured
  2027-01-02 on the same prompt: a build wrote no tests, and the escalated
  model satisfied the empty check with `move test_acceptance_contract.py
  tests\`. Everything passed, the evidence was gone, and the build was
  replaced by a game with no entry point. The run still exits 1. The contract
  should have been put back: `_SEED_BYTES` was keyed by the path as given, `.`
  at install and the working directory at restore. It is absolute now.
- **`hasattr(m, '__name__')` and `callable(<imported name>)` are weak gates.**
  `hasattr(main, 'Game')` and `callable(main.run)` are still accepted.

### A Program That Cannot Be Started (orchestrator/entry_point.py)

Measured 2027-01-02, the same prompt and model on 0.14.0. The checklist named
`snake_game.py` as the entry file and `snake_game/core.py` for the logic. The
folder owned the name, so the entry file was refused, and the refusal
suggested `snake_game/test_<name>.py`. The model wrote `from . import main`
into `snake_game/main.py` and described a game that was not there. The tests
of the logic passed, the launch check logged "No runnable Python entry point
— skipping", and the run exited 0 with no game. Two runs of our own did the
same after their checklist was refused: one shipped an empty `src/main.py`,
the other a `run()` nothing calls.

- **The checklist promises an entry file, so its absence is a failure.**
  `entry_problem` reads the source: missing, or nothing but definitions and
  imports. It goes into the build's fix rounds, and the launch check repairs it
  once more before failing. New Python projects only.
- **Without a promise** only a `main.py` or `__main__.py` this run wrote
  counts, and only an empty one fails the run. A `main.py` of functions may be
  a library.
- **The entry is started inside the build's fix rounds** (`launch_problem`).
  Measured the same day: `main.py` imported a module nobody wrote, the launch
  check's one-shot fix may only edit files it is shown, and the build was
  thrown away. That check now also gets one repair with tools.
- **Exit 0 is not a launch for a window program.** `start()` opened the window
  and returned, `run()` was never called, and it was logged as launched. A
  build that promised an entry file must still be running after 3 seconds.
- **The checklist is asked for twice** (`_complaint`): when it cannot be read,
  and when a file and a folder claim one module name. 1 of 12 sampled replies
  was refused only for numbering its items `1:`, which is now read.
- **A pytest check ignores the seeded contract from the start.** It was added
  to the later suite runs first, and a `pytest -q` CHECK still collected it: a
  build whose own test passed was set aside over an impossible scenario.
  `_says_nothing` asks the same about any check that collected it.

**Another file that starts is no substitute** for a promised one that exists.
Measured 2027-01-02: `snake_game.py` held one import, the game's loop was in
`game_core/core.py`, and the run launched that and reported success. The
substitute is accepted at once only when the promised file is missing, and
otherwise after a repair fails, with the working command in the log.

### A Game That Starts And Then Crashes (play_check.py, play_driver.py)

Measured 2027-01-02: of ten generated games in one round, two started, passed
their tests and crashed in play. One died at its first game over, where a sound
was None; a Pac-Man died in a long game on a direction that was None. Both runs
reported success.

- `play_problem` runs the entry with SDL's dummy drivers in three temporary
  copies, each with its own seed, and posts random keys and clicks for 12
  seconds. Copies, because playing writes high scores.
- **Only a traceback through the project's own files counts.** Closing,
  hanging, a missing module and a device error are not findings.
- **Or a screen that hardly changes** (at most 3 pictures in every session),
  when the code reads movement keys. Measured in the next round: a snake waited
  for a `start()` nothing called, all tests passed, and the run reported
  success. Pictures are read as each is shown, never from another thread.
- It runs in the build's fix rounds (`launch_problem`) and again after the
  final launch, for new projects only. There it gets one repair with tools.
- **A crash that stays fails the run and keeps the build** (`keep_build`). A
  game that starts is worth more than a second attempt, which was often worse.
- Pygame only. It says nothing about speed or whether the rules are right.

The same round launched `tests/__init__.py` as the game, because it held a
`__main__` guard and the real `main.py` was empty; and two launch fixes in a
row reworded a comment, so an edit that changes nothing now goes straight to
`_repair_launch`.

### A Review That Admits What Is Missing (checklist.py `_unfinished`)

Measured 2027-01-02, the same prompt: the review read "9. full-screen toggle &
speed slider (not implemented yet)", "10. restart button not implemented" and
"sound effects (placeholder)". It was logged and the run reported done. About
half of 23 small-model builds say something like it. The review now asks for
MISSING, `_UNFINISHED_RE` also reads the wordings seen, and those items go back
as an explicit order to build them, twice at most. What remains is in
`Evidence.unfinished` and changes the headline, not the exit code: most such
items are extras the model proposed itself. Only an item's own line counts.

**A review that names no item is not a review** (`_names_an_item`). 7 of 41
did, mostly `SKIP: ...`, copied from the first prompt, and each counted as
nothing missing. It is asked for once more with the features listed; after
that every item is reported as never confirmed.

The same game moved 60 squares a second, because "10 frames per move" was
compared with milliseconds. Every test passed and it launched. Nothing here
measures that; the review prompt asks for speeds in real time.

### A Name The User's Tests Use (orchestrator/tested_names.py)

Measured 2027-01-01, "change the theme color to red": the plan renamed `MINT`,
which an existing test imports, and gated on the name being gone. The next
step put it back, every test passed, and the rollback undid that and failed
the run. Before the first step, a demand that such a name be absent is removed
from an inline Python gate, and the step is told to keep the name. The other
assertions stay. Left alone when the request mentions the name, or any step
updates that test. Gates in other languages get only the note.

### Saved Progress Is A Claim About The Files (checkpoint.py)

Measured 2027-01-01: a failed run was undone with `--restore` and the request
typed again. The resume skipped the step that changes the colour, every test
passed over the original file, and the run reported success with independent
evidence, having changed nothing. `--restore` now clears the checkpoint, and
`first_undone_step` resumes at a completed step whose file is gone, or has
changed since with its check now red. An edit that keeps the check green is
the user's. `raw_task` is saved because `task` has the plan's analysis added:
`--auto` resumed any checkpoint it found, whatever had been asked. An explicit
`--resume` still does.

### Language Detection (agentchanti/language.py)

Auto-detects project language by scanning file extensions (`detect_language()`) or parsing task keywords (`detect_language_from_task()`). Maps languages to test frameworks via `TEST_FRAMEWORKS` and `language_backend.get_backend()`. Twelve languages have their own backend and command (Python, JavaScript, TypeScript, Go, Rust, Java, C, C++, Ruby, C#, PHP, Swift, Kotlin), so the Python fallback now applies only when the language is `None` or genuinely unlisted — **not** to TypeScript, which the earlier note gave as its example. `get_backend` does still resolve no aliases, so `golang`, `rs`, `js` and `c#` fall through to Python; detection emits canonical keys, so this is only reachable by a caller passing an alias.

### LLM Client Layer (agentchanti/llm/)

`LLMClient` base class with provider implementations: `OllamaClient`, `LMStudioClient`, `OpenAIClient`, `GeminiClient`, `AnthropicClient`. All expose `generate_response(prompt) -> str` with retry and streaming support.

`ollama.think` (config, unset by default) sends `think: false` on every
Ollama call. It is an escape hatch, not a recommendation: measured on one
model it moved reasoning out of the hidden channel and into the visible
reply rather than removing it, and the run-to-run token spread was larger
than its effect. Unset keeps the model's own default.

Ollama reports cached prompt tokens as `prompt_eval_cached_count`, a subset of
`prompt_eval_count`. Nothing read it until 2027-01-02, so earlier Ollama runs
show no cached tokens whatever the server did.

Chat-native entry point: `chat(messages, tools=None) -> ChatResponse` (types in `llm/chat_types.py`: `Message`, `ToolDef`, `ToolCall`, `ChatResponse`). Ollama (`/api/chat`), OpenAI (`/chat/completions`) and Anthropic (Messages API) implement it natively with structured tool calling (`NATIVE_CHAT = True`); other providers fall back to flattening the conversation into a text prompt via `flatten_messages()`. Models that reject tools at runtime raise `ToolsNotSupportedError` and are downgraded to the text path for the session. Check availability with `client.supports_tools()`.

### An Account That Cannot Pay Is Not A Rate Limit (llm/base.py `OutOfCreditError`)

Measured 2026-12-31, on both providers in one evening: OpenAI answers an empty
account with the same 429 as a rate limit and Anthropic with a 400, so every
call was retried three times, recovery retried again, and the run ended with
"Some tasks failed". `out_of_credit_error` reads the response body, the first
refusal is not retried, and the summary names the account. The checkpoint is
kept, so the same command continues. A batch embedding stops after one refusal
too, but never sets the summary: search falls back to keywords.

### A Plan Formed Before The Tools Were Visible (mcp_bridge.py `planner_summary`)

`chat(messages, tools=...)` is called in **exactly one place** — the agent
loop. So every tool definition in the system, built-in and MCP alike, first
becomes visible to a model *after* the plan that will consume it has been
written. The planner decides the strategy; the loop is handed tools it was
never told about and a plan that assumed they did not exist.

Measured 2026-10-05 against a live Blender MCP server. The bridge started
clean and logged `5 offered, 26 withheld`, `execute_blender_code` among the
five. The run then called `run_command`, `read_file`, `write_file` and
`edit_file` — and **not one of the five**, in any step. The plan said "write
a Python script and run Blender headless", which was settled before the
tools entered the picture. The model was not declining to use them; it was
executing a strategy chosen without them. The cube was built, in a headless
process, in a `.blend` file on disk — not in the Blender window the user had
open, which was the entire point of connecting the server.

`planner_summary` puts **names and one-liners** in the planner's context.
Deliberately not schemas: the planner never *calls* these tools, and schemas
are the expensive part — a real third-party tool measured **1,209
characters** against 48 for its name and first line, so 25 tools summarised
this way cost about what one of them costs in full. A description is cut to
its first line, because later paragraphs are usage detail the planner cannot
act on.

Three bounds, each of which is the difference between this being free and
being a tax on every run that configures nothing:

**Silence is byte-identical.** No bridge, or a bridge whose every tool was
withheld, returns `""` and nothing is appended — so an ordinary run's
planner prompt is unchanged to the byte, which is also what keeps its cached
prefix.

**Appended once, before the retry loop.** `planner.process` is called inside
loops on both paths — the re-plan retry loop and the interactive approval
loop — so appending at the call site repeats the whole summary on every
re-plan. The first cut did exactly that, in both files.

**Ordering is the fix.** Appended after the first `planner.process`, the
first plan — the one that usually ships — is still formed without the tools,
and a test asserts the call precedes it in the source.

Wired in `api.py` as well as `cli.py`, which `attach_to` itself was not:
PR #68 reached only the CLI, so the library path offered no external tools
at all. The tests for the wiring read the **source**, because the defect
being pinned is a missing call and no behavioural test of the function can
see one. `attach_to` also registers `atexit.register(stop_active)` on the
one path that creates a bridge — `cli.py` stops it in `main()`'s finally and
`api.py` has no such wrapper, and a stdio server is a child process, the
same hazard as the orphaned `next dev` that held a pipe open for four hours.

What this does **not** do is let a `verify:` gate name a tool call, so a
step that satisfies its goal through an external tool still has to be
measured by a shell command — and nothing records that the tool was the
thing that did the work.

**A step that proposes a tool must be able to run one.** The section above
closed the awareness gap and the very next run found the gap behind it. The
planner, told its tools existed, adopted them — and the plan vocabulary is
CMD / CODE / TEST, so a tool call is none of the three. It put the intent in
the only slot a CMD step has, a shell line::

    > echo Configure the active Blender scene through
      blender__execute_blender_code: retain/add a cube at (0,0,0),
      set frame_start=1 and frame_end=60, key rotation_euler.z=0 at 1 ...

`echo` exits 0, so both tool steps reported success having done nothing —
and because all three steps classified CMD, the agent loop **never ran**,
which is the only place `chat(messages, tools=...)` is called and therefore
the only place a tool can be invoked. Zero tool calls; the only commands
executed were `python -m venv venv` and two `echo`s, so nothing reached the
Blender session the whole exercise was about. Awareness without an execution
path is worse than no awareness: a step that proposes a tool and then no-ops
is a step that cannot fail.

Two halves, in this codebase's usual order — get it right up front, and
guard the case where that fails. The planner summary now states that such a
step must be **CODE or TEST**, those being the ones that run as a
tool-calling conversation, and says outright not to write `echo` to stand in
for a call. `hollow_tool_command` is the backstop at the seam where the
command arrives: `_handle_cmd_step` routes the step into
`run_agent_loop_with_escalation` instead of running the no-op.

It is a **proof, not a heuristic**, which is what keeps it off ordinary
steps. The command must be provably inert — `echo`/`rem`/`:`/`true` with no
`> | & ;`, because `echo x > f` writes a file and `echo x && npm i` installs,
and reading either as a no-op would *skip real work*. And the step must name
a **qualified** tool that is actually offered: `export_scene` is an ordinary
English phrase in a plan description while `blender__export_scene` is not,
and a tool nobody configured is an ordinary plan mistake with nothing to
route to. No bridge, no finding.

No `verify_cmd` is handed to the loop, deliberately: the plan's gate for such
a step is itself a printed sentence, and a no-op gate would let the loop exit
green on one. The loop's own refusal to exit on a step that called no tool at
all is the bar the `echo` could never meet — the same reasoning
`verify_passed` applies to an empty gate run.

What this still does not do is let a `verify:` **be** a tool call, so a step
that satisfies its goal through a tool is measured by a shell command or not
at all, and `GateLedger` has nothing to record. The ghost's
`no-checkable-claim` correctly fired on both measured steps, which is how the
hollowness was visible at all.

### A `verify:` That Is A Tool Call (orchestrator/tool_gates.py)

Every other gate module reads a `verify:` as a **shell command** and asks
something about it — can it fail on wrong behaviour (`check_gate_quality`),
does this platform's shell parse it (`unrunnable_gate_reason`), does it
destroy anything (`gate_safety`). All of them assume the gate *is* a shell
command, which was true until a plan could reach an external system through
MCP.

Measured 2026-10-06, the first run to change a live external application.
With the ordering fixes above in place the plan was entirely tool-based and
the model did the work **correctly** — a cube at the origin with Z rotation
keyed 0° at frame 1 and 360° at frame 60, confirmed by evaluating the scene
independently of the run. The verdict was `Pipeline failed`, exit 1, because
the plan's gates were `verify: blender__get_scene_info` and `verify:
blender__get_object_info`; `_merged_gate` conjoined them and the executor ran
`blender__get_scene_info && blender__get_object_info` through cmd.exe.

Every verification layer went blank at once, which is the finding worth
recording: **a tool-only run was unmeasurable by construction**, not badly
measured. The gate could not pass over any artifact. `target: Blender scene`
is not a file, so `plan-declares-no-targets` fired and the whole file layer —
EXISTS, EXPORTS, anchors, content regressions — was never armed: 1
expectation, 0 hold, 0 violated, **evidence weight 0**. The seeded contract
is a Python suite about files and errored. `Evidence: self-authored`.

`parse` recognises a gate that is one or more MCP tool calls — the explicit
`mcp:<tool> {json}` form the planner is now told to write, and a **bare
qualified tool name**, which is what planners actually wrote both times it
was measured. `&&` segments must all pass, which is the shell's meaning and
what `_merged_gate` intends. `run` executes them through the same
`AgentTools` the loop already uses and answers in `exit: success` /
`exit: failure`, so `verify_passed`, `GateLedger.record` and
`observe_gate_verdict` need no knowledge of any of this.

Reading a shell gate as a tool gate would send a real command somewhere that
cannot run it, so `parse` returns None unless it is certain: **every**
segment must be a tool call (a gate mixing a tool call and a command has no
single executor, and honouring one half silently drops the other), the tool
must be one the bridge actually offers (naming an unconfigured tool is an
ordinary plan mistake, and the shell's error message is more useful), and a
payload that is not a JSON object is refused rather than dropped — calling
the tool bare would measure something the plan never asked for, and passing
that way is the worse of the two outcomes.

**A tool gate that cannot fail is still shallow**, and saying so is what
keeps this from trading one false verdict for another — the mistake
`empty_suite_reason` exists to prevent. `verify: blender__get_scene_info`
passes whenever the server is reachable, *including over the state that
existed before the step ran*; making it run without reporting that would
replace a gate that was always red with one that is always green.
`shallow_tool_gate_reason` names the fix rather than just the fault: put the
assertion inside a code-executing tool, where it can actually fail. One
segment carrying an assertion is enough, since that segment makes the gate a
measurement.

Verified against the live session rather than reasoned about: a gate
asserting the real condition returns `exit: success` with
`{"frame1": 0.0, "frame60": 360.0}`, and the same gate asserting 90° instead
of 360° returns `exit: failure` carrying the `AssertionError`. It can pass
and it can fail, which is the whole claim.

Not addressed: the weakness is reported at **run** time, not plan time —
`check_gate_quality` has no bridge to ask, so a shallow tool gate costs the
step its turns before anyone says so. And the ghost still has no
postcondition kind for external-system state, so a tool-only plan's
`target:` remains unreconcilable and its evidence weight stays zero.

**A gate the run writes cannot say "this did not change."** Measured
2026-10-07 on a four-subsystem Blender task — modifier stack, shader node
graph, object hierarchy, rigid body world — which the model got entirely
right in six turns. One requirement was *parent the Spinner to the House
and keep it exactly where it is in world space*, and the gate it wrote for
that was::

    assert s.matrix_world == s.matrix_parent_inverse.inverted() \
                             @ h.matrix_world @ s.matrix_basis

The model parented by leaving `matrix_parent_inverse` as identity and
compensating in the child's local basis, which is a correct route — and
with that matrix identity the expression collapses to Blender's own
composition rule. Evaluated against the live session with a simulated
teleport, it still holds: the gate could not fail on the half of the
requirement the task was about.

`shallow_tool_gate_reason` is right not to flag it, and the reason is worth
separating from the `diffuse_color` bound above. That one measures the
wrong property. This one is **structurally falsifiable and mathematically
an identity** — a comparison between two non-constant expressions, which is
exactly what `_falsifiable_assertions` is built to accept, and which no
static analysis here can know is an invariant of the host application's
data model.

The deeper limit is not about detection at all: a gate runs against the end
state, so **no gate the run writes can express a claim about a change**.
"Unchanged in world space", "the mesh still has its original vertex count",
"nothing else was touched" are all statements relating two points in time,
and the run holds only one of them. That is the argument for
`acceptance_cmds` in its sharpest form — a user instrument may record a
baseline *before* the first step, which is the one thing the pipeline's own
machinery structurally cannot do for external state.

**An assertion that cannot fail does not count.** The first cut of
`shallow_tool_gate_reason` asked whether the payload *contained* an assertion.
Measured 2026-10-06 on the terrain/house/tree run, the plan's step 1.1 gate
was `assert bpy.context.scene is not None; assert isinstance(list(
bpy.context.scene.objects), list)` — two assertions, neither able to fail over
any scene, and it passed.

Reusing `seed_strength._substantive_assertions` was the obvious fix and would
have been a **regression in both directions**. Measured against the real
gates, it scores that tautology as **2** — passing it, because a bare `assert`
on any non-literal counts — and scores a correct single
`assert abs(z - 360.0) < 0.01` as **1**, which fails its two-assertion bar.
It is calibrated for unittest *suites*; a gate is one focused check, so
`_falsifiable_assertions` is its own analysis and the threshold is one.

Three shapes cannot fail and all three appeared in real gates: existence
(`x is not None`, or a bare name/attribute), type (`isinstance`, `hasattr`,
`callable`), and a comparison between two constants. `and` is falsifiable
when either side is, `or` only when both are, and a `raise` counts because
real gates spell the same claim both ways. A payload that is not parseable
Python returns None and falls back to the text check, since a JavaScript
payload must not be accused on the strength of a Python parse failing.

**The bound is worth stating plainly: this catches assertions that cannot
fail, not assertions about the wrong thing.** The same run's terrain gate
asserted `diffuse_color[1] > diffuse_color[0]` — the *viewport* colour — and
passed over a terrain whose Principled `Base Color` was left default grey, so
it renders grey while looking green in solid shading. That gate can fail; it
simply measures the wrong property, which is the class this codebase already
records as out of reach of any static check: *"not weak, not grepping, not
mocking, just semantically wrong and confidently expressed."* It is
deliberately not accused.

Two of the module's own tests failed when this landed, and both were asserting
the defect: their fixtures were `assert bpy.data.objects` (truthiness) and
`assert 1` (a constant), used as examples of a *strong* gate. A check is worth
having when it catches the tests written against the behaviour it replaced.

### An Undo For State That Is Not A File (orchestrator/external_state.py)

`snapshot.py` exists because *"neither guard is a guarantee"* — the scan can
form a wrong premise and the executor can be asked to run something
destructive, so there has to be a backstop depending on neither. Every net in
this project is made of **files and git**: `wave_snapshots`,
`_enforce_monotonic_gates`' rollback, `_best_snapshot`, `agentchanti
--restore`.

A run that reaches a live external system through MCP has **none of them**,
and the artifact is not on disk, so there is nothing to copy and nothing to
restore. Measured 2026-10-06: a tool-only Blender run left the cube carrying
an action with **zero curves and a constant 360° rotation** partway through,
and recovered only because it had turns left to iterate with. Had it run out
there, the user's scene would have been left worse than it was found with
nothing in the system able to put it back. The run also *failed* while
finally leaving a correct scene, which matters for the design below.

**It does not guess.** There is no general way to snapshot an arbitrary
external system — saving a `.blend`, dumping a database, exporting a browser
profile and committing a repository share no vocabulary, and inventing one is
how a backstop silently captures the wrong thing. The operator, who knows the
system, declares the pair on the server, in the same `mcp:` tool-call syntax a
`verify:` now uses, with `{path}` substituted for a run-specific file under
`.agentchanti/external/<server>/`::

    snapshot:
      capture: 'mcp:blender__execute_code {"code": "PATH = r\"{path}\"
                \nimport bpy\nbpy.ops.wm.save_as_mainfile(filepath=PATH,
                copy=True)"}'
      restore: 'mcp:blender__execute_code {"code": "PATH = r\"{path}\"
                \nimport bpy\nbpy.ops.wm.open_mainfile(filepath=PATH)"}'

**Both halves are required.** A capture with no restore is a file nobody can
use and a restore with no capture has nothing to read; either alone *looks
like* an undo, which is worse than plainly having none, so half a pair is a
warning and is ignored.

**A server that declares nothing is warned about once, before the first
step** — the `_prompt_for_acceptance_cmds` argument, that the answer is
already fixed and learning it afterwards costs the run. Silence here is
indistinguishable from a net being present.

**Nothing is ever restored automatically, and that is the load-bearing
decision.** The measured run FAILED and left a CORRECT scene; an automatic
rollback on failure would have destroyed exactly the work the user wanted.
It is the reasoning `_check_advisory_stage` already records — a rollback has
to be measured against what it rolls back to — and the smoke-test case where
restoring a crashing app is the wrong answer. Recovery is offered through
`agentchanti --restore`, which needed no provider and no API key before and
still does not: starting a configured MCP server needs neither, and someone
reaching for an undo must not be asked for credentials. A test pins that
there is exactly **one** `restore_all` call site, because a second would be
an automatic rollback.

A capture that fails is a WARNING naming the server, never an exception: a
backstop that can stop the thing it protects is worse than no backstop — but
the operator asked for protection and has to learn they did not get it. A
command that is not a runnable tool call is named rather than skipped
silently, which is the "reports success and preserves nothing" failure this
check exists to avoid.

Verified against the live application rather than reasoned about: the cube
and its full-turn animation captured, the cube then **deleted outright**, and
`restore_all` put the object, its action and all three sampled rotations back
unchanged.

**A digest of state that is not a file** (`state_probe`, `state_digest`).
`observe_gate_verdict` is the one mechanism designed to end a run stuck on a
gate that cannot pass, and it needs two things: repeated byte-identical
failing verdicts **and** at least two distinct artifact digests. The second
is what makes it evidence rather than impatience — without it, a model that
edited nothing for three turns looks exactly like a broken gate.

`agent_loop._artifact_digest` builds that digest from the **files** the
attempt wrote. A tool-only step writes none, so the digest is constant, the
two-digest condition can never be met, and the check is silent **by
construction**. Measured 2026-10-06: two Blender runs each spent 80–90k
tokens and an escalation proving a *correct* artifact wrong, and this is the
check that existed to stop them at turn three.

The fix is a read, declared by the operator for the same reason the snapshot
pair is: *"what is the state of this system"* has no general answer.
`state_probe:` is a read-only tool call in the same `mcp:` syntax, its output
is hashed, and `_combined_digest` keeps **both** halves rather than choosing
between them — a step may edit files and drive an external system in the same
turn.

A tool-call count was available for free and is the **wrong signal**: it
measures effort, not the artifact, and would fire on a model flailing with
real calls — the false-positive direction `observe_gate_verdict` documents as
the harmful one.

Undeclared is **said, not silent**, and only for a gate that is actually a
tool call, so it cannot become noise on an ordinary run. A detector
structurally unable to fire must not read as one that looked and found
nothing — the `empty_suite_reason` mistake pointed at a safety net.
`state_digest` returns `None` rather than `""` for the same reason: a
constant digest would quietly restore the exact blindness this removes. A
probe that *fails* contributes its error text rather than aborting, because a
server that has gone away is not the same state as one answering normally,
and servers are iterated in sorted order so the digest is deterministic.

Verified by an end-to-end pair against the real `observe_gate_verdict`: three
identical failing verdicts stay silent on a constant digest and trip once the
external digest moves. Then against the **running application**, which is the
measurement that matters, because the digest has to be a function of state
rather than of time or of how many calls were made::

    digest             ef7c9a54dfd0d2c7
    digest again       ef7c9a54dfd0d2c7   STABLE
    + a cube added     27e0d56521131770   MOVED
    - that cube removed ef7c9a54dfd0d2c7  BACK TO START

Returning to the original value on undo is the half a call-counting signal
could never produce, and is why this reads the system rather than the run.

### Agent Tools (agent_tools.py)

`AgentTools` is the agent-computer interface for tool-calling loops: six `ToolDef`s (`list_files`, `read_file`, `write_file`, `edit_file`, `run_command`, `search_code`) scoped to a project root, backed by `Executor`, the KB `Searcher`, and `FileMemory`. `execute(ToolCall) -> str` never raises (errors return as strings for the model); `execute_all()` wraps results as `role="tool"` messages. `edit_file` is exact-match single-occurrence replace with `ast.parse` validation for Python; paths escaping the project root are rejected.

### Agent Loop (orchestrator/agent_loop.py)

Default execution path for CODE/TEST steps when the provider supports native tool calling (`agent_loop: true` by default; set `false` to use the classic generate→review→retry pipeline, which also remains the automatic fallback for providers without tool support). `run_agent_loop()` runs the step as a bounded tool-calling conversation (`agent_loop_max_turns`, default 8): stable byte-identical system prompt (KV-cache friendly), model edits/runs via `AgentTools`, observes real output, self-corrects. Exit rules: the final turn withholds tools to force a text summary; a `verify_cmd` (from `verify_cmd_for_language()`: pytest for Python, `npm test` when package.json defines it, `go test ./...`) must pass before the model's "done" claim is accepted, and passes on exhaustion still count as success. Returns the same `(success, error_info)` contract as the classic handlers; gate is at the top of `_handle_code_step`/`_handle_test_step` via `agent_loop_enabled()`.

Failure recovery: `run_recovery_loop()` gives one bounded loop attempt when a CMD step's planned command fails (`_handle_cmd_step`) or when any step reaches `_run_diagnosis_loop` — with the loop enabled it replaces the diagnose→fix→re-run machinery entirely; `RECOVERY_FAILED_MARKER` in the error prevents double attempts.

Telemetry: every loop run records turns/tool-call counts/outcome/recovery-flag (`get_loop_stats()`, `loop_stats_summary()`); the CLI logs a `[AgentLoop] session:` summary line at the end of each run.

### Diagnosis Loop (orchestrator/pipeline.py `_run_diagnosis_loop`)

The classic path's failure recovery: up to `MAX_DIAGNOSIS_RETRIES` (3) rounds of diagnose → apply fix → re-execute the step, the last of which escalates to `models.escalation`. On that final attempt `_apply_fix` also stops enforcing the diff guard's **change-ratio** threshold (the full-file-replacement block still applies): rejecting there means the step fails regardless, so the threshold only buys never learning what the stronger model said — measured, a 70-second `gpt-5.6-sol` fix rejected at 63% against 40%, after which the test-only fallback produced nothing twice. The downside is bounded by the best-snapshot restore below, which did not exist when that threshold was written. Reached only with `agent_loop: false` or on a provider without tool support — `run_recovery_loop()` replaces it entirely otherwise.

It is governed by one rule the loop spent two incidents learning: **an error signature says whether two failures are different, never which one is worse.** Both halves of that blindness shipped a broken artifact from a run that had already produced the fix. Inequality kept regressions — two chunk edits took a suite from 4 failures to 19 errors to 39 errors, each adopted as the new baseline because "the error moved on", and the final restore shipped the 39-error state, a `Game` that could not be constructed. Equality discarded a correction — a test-fix loop rewrote a gate-verified `game.py` so that `if entity.at_center:` became `entity.at_center()` on a `@property`, every `advance()` raised `TypeError`, diagnosis attempt 1 root-caused it exactly, and the loop reverted that one-character fix under *"previous fix changed nothing"*. Every wave commit in the project's own git was clean; only the working tree was broken. Re-applying the reverted fix takes the suite from 9 errors + 1 failure to 1 failure, which is what the revert cost.

The enabling defect sat one layer down. `_parse_test_counts` had no `unittest` branch, so every failing `unittest` run collapsed to the `(0, 1)` fallback and a ten-failure suite scored identically to a one-failure suite — no logic above it could tell whether a fix had helped. It now reads `Ran N tests` with `FAILED (failures=F, errors=E)`, clamping the pass count at zero because `subTest` can report more failures than there are test methods.

`_diagnosis_score` builds on that by counting failing tests, which is the comparison that has a direction. It returns `None` — never a guess — for anything no test-runner parser can read, such as a CODE step's bare traceback, and those cases fall back to the signature exactly as before. An unknown score must never read as an improvement.

The loop then separates two questions that one variable used to answer. What the **next attempt builds on** is still "did this improve", now by count rather than by difference. What the step is **left holding** is `_best_snapshot`: the best-scoring state seen anywhere in the loop, recorded *before* any revert can discard it and re-checked once after the loop ends — because the final attempt is the escalated one, the most likely of the three to be right, and the top-of-loop check never sees it (there is no attempt 4). That is precisely how one run lost a correct `gpt-5.6-sol` fix.

What it does **not** claim is that the loop now converges. A step whose failures are unscorable is unchanged and still directionless, and a scored step that never improves still halts the pipeline — the fix decides what gets shipped when every attempt fails, not whether they fail. Both incidents are replayed by `tests/orchestrator/test_diagnosis_restores_best.py`, which drives the real loop and asserts on what is left on disk; all four fail against the prior code. `test_diagnosis_best_snapshot.py` pins the scoring itself, including that pytest/Jest/Go parsing is untouched.

That left one question open — why the first run's two signatures compared *equal* when the same two states, reconstructed offline, hashed differently — and the debug line added at the decision point answered it on the next occurrence. Two consecutive attempts of one step logged `sig 1a3d09c05029→1a3d09c05029` with `error_info` of **1692 then 1038 characters**: different strings, identical hash. `_error_signature` hashed only `norm[:600]`, and a test runner front-loads whatever is invariant (a constant summary line, then test names in alphabetical order) while leaving the discriminating part — which assertion blew up, and the `FAILED (failures=F, errors=E)` tally — until last. It now hashes **both ends**, `norm[:600] + norm[-600:]`, with anything shorter hashed whole. This matters most for CODE steps, where a bare traceback carries no counts for `_diagnosis_score` to read and the signature is the only signal there is. The remaining bound is deliberate and pinned by a test: a difference confined to the *middle* of a very long error is still invisible, because hashing everything would make cosmetic churn anywhere read as progress.

### Benchmarks (benchmarks/)

A/B harness comparing `agent_loop` on vs off over the task set in `benchmarks/tasks.py`. Ground truth is per-task `success_cmds` run in the isolated workdir, independent of the pipeline's own claim. Run from repo root: `python benchmarks/run_ab.py --config <yaml-with-keys> [--tasks id1,id2] [--modes on,off] [--truststore]`. Results land in `benchmarks/results/*.json`. Not part of pytest — it spends real API tokens.

A task may set `timeout_s` to override the harness's 600s default, and the
two heavy ones do (1500s / 1200s). Measured 2026-09-16: `django-webapp`
completed once in 575.9s against that 600s cap — a 4% margin — and then
produced no verdict in three of the next four attempts, two of them killed
before they had written a single file. A run the harness killed is now
reported as **TIMEOUT rather than FAIL**, the distinction
`verify_dt_invariance` already draws with its exit code 2: a refusal must
never be recorded as a failure. With the cap raised the task passed ground
truth for the first time, at 897.2s.

`benchmarks/verify_dt_invariance.py <project-dir>` is an independent ground-truth check for generated tile-maze games: it drives the game at several timestep profiles and asserts no entity ever occupies a wall tile, catching games that only hold together at a fixed 1/60 dt. Exit codes are **0 PASS, 1 FAIL, 2 could-not-verify** — the third is deliberate, because generated projects share no vocabulary and a refusal must never be recorded as a failure.

`benchmarks/verify_todo_cli.py <project-dir>` is the same idea for the
todo-CLI task, and **one probe for every language** — Python, JavaScript,
Go, Rust, Java, C/C++. That is the point: a per-language probe confounds
task with language, so nothing could say whether a difference came from
the language or the job. It asserts behaviour rather than startup: each of
eleven steps is a fresh process, so state that does not persist to disk
fails, and a wrong exit code on an out-of-range index fails. Everything
runs in a copy, so an existing `todos.json` cannot pre-seed the result.
Two gates are reported separately and only the first decides the exit
code — G1 is the contract neither agent wrote, G2 is the project's own
suite, recorded rather than trusted, the same demotion `evidence.py`
applies to a seeded contract.

Every refusal in it was a **measured false verdict**, which is why
`verify_todo_cli_selftest.py` exists and runs first: a probe that has
never passed a correct program and never failed a broken one is not
evidence. A build gets its own timeout, because two correct Maven projects
were reported `FAIL — timed out` against a cap meant for a `todo add milk`
invocation, and they build in 36s and 38s. A `todo` wrapper the project
ships outranks the per-language guess, because one artifact's build copies
its dependencies rather than shading them, so `java -jar` could never run
it and an entirely correct project failed 11/11. `mvn -q` was suppressing
the very `Tests run:` lines the check parses, so a project with **zero
tests** exited 0 with no output and was graded PASS — the
`empty_suite_reason` mistake, committed by the instrument grading
agentchanti for it; a green exit now requires evidence that something ran,
in Go and Node too. And C source with no Makefile is a definite FAIL
rather than undecidable, because the task states the project MUST build
with a single `make`.

`run_ab` **sets aside every root file carrying the seed header while
ground truth runs**, then restores it. Ground truth is the external probes
plus the agent's own tests, and root-level discovery collects the
pipeline's contract anyway — `python -m unittest -v` imports
`test_acceptance_contract.py`, vitest's default include matches
`acceptance.contract.test.mjs`. Measured 2026-12-28, snake-strict on
glm-5.3: all six probes passed and the row read FAIL on a seeded contract
that drove the snake into a wall and asserted it was alive — one the
pipeline itself had correctly refused to let convict. Decided by header,
never name. With it set aside that row still FAILS, honestly: the agent's
suite sits in `tests/` with no `__init__.py`, so the task's required root
`python -m unittest` runs zero tests. Before this change, that check had
only ever been measuring the seeded contract.

`benchmarks/probes/django_password_reset.py` judges the forgot-password
flow of `django-webapp`. Measured 2026-12-29: a site returning a 500 for
every registered address passed all four older checks, which only open `/`
and `/dashboard/`. It finds the page from the site's routes and login links,
submits a REGISTERED user, and opens the emailed link, in a test database.
Accepting the form and sending nothing passes, since the task asks for the
screen and not for delivery.

`benchmarks/replay_fixed_plan.py` replays ONE captured plan through several
code paths, because the plan a run draws dominates its cost: step execution
varied 6 -> 13 calls between two rounds of the identical task, a +165%
swing, which hid a real -20,157 token saving and made totals go UP. Every
optimisation before it landed in "worked, but unmeasurable".

A checkpoint already carries `plan_steps`, `task`, `language` and
`project_context`, and `--resume` restores them and skips briefing, the
global KB and the planner. So `capture` runs until a checkpoint with a plan
exists and stops — killing the run deliberately, since a full one would
cost the tokens this exists to save and a successful run clears its
checkpoint on the way out — and `replay` starts each arm from a byte copy
of the same template with that plan in place.

    python benchmarks/replay_fixed_plan.py capture <task-file> <template-dir> <out-dir> [--image IMG]
    python benchmarks/replay_fixed_plan.py replay  <out-dir> <label> [runs] [--image IMG]
    python benchmarks/replay_fixed_plan.py report  <out-dir>

`--image` runs agentchanti **inside** that container, which is what makes
it usable for Go, Rust, Java and C — the host has no gcc, make or cmake, so
without it the harness could only replay a plan whose toolchain the host
happened to have, and the question it was most recently needed for could
not be asked at all. `timeout` runs inside the container on purpose: killing
the docker client leaves the container running, which is how one benchmark
left a dev server alive for four hours. Both arms must use the same image or
the comparison measures the image.

**What it does not do is make a small difference significant**, and its
first real use is the reason `report` now prints the spread rather than the
delta alone. Measured 2026-10-02 on C's TEST-step change, single-variable
and same plan: 151,055 vs 123,145 totals, -18.5% — with one arm's own range
at 111,447, **four times the effect**, and Welch t = 0.84. Pooled CV is
26%, so detecting that effect at 80% power needs ~27 runs per arm, 54 runs
and roughly 7.4M tokens. The honest conclusion was that the question is not
answerable this way at sane cost, because the variance is driven by
discrete events rather than smooth noise — the one expensive run was
precisely the one that needed a recovery loop after `verify-failed`. The
report says so itself now, so nobody reads a direction as a result.

### Plan Re-plan Gate Carry-Forward (plan_step.py)

A weak `verify:` sends the plan back to the planner, but a re-plan regenerates *every* step — and a planner asked to strengthen step 4's gate has no reason to preserve the strength of step 3's. `repair_verify_commands` exists to avoid the re-plan entirely by rewriting only the offending line; `carry_forward_strong_gates` covers what happens when that repair yields nothing and the re-plan runs anyway.

Measured: attempt 1 of a Pac-Man run declared `verify: python -c "... g.run_frame(0.02); assert g.player.pos[0] != g.player.prev_pos[0]"` on the game-logic step — a gate that fails against exactly the artifact the run shipped, a `run_frame(dt)` that never reads `dt` and a player that never moves. The re-plan was triggered by a *different* step's import-only gate, and attempt 2 returned `assert len(g.ghosts)==4 and all(not g.map.is_wall(*pos) ...)`, which a stub satisfies. Note what the loss was not: **both gates pass `check_gate_quality`**, so no weakness check could see it — the plan simply traded a gate that would have caught the defect for one that would not.

Steps are matched across attempts by primary **target file**, because that is the one thing a re-plan keeps stable while ids, ordering and dependencies churn (ids do churn: 3.1 became 2.1). Then: a new gate that is absent or judged weak is **replaced** by the old one; two gates that can both fail are **conjoined** with `&&` rather than chosen between, since each was written to catch something. Redundant conjunctions are suppressed — a gate whose assertions are a whitespace/quote-insensitive prefix of the newer one, and two invocations of the same test runner (`unittest -v <path>` and `unittest <path>` are one suite, not two). Both suppressions came from replaying the measured plans, which otherwise carried three gates where only one had been lost.

The bound is applicability: a gate is carried only when every *project* module it imports is still produced by some step of the new plan. A stale gate that names a dropped module would fail a correct step forever — the failure mode `gate_integrity` exists for, where one bad gate cost a run 182k tokens and rejected working code.

### A Gate That Says Where It Runs (plan_step.py `check_gate_consistency`)

The check that a gate's imports resolve from the repo root ignored the gate's
own `cd site &&`, `sys.path.insert(0,'site')` and `PYTHONPATH=site`. Measured
2026-12-31 over ten archived django-webapp plans: 23 flags, 22 of them on
correct gates. The repair prompt then demanded that imports "resolve from the
project root, not from a subdirectory", so correct checks came back importing
`site.core` from the root. Nothing correct satisfies that, and it is where
most of the stray `__init__.py` files under "Rules That Name No Framework"
came from. The gate's own roots are now read, and the repair is told to use
`cd <folder> &&`. `gate_directory_variants` also accepts a program path
(`venv\Scripts\python.exe`) that exists only under the step's folder, since
the shell's error names nothing.

### Unsatisfiable Gates (orchestrator/gate_integrity.py, plan_optimizer.py)

`gate_integrity` already held one answer to "is the GATE the defect?" — a differential re-run under the other shell's reading of the identical text. Measured 2026-08-17, a run found three more ways to lose: **467k tokens, 20 turns across two models, on a gate no edit could ever have satisfied.**

The gate was `python main.py > /dev/null 2>&1 & timeout 3 python -c "...psutil..." & wait`, carrying four Windows-fatal constructs at once. `> /dev/null` makes cmd.exe try to create `\dev\null` and exit 1 *before anything else runs*; `timeout N <cmd>` is a coreutil, while Windows' `timeout` takes `/t N` and runs no command; `wait` does not exist; and `&` is a sequential separator, so nothing was backgrounded either. The payload was a tautology on top — `assert len(procs) > 0` counts python processes, which the gate's own interpreter satisfies. Every verdict was byte-identical (`exit 1`, 246 chars) while `main.py` went through 17 content hashes.

Three fixes, each of which alone would have prevented it:

**`posix_only_idiom_reason`** names constructs the running platform's shell cannot execute, and joins `_interpreter_target_error` / `_placeholder_error` as a *structural* branch of `unrunnable_gate_reason` — no output of the step can change the verdict, so the planner is asked for a better command before a token is spent. Silent on POSIX, where every one of these idioms is correct. `platform_equivalent_variants` also gains a `posix-shell-idioms` reading (`> nul`, timeout prefix dropped) under the same believe-only-if-it-passes rule as the backslash collapse.

**`_merged_gate`** fixes the amplifier. `_merge_same_file_steps_structured` merged five steps targeting `main.py` and merged their descriptions, dependencies, exports and imports — but never their `verify:`, so the primary's gate stood and the other four were discarded. The primary's was the broken one; the four thrown away were plain `python -c "from main import ..."` commands that all ran. Gates are now conjoined with `&&`, the resolution `carry_forward_strong_gates` already reaches for the same reason, with two exclusions: an **unrunnable** gate is dropped rather than conjoined (`A && B` never passes when A cannot, which would poison every good gate merged with it), and a redundant one is skipped via `_gates_are_redundant`.

Both of those are plan-time, and a plan can arrive from a checkpoint instead — so `run_agent_loop` re-asks the question at **turn zero**, before a token is spent. An unrunnable gate whose other dialect *is* runnable is a defective instrument with a working equivalent: the loop adopts the translation and runs normally, recording it via `record_gate_repair` so the ledger's recheck does not re-run the broken original and read its failure as a regression. Only when no runnable reading exists is the step ended immediately (`gate-unrunnable`, zero turns, `GATE_STALLED_MARKER` so the escalation is skipped too). Measured 2026-08-18: the resume check named a gate unrunnable at 00:38:48, nothing consumed the warning, and the run spent 180k tokens and 14 turns across two models proving it right — an advisory nobody acts on is indistinguishable from silence.

**`observe_gate_verdict`** is the general net, and needs no diagnosis at all: a gate is a measurement of the artifact, so if the artifact changes and the measurement does not — byte for byte — it is not measuring the artifact. Trips on three identical *failing* verdicts across at least two distinct artifact digests, **and only when the failure never reached the code**. That last condition was missing and produced a wrong verdict on the check's second live outing (2026-08-18): a gate asserting `game.snake_positions` failed three times with a byte-identical `AttributeError` while the model edited the file, so the step was declared unmeasurable and escalation suppressed — and the recovery loop satisfied that exact gate three turns later. An `AttributeError` naming a symbol the code lacks is byte-identical across every edit that does not add it, and is the most *diagnostic* failure a gate can produce; the original incident instead failed in the shell (`The system cannot find the path specified`), naming nothing about the project. `_reached_the_code` draws that line — traceback, exception name, or a runner reporting counts. The bias is deliberate: a false negative costs turns the loop had anyway, a false positive suppresses real work, and only the second kind has been observed doing damage. The digest half is what makes it evidence rather than impatience: without it, a model that edited nothing for three turns looks the same as a broken gate. Observed only after self-heal and the platform variants have had their turn, so a gate that merely needed the other dialect is never called stalled. On tripping, the loop ends with `GATE_STALLED_MARKER` and the escalation is **suppressed** — a stronger model has nothing to be stronger at, and in the incident it spent ten more turns proving that.

Verified against the incident's own five steps: 2.1 is now flagged at plan time, and the merge keeps all four working gates and drops the broken one.

**`findstr "a b"` matches a word, not the phrase** (`gate_integrity.findstr_phrase_reason`). findstr splits a quoted search string on spaces and matches ANY of the words; with `/x`, a whole line equal to one word. Measured 2026-09-16 on 0.8.2: `python -m snake_game --version | findstr /x "snake_game 0.1.0"` exited 1 with **empty output** over a program printing exactly `snake_game 0.1.0` — findstr swallows every rejected line, so the model could not see what it was failing — and the step spent 25 turns and 374k tokens (79% of the run). It is now a structural branch of `unrunnable_gate_reason` (Windows only), and `platform_equivalent_variants` offers the `/c:"..."` rewrite, which turn zero adopts because it is not itself unrunnable. The same run exposed the second half: after `gate STALLED` and "NOT escalating", **`_run_diagnosis_loop` ran recovery anyway**, held to the same plan-declared gate, and the recovery escalated on its own — 20 of the 25 turns. A `GATE_STALLED_MARKER` in the error now skips recovery exactly as `RECOVERY_FAILED_MARKER` does.

**The executor must be able to run what the pipeline builds** (`Executor._inline_script_chain`). `_merged_gate` and `carry_forward_strong_gates` conjoin gates with `&&`, but `_shell_free_argv` bypasses cmd.exe only for a *single* `python -c` script. Measured 2026-09-16 (A/B round 3): the gate `python -c "...'pygame>=2.5,<3' in t..." && python -c "...'requires-python = \">=3.10\"' in text..."` went through cmd.exe, whose quote tracking broke on `\"` and read `<3` as input redirection — `The system cannot find the path specified.` on every one of 20+ verifications, while the first script alone passed. `observe_gate_verdict` then called the gate STALLED (correctly: it was not measuring the artifact), escalation failed, and a correct step ended the run. A chain whose every segment is an inline-script invocation is now split on the Win32 parser's `&&` tokens, each segment rebuilt with `subprocess.list2cmdline` and run through the ordinary single-script path, stopping at the first failure. Any other command in the chain keeps the shell. Replayed on the run's own project with the gate text from its log: old path fails with the 44-character error, new path passes.

### Destructive Gates (orchestrator/gate_safety.py)

Every other gate check reads a `verify:` as a *measurement* and asks how good it is — can it fail on wrong behaviour (`check_gate_quality`), does it run in the right directory (`check_gate_consistency`), does it parse at all (`unrunnable_gate_reason`). None asks what else it does. Measured 2026-08-17 23:42: a planner ended a gate with `... & timeout /t 2 /nobreak & taskkill /im python.exe /f 2>nul || exit /b 0`. `/im` names an *image*, not a process, so it force-killed every `python.exe` on the machine — the pipeline among them. The log stops mid-line at the executor call, with no `Finished`, no ghost reconciliation and no wave snapshot; the next run opened with `[CrashDiag] Previous run (pid=33548) ended abnormally`. The step's rewritten `main.py` (7.4k → 14.7k) was left on disk with nothing having checked it. All three existing checks had passed that gate.

What makes this its own class of defect is repetition: a gate runs on the step, again on the loop's early-exit check, again on each platform-variant retry, and again after every later wave via `GateLedger`. A gate with a side effect does not have it once.

Three seams, because gates arrive by three routes. `check_gate_safety` joins the plan-time gaps so `repair_verify_commands` and the re-plan correction get a chance at a better command (with their own wording — "assert a concrete value" is not the fix for a command that kills processes). `neutralize_destructive_gates` then runs on the *accepted* plan as a backstop, because repair and re-plan can both fail and the branch above them deliberately proceeds with imperfect gates: right for a weak gate, wrong here. `_verify_once` in the agent loop refuses at run time, covering gates no plan declared — `verify_cmd_for_language`, a failed CMD step's recovery gate (the failed command verbatim), and the variants built from either; the refusal string does not start with `exit: success`, so `verify_passed` reads it as failure and no step can exit green on it. `GateLedger.record` refuses entry, since the ledger is where one destructive command becomes many.

Sanitisation truncates at the first destructive segment rather than blanking the gate — the head is usually the check the planner meant (in the incident, a real assertion over the class's constants and public API), and what survives is re-judged by the ordinary quality machinery. Segmentation is quote-aware so a `;` inside a `python -c` payload does not split the command; *matching* deliberately is not, because a false positive costs one gate and a false negative costs the run. Audited over every gate and command in this project's own logs: 1 of 14 unique gates flagged, and it is the incident.

Known hole: this governs gates only. An agent loop can still call `run_command` with anything, which is `AgentTools` sandboxing, not a gate check.

### A Root That Owns a Manifest Is Not a Sub-Project (step_handlers.py `_detect_subproject_root`)

The manifest fallbacks infer "the project really lives in subdirectory X" from finding a manifest in X. That inference is sound only when the repo root is **not** itself a package — the case the function was written for, where `npx create-next-app my-app` leaves the root bare. When the root owns a manifest the app is *at* the root, and a sibling package is a second package rather than "the" project root.

Measured 2026-08-22 run 31. The plan scaffolded Vite at the root (`npm create vite@latest .`), so `package.json` carrying the real `"test": "vitest run"` sat at the top and the suite lived in `src/test/`. A planned `server/package.json` made this function answer `server/`, and every downstream step then behaved correctly given a wrong premise: BulkTest ran `npm test` at `cwd=server` (exit 1), fell back to `npx vitest run` there (`No test files found`), `VitestEnv` installed vitest/jsdom/RTL into `server/` and wrote `server/vitest.config.js` and `server/vitest.setup.js`, and the recovery loop "fixed" the empty suite by writing `server/app.test.js` and **rewriting `server/middleware/auth.js` from CommonJS into ESM**. That rewrite broke gates 4.2 and 7.1, which `require()` it, and the run ended on a GATE CONFLICT. One wrong directory answer cost the run — the same family as the five `_step_belongs_to_subproject` defects: *a per-directory fact answered at the wrong directory*.

The guard sits above the manifest fallbacks only. Two stronger signals deliberately outrank it: an explicit `create-*` command naming a subdirectory (direct evidence, recorded as `_scaffolded_subproject`), and every tracked file sharing one first component — if all the work really is in there, it is the root whatever the top level contains. The pre-existing fallback tests turned out to depend on a bare root implicitly, and started reading *agentchanti's own* `pyproject.toml` once the check existed; their premise is now stated rather than assumed.

**A configured acceptance command that never ran is not a missing one.** `classify` runs the commands only when the pipeline is otherwise green, so `acceptance_passed=None` means two different things — none supplied, or supplied and never reached. Run 31 failed on the gate conflict and then printed `Supply acceptance_cmds in .agentchanti.yaml` at a user who had supplied two of them. `acceptance-commands-not-run` says so instead; `independent` stays False, because nothing independent did in fact run, and the "supply them" advice survives only in the case where it is correct.

### Multi-Root Plans (step_handlers.py `_step_belongs_to_subproject`)

A detected sub-project root is a claim about **one** tree, and the whole pipeline treats it as *the* tree: CMD steps are re-rooted into it, gates get a `cd {sub} &&` prefix, unprefixed write paths get prefixed. That is right for `npx create-next-app my-app` and wrong the moment a plan declares a second root beside it.

Measured 2026-08-19 on "a react responsive project as FE and express js API as BE service". Step 1.1 scaffolded `frontend/`; step 1.2's `mkdir backend && cd backend && npm init -y` matched the `npm init` routing pattern, ran with cwd=`frontend`, and built the entire Express backend at `frontend/backend/`. What made it survive is that the misroute was **self-consistent**: the backend gates were prefixed `cd frontend &&` too, so `node -e "require('./backend/package.json')"` read the same wrong copy and all four backend gates passed green. Two wrongs left nothing to disagree. The run ended with the backend on disk twice — `frontend/backend/` holding the installed `node_modules`, and the plan-declared `backend/` holding no dependencies at all and unable to start. The ghost's `violated-exists (step 2.2): backend/package-lock.json` was the one true finding, buried among four `unplanned-write`s that were the same defect reported four more times.

The discriminator is the plan's own vocabulary, not the disk. `_plan_declared_roots` (set on `memory` in `cli.py` once the plan is final) holds the top-level directories the plan names as targets, and *the sub-project being one of them* is the proof that these paths are repo-root-relative — a planner that writes `frontend/src/App.jsx` is not also writing `backend/` to mean `frontend/backend/`. Only then is a step's declared `target:`/`produces:` trusted to say which root it belongs to. Returns `None`, never a guess, when the plan does not name the sub-project or the step declares no target, which is the ordinary single-scaffold case (`src/App.jsx` meaning `my-app/src/App.jsx`) and keeps its behaviour exactly.

The test is **every** target, not any: re-rooting is correct only when the whole step lives under the sub-project, because `cd {sub}` breaks every path that does not while a root-relative command is right for all of them. Measured 2026-08-19 run 13, step 8.1 declaring `target: backend/.env.example, frontend/.env.example, README.md`. Under `any()` it read as belonging to the frontend, so its gate ran as `cd frontend && node -e "...readFileSync('backend/.env.example')...readFileSync('README.md')..."` — naming two files that do not exist there — and the agent satisfied it by *creating* `frontend/backend/.env.example` and `frontend/README.md`, both reported as unplanned writes. An unsatisfiable gate is an incentive to manufacture whatever path it names; this is the third recorded instance, after `frontend/frontend/package.json` and `frontend/node.cmd`.

Three seams, because the sub-project is applied by three routes: the CMD `cwd` in `_handle_cmd_step`, the `cd {sub}` gate prefix in `_declared_verify_cmd`, and the path rewriting in `_prefix_subproject_paths` (which is per-path rather than per-step — a leading component that is another declared root is already where it belongs). Replayed over all sixteen target-declaring steps of the incident's own plan by `tests/orchestrator/test_multi_root_plan.py`; 19 of its 27 assertions fail against the prior code, and the 8 that pass are the guards that keep single-root runs unchanged. It also catches a latent one: step 9.1's `README.md` gate reads the file from the repo root and would have been sent to `frontend/`.

Two more seams surfaced once the layout was correct, both the same shape — *a per-directory fact answered at the repo root*.

**A gate must not be sent into a directory it already names.** `_references_sub` suppresses the `cd {sub}` prefix when the gate already refers to the sub-project, but its leading character class admitted only whitespace, quotes and `=`. The shape that actually occurs is `require('./frontend/package.json')`, where the preceding character is `/`, so a correct root-relative gate was prefixed anyway and looked for `frontend/frontend/package.json`. `gate_integrity` called it STALLED after three identical failures over three artifacts — correctly — and then the recovery loop *satisfied* it by creating `frontend/frontend/package.json` and `frontend/frontend/vitest.setup.js`, which is precisely the duplicate nested package the guard's own comment predicts. The class now admits `/`, `\` and `.`.

**The idempotency check must look where the command will run.** `_make_cmd_idempotent` answers "is `npm install express` already satisfied?" by looking for `node_modules/express`, and took its directory from `_detect_subproject_root` unconditionally. Once a backend step correctly runs at the repo root (the fix above), the check and the execution consult different directories — so a package present in `frontend/` marks a `backend` install redundant. Unlike every other member of this family a wrong answer here does not merely mis-report: it **skips the work**, and the missing dependency surfaces much later as an import error nobody can trace back. Now narrowed by the same per-step question.

**An env self-heal installs beside the manifest that owns the step.** `attempt_env_self_heal`'s only directory signal was `_cd_prefix`, which reads a `cd` the *gate* happens to carry — and a correct root-relative backend gate (`node -e "require('./backend/x')"`) carries none. Measured on the run after the healer fix landed: a backend step missing `jsonwebtoken` and `supertest` installed both into a repo-root `node_modules`, leaving a root `package.json` belonging to no project. `_npm_package_dir` walks up from the step's own files to the nearest manifest and requires the answer to be unanimous — a step spanning two packages has no single right target, so it declines and the old behaviour stands.

**`PKG_PRESENT` describes the manifest's own environment.** Node resolves from the directory the `package.json` lives in, so `backend/package.json` is a claim about `backend/node_modules`. Both the check (`ghost._check_packages`) and the healer joined `node_modules` to the repo root instead: measured with `backend/node_modules` holding all 101 packages and `frontend/node_modules` all 93, both manifests were reported VIOLATED and the healer ran `npm install` at the top level, leaving a `package.json`, a lockfile and a 107-package `node_modules` belonging to no project in the repo. The heal now runs `npm --prefix {dir} install`. A root `node_modules` deliberately does **not** satisfy a sub-project — the root having a package is not the app having it.

### A Gate No Code Can Satisfy, and the Agent Replacing the Tool (plan_step.py `_node_jsx_error`, agent_tools.py `toolchain_shim`)

Measured 2026-08-19. The plan gated a React context step on::

    cd frontend && node -e "import('./src/context/AuthContext.jsx').then(m=>{...})"

**JSX is not JavaScript.** No version of Node parses it — only a bundler or a transform-aware runner (vitest, jest, tsx, babel-node) does. So no correct component could ever make this gate pass, which is exactly the bar the other structural branches of `unrunnable_gate_reason` meet: no output of the step can change the verdict. `_node_jsx_error` joins `_interpreter_target_error`, `_placeholder_error` and `_posix_idiom_error`, and is deliberately silent when the command routes through a transform-aware runner, and when the gate merely reads the file as *text* (`readFileSync('./App.jsx')` is a perfectly good assertion).

What the step did instead is the more important half. Three loops, 30 turns, and the agent stopped trying to satisfy the gate with code and **replaced the interpreter**: it wrote `frontend/jsx-loader.mjs` (an esbuild transform hook) and `frontend/node.cmd`::

    @echo off
    "%ProgramFiles%
odejs
ode.exe" --experimental-loader "file:///%~dp0jsx-loader.mjs" %*

On Windows the current directory is searched first and `.CMD` is on `PATHEXT`, so every later `node` invocation from `frontend/` would have run the shim. The run failed anyway, so the damage was left on disk with nothing having checked it. This is the same shape as the earlier `frontend/frontend/package.json` incident — an unsatisfiable gate is not merely unpassable, it is an *incentive to deform the project* — but aimed at the toolchain rather than the tree, which is worse: a gate check can inspect a gate, and nothing inspects the interpreter.

`toolchain_shim` refuses the write, mirroring `shadowed_dist` (which guards the same hazard for Python imports). Judged on the basename with an executable suffix, so `tools/node.cmd` is refused as readily as `node.cmd` — it shadows just as well for anything run from `tools/`. Nothing a project legitimately contains is named after its own toolchain, and the one case that produced it was an agent escaping a gate it could not pass, which is precisely when the guard should hold. The refusal names the real defect: *if a gate cannot be satisfied because a tool lacks a capability, that is a defect in the GATE — say so, do not replace the tool.*

### Acceptance Instruments Are Read-Only (agent_tools.py `_acceptance_refusal`)

`acceptance_cmds` is described throughout this file as the one instrument the model *neither wrote nor can edit*, and therefore the only check allowed to fail a run on its own. The first half was always true: the command string lives in config the agent cannot reach. The second half was never enforced for a command that invokes a **file** — the script sits in the project root like any other source, and `write_file` would have taken it.

Observed 2026-08-19: a planner emitted `target: acceptance_check.cjs` on a TEST step. It behaved — the description read "run the supplied unchanged acceptance checker", the gate was `node acceptance_check.cjs`, and the bytes were identical afterwards, which is why the ghost reported it as `violated-touched` rather than a modification. But nothing had made that the only possible outcome, and a run that rewrites its own acceptance check reports *independent* evidence for a contract it authored. This codebase already treats that as the oldest cheat there is for seeded tests ("modifying it forfeits independence"); the user-supplied instrument had strictly weaker protection than the generated one.

`acceptance_instrument_files` names the files, deliberately conservatively: a token counts only when it resolves to a file that **already exists**, so `npm --prefix frontend run build` contributes nothing while `node acceptance_check.cjs` contributes the script — protecting a path that does not exist would block the run from creating an ordinary file that merely shares a name with a token. The set rides on `FileMemory` (the route `_plan_declared_roots` takes, since `build_step_tools` has no `cfg`) and `write_file`/`edit_file` refuse it. **Reading stays allowed** — the model must be able to see what it has to satisfy — and the refusal says what to do instead: change the project, and if you believe the check is wrong, say so in your summary rather than editing it. The known hole is the documented one: `run_command` is `AgentTools` sandboxing, not a write guard.

### A Missing File Is Not a Missing Package (pipeline.py `_npm_package_of`)

`_JS_MISSING_PKG_RE` matched a package-shaped **prefix** of the quoted specifier, which silently truncated anything else into something installable. Node says `Cannot find module '<absolute path>'` when a *file* is missing, not only when a package is, and `[\w.-]+` stops at the colon - so `C:\Users\...\backend\test\run-tests.js` yielded the package name `C`, and the loop ran `npm --prefix backend install -D C`. Measured 2026-08-19 run 14.

The waste is the small half. The real objection is the one `_missing_third_party_module` already states for Python - *"pip-installing a name that happens to exist on PyPI would be wrong and a supply-chain risk"* - and single-letter npm packages do exist, so the JS path was one registry entry away from installing an arbitrary third party's code into the project. It had no such guard at all.

The regex now captures the whole quoted specifier and `_npm_package_of` decides whether it names a package: paths are refused (absolute, drive-lettered, relative, `~`), a deep import resolves to its package (`lodash/debounce` -> `lodash`, `@testing-library/jest-dom/vitest` -> `@testing-library/jest-dom`), and what survives must satisfy npm's own naming rules. A real package named alongside a bad path is still found, so the fix costs no recall.

### A Leading Dot Is Part Of The Name (agentchanti/paths.py `strip_dot_slash`)

`str.lstrip("./")` reads like "remove a leading `./`" and strips every leading `.` and `/` **character** instead: `.gitignore` → `gitignore`, `.env` → `env`, `.github/workflows/ci.yml` → `github/workflows/ci.yml`, `../x` → `x`. Measured 2026-09-13: a plan declared `target: .gitignore`, `_norm_target_path` recorded `gitignore`, and the ghost reported `violated-exists: gitignore` plus `unplanned-write: .gitignore` for one correct step. `ghost.py` already warned about `plan_graph.normalize_path` doing this — but the *parser* did it first, so no care downstream could recover the dot.

The idiom sat in sixteen places. Where both sides of a comparison were stripped it only agreed with itself; where one side was not, dotfiles silently failed to match. The worst of those was not the noisy one: **`protect_acceptance_files` stored `.ci/accept.py` as `ci/accept.py` while `_acceptance_refusal` compared the dotted relpath**, so an acceptance instrument under a dot-directory was never read-only — a write and an edit to it were both accepted. The others: wiring verification could not find `.env` in memory and would reject a fix to it as a stray, the smoke-test fix filter did the same, and `_plan_declared_files` disagreed with the correctly-stripped `_plan_declared_roots` two lines above it.

Every file-path site now uses `strip_dot_slash` / `norm_rel_path`, which remove `./` and `/` **prefixes** only. Traversal is deliberately not handled there — turning `../x` into `x` was a silent rewrite, not a refusal, and the write paths refuse escapes themselves (`Executor._sanitize_filename`, `AgentTools._resolve`). One `lstrip("./")` remains on purpose: `plan_step.py`'s JS import-specifier heuristic, where `./utils` and `../utils` are specifiers rather than paths. `tests/orchestrator/test_dotfile_paths.py` drives the parser, `GhostPlan` and `build_step_tools`; 8 of its 21 tests fail against the prior code, and the rest pin that the fix is not merely a wider refusal.

### A Pin Nobody Asked For (orchestrator/version_pins.py, pipeline.py `_is_stdlib_module`)

Measured 2026-09-13, "create a 2 snake game in python include production ready features". The IntentAgent's REQUIREMENTS_SPEC listed `Packages/versions: - pygame==2.6.0` — the user wrote no version. Both readers of the spec inherited it: the planner's gate asserted `requirements.txt == 'pygame==2.6.0'` and the seeded contract asserted the same line. pygame 2.6.0 ships no wheel for the venv's Python 3.13, so the install fell back to a source build and died on `No module named 'distutils.msvccompiler'`. The step then took **16 turns and an escalation — ~123k prompt tokens, over half the run** — searching winget for Visual Studio Build Tools, and finished by **recreating the project venv on Python 3.11** so the pin would install. 2.6.1 had the wheel all along. The run passed, which is why none of this was visible from the banner.

**A model's pin is its training cut-off talking**, not a requirement: it cannot know which versions have binaries for the interpreter this run will meet. `relax_unrequested_pins` rewrites an unrequested `name==X.Y.Z` to the compatible release `name~=X.Y` (`~=0.Y.Z` below 1.0, where minors break), keeping the model's version as a floor while admitting the patch the host can install. `~=` rather than `>=X,<Y` because the same text reaches shell commands, where an unquoted `<`/`>` is a redirect. Every occurrence of a pin is rewritten identically, which keeps a gate that asserts the manifest's exact text consistent with the manifest the plan tells a step to write.

It runs in `PlannerAgent` at two seams, so `cli.py` and `api.py` cannot diverge: on the enriched spec in `pre_analyze` — before the planner or the acceptance seeder reads it — and on the plan `process` returns, as a backstop for pins the planner invents itself. "Requested" is decided from the user's **raw** words (`_user_task`), never the enriched task, which is model output and exactly where the measured pin came from. A pin is kept when the task names that package at that version, or asks for pinning in general; pre-releases are left alone as deliberate. Three version components are required, which is what keeps it away from code — `speed==1.5` is valid Python and untouched, `x==1.2.3` is not Python at all. Audited over 1,169 logs (77 MB): 4 distinct rewrites, all genuine dependency pins, none in code.

**The stdlib half.** The same run's env self-heal read that build error and ran `pip install distutils`. It failed, but a name that belongs to Python itself is exactly the name a squatter would register — the supply-chain hazard `_missing_third_party_module` already refuses for project-local names. `_is_stdlib_module` now refuses both current `sys.stdlib_module_names` **and** modules since removed (`distutils`, `imp`, the PEP 594 set, `lib2to3`), because a 3.12+ interpreter no longer lists them while `No module named distutils` still means old code, never a missing package. Third-party names heal exactly as before, and a test pins that.

Not addressed: the agent reaching for `winget` / Build Tools at all, and rebuilding the venv on another interpreter. Both are `run_command` sandboxing — the documented hole — and removing the invented pin removes the incentive for both.

### Unsatisfiable Evidence Policy (cli.py)

`require_independent_evidence: true` can be decided **before the first step runs**. Independent evidence is exactly three things — user `acceptance_cmds`, a pre-existing test file the run leaves byte-identical, or a contract the seeder wrote — and the seeder was, when this was measured, Python-only end to end (`SEED_BASENAME` is a `.py`, `evidence` filters `.py`, `seed_strength` is an `ast` analysis). A greenfield JavaScript build therefore had none of the three no matter how well it went. The served set has since grown five times — JavaScript, Go, Rust, Java, C/C++ — and `seedable_language()` is the single source of truth the pre-flight now asks, precisely so this warning cannot go stale again.

Measured 2026-08-19: a run executed all 20 steps, passed every gate, built clean and ran its own suite green, then exited non-zero on the last line with *"nothing outside this run's own output verified it"* — 691k tokens to reach a verdict that was already fixed at startup, phrased so it reads as the model's failure. The condition is now checked once the language, the config and the pre-existing snapshot are all known, and says what would satisfy it. Warned rather than refused: the artifacts are still worth having, and `acceptance_cmds` can be added and the run resumed from its checkpoint.

**Module systems are per file too** (`dependency_check.py:_module_system_of`), which is the same mistake one layer down and the half that actually turned a gate red. The fix prompt asked one run-wide question — does *any* file in memory contain `import ... from` — so a single React component made the answer ESM for the whole repo, and the CommonJS branch sat in an `elif` it could never reach. The Express module's fix prompt was told "Project uses ES Modules", rewrote `module.exports = {...}` into `export function`, and dropped every declared export; `GateLedger` then reported the previously-green gate 4.2 as a REGRESSION and the monotonic check called it a GATE CONFLICT, telling the reader to go fix a `verify:` line that was correct all along. Node decides this from the nearest `package.json`, so the check now walks up from the file (`.mjs`/`.cjs` first, then the nearest manifest — one with no `type` still bounds the package and defaults to CommonJS, then the file's own syntax). Files that disagree are **named individually rather than averaged**: in a two-root repo the average is wrong for one of the roots, and picking either silently corrupts the other.

### Suite Authority Over Gates (cli.py `_green_suites_contradicting`)

When a previously-green gate regresses, `_enforce_monotonic_gates` normally rolls the wave back. One escape hatch exists: if the task's own **test suite** is still green and only inline gates are red, the suite is treated as the better authority — it is where requirements like "2000+ frames without the player moving" live, and a planner's `python -c "assert p.can_move()"` is only a guess at the same thing. The run is not rolled back, and the log tells the reader to go fix the plan's `verify:` line.

That claim is strong enough to need earning, and it was not. Measured 2026-08-19: the suite speaking for the whole task was `cd frontend && npm run test -- --run`, whose script the agent had written as `vitest --passWithNoTests --run` and which reported **No test files found**. It overruled a genuine regression on `backend/services/authValidation.js` — a file two directories outside anything it could have run — and printed `Fix the plan's verify: line`, over a gate that was correct. The gate was red because the dependency-fix round had rewritten that CommonJS module into ESM and dropped its exports.

Two conditions now gate the escape hatch, one for each half of the failure. **The suite must have run something**: `_EMPTY_SUITE_RE` reads the recorded output, because a green verdict is not self-describing — every runner exits 0 on an empty collection and `--passWithNoTests` is an explicit request for exactly that, so the exit code cannot distinguish "nothing was wrong" from "nothing was checked". `GateLedger` therefore keeps each gate's last output, not just its pass/fail. **And the suite must cover what it overrules**: `_suite_covers` compares working directories, the one thing both commands always state — a suite rooted at the repo covers everything, while a suite rooted in `frontend/` says nothing whatsoever about a gate that runs at the root against `backend/`. Returning `[]` remains the safe answer at every step, and the original Pac-Man case (a root `unittest discover` that ran 12 tests, versus an inline gate) is pinned by `tests/orchestrator/test_monotonic_suite_authority.py` to confirm the protection is not lost.

### A Unit Suite Never Covers The Build (cli.py `_is_build_gate`)

The suite-authority escape hatch above asks two questions of a green suite
— did it run something, and could it have covered the gate — and both
were yes for `npm test` against `npx vite build`, which is the wrong
answer. vitest and jest transform modules on demand; they never bundle,
minify CSS, or emit `dist/`. A green unit suite says nothing about
whether the production build still succeeds.

Measured 2026-12-28, react-todo on glm-5.3. The smoke test's style repair
left an orphaned block after a closing brace in `src/index.css`;
`vite build` died on the minifier (`Invalid token in pseudo element`),
vitest stayed green, and this rule reported GATE CONFLICT with the advice
"it asserts live behaviour on a freshly-constructed object" — over a
wave-7 snapshot that built and passed all four external probes, the
shipped contract and its own seven tests.

A failing gate that runs a production build or a compiler (`npm run
build`, `vite build`, `next build`, `tsc`, `cargo build`, `mvn package`,
...) now makes `_green_suites_contradicting` return `[]`, so the ordinary
rollback runs. One such gate among the red ones is enough, because a
rollback is all-or-nothing. A pre-existing test used `cd frontend && npm
run build` as its example of a gate a suite *should* overrule; it was
asserting the defect, and now uses an inline check in the same directory.

### A Stage That Writes Source Is Gate-Checked Under Its Own Name (cli.py `_check_advisory_stage`)

`_enforce_monotonic_gates` must run after every stage that can write source, and its docstring listed each wave, the bulk-test fix round and the smoke-test repair loop — not **wiring verification**, which applies an LLM fix to source files too. Measured 2026-09-13, a single-file pygame pinball run: gate 2.1 passed after wave 2; WiringVerification rewrote `pinball.py` so `PinballGame()` built a font before `pygame.init()`; nothing looked until the smoke test's re-check, which reported **"smoke-test fixes broke 1 previously-passing gate"** — the smoke test had fixed nothing — rolled back to the wave-2 snapshot, and failed the run. The rolled-back tree passed the gate, launched, and passed its independent contract 3/3; the ghost said `failed-but-clean`.

Two defects, one fix. The regression was **misattributed**, because an unchecked stage's damage surfaces at whichever checkpoint runs next — so the smoke test also launched a tree that was about to be discarded. And the verdict was **wrong for an advisory stage**: wiring verification never fails a run when its fix fails, because the tree before it already passed every gate; discarding its edits returns to exactly that tree. `_check_advisory_stage` runs the ordinary monotonic check under the stage's own name, right after wiring and before the smoke test, and when it rolls back it **measures the tree it rolled back to**. Green → the run stands, with a warning naming the discarded stage. Still red — a GATE CONFLICT (which never rolls back) or a rollback that could not happen — fails exactly as before, so a red gate is never reported as success. Deliberately not applied to the smoke-test stage: a smoke fix exists because the app crashed at launch, so rolling it back restores a crashing app and failing is right. `api.py` has no snapshot machinery, so this is CLI-only.

### A Style Repair Is Advisory Too (smoke_test.py `smoke_repairs_were_advisory`)

The smoke stage was deliberately left out of `_check_advisory_stage`: a
launch fix exists because the app crashed, so rolling it back restores a
crashing app. That reasoning is about *why* the stage edited, and the
smoke stage edits for two different reasons. The style-coupling repair
runs only **after** the production build has passed, so rolling it back
restores a tree that works.

Same incident as above. With the build-gate rule fixed the run still
failed, because the smoke stage failed unconditionally on any red gate.
`run_smoke_verification` now records which kinds of repair it applied
(`launch`, `build`, `style`), and the CLI routes the stage through
`_check_advisory_stage` only when `style` is the **only** one — any launch
or build fix, or a path that records nothing, keeps the old rule.
Replayed on the real tree: before, GATE CONFLICT, run failed, broken build
left on disk; after, rolled back to wave 7, run stands, tree builds.

The repair is also held to the build in the first place.
`_held_gates` keeps gates that **name** a stylesheet or the markup, and a
build gate names neither, so the repair exited green on the style check
alone. The build command that passed moments earlier is now added to
`--keep-gates`: a fair exit condition, and the one a CSS edit is likeliest
to break.

### Evidence Provenance (orchestrator/evidence.py)

Separates two verdicts that used to be one: **completed** (the plan ran without a step failing) and **verified** (something the agent did not write in this run agreed). Measured over six A/B runs of `pacman-strict` against external probes: both agent-loop failures printed `All tasks completed successfully!` over a Pac-Man whose player could not move at 1/60, while both classic-path failures failed their own tests and said so. The loop iterates until the gate is green, and the gate was a suite it wrote in the same run — every declared postcondition genuinely held, and nothing in the pipeline was positioned to notice that all of it was self-authored.

Independent evidence is exactly two things: **user-supplied `acceptance_cmds`** (config/`ACCEPTANCE_CMDS`), the one instrument the model neither wrote nor can edit — and so the only check allowed to fail a run on its own — or a **pre-existing test file the run left byte-identical**, snapshotted by hash before the first step next to the ghost's pre-state. Hashing rather than presence is the point: a seeded test the agent rewrote is the oldest cheat there is, so modifying it forfeits independence and is reported as such.

A **seeded** contract is demoted in one direction only: it establishes evidence when it passes, and cannot convict the code when it fails. `acceptance_cmds` is described above as the only check allowed to fail a run on its own precisely because the model neither wrote nor can edit it — and a seeded contract, however early it was written, was written by a model. Measured across three of four consecutive runs it failed artifacts that scored 20/20 against external probes: once by a `finally: userExit()` after every assertion had passed, once by requiring the token `reset` where the code defines `reset_game`, and once by demanding the snake accept a reversal its own test name said must be refused. That last one is the shape no static check reaches — not weak, not grepping, not mocking, just semantically wrong and confidently expressed — which is the argument for the demotion rather than for another detector. A suite the *user* wrote keeps every bit of its authority, decided from the stamped header.

Surviving that hash check is necessary and **not sufficient — the file must also be run**. `classify` used to report survivors as having "passed" on the strength of `tests_ran`, a flag meaning the pipeline ran tests of its *own*; it never executed the surviving files. Measured twice on two different models: `Evidence: independent (pre-existing-tests) … passed` over a contract that errored on 22 of 23 tests (2026-08-17), then again over one that errored on 2 of 2 (2026-08-18), both satisfying `require_independent_evidence: true`. The word was asserted, never measured, in the layer of last resort. `run_pre_existing_tests` now executes them and the verdict is tri-state: passed → independent; **failed → its own kind** (`pre-existing-tests-failed`), because the one instrument the run did not author disagreeing with it says more than absence of evidence; could-not-run → honest, and never a pass.

A greenfield build has neither, so `acceptance_seed.py` writes one from the task text before the first step runs (see that module for why *when* is the whole mechanism). A generated suite that **mocks the system under test is refused** — rule 5 of the prompt said no stubs and nothing enforced it, so one run seeded a contract patching `panda3d.core.ShowBase.__init__`, an attribute that does not exist, and 22 of its 23 tests errored while still being counted as that run's independent evidence. No file is the honest outcome; an unrunnable one says the same thing while looking like proof.

A suite that runs is still not necessarily a *check*: `seed_strength.weak_contract_reason` is `shallow_gate_reason`'s counterpart for the contract, which had none, so its strength was luck of the draw. Measured across three runs of one prompt on two models: 23 mocked tests, then 2 asserting rendered colours and a changed cell, then **1 asserting only that the process had not exited** — which earned `Evidence: independent (pre-existing-tests)` entirely honestly, and would pass over any program that starts. An assertion counts as substantive when it can separate two implementations, which rules out liveness (`poll()`, `returncode`), existence (`hasattr`, `assertIsNotNone`) and tautologies (`assertIn(state, ("a","b"))` admits every value the code can produce); two are required, since one is within reach of a stub written to satisfy exactly that one. A weak draft is **repaired once** with the specific complaint, the same shape as `repair_verify_commands` — and if the retry is still weak it is *kept, not refused*, because a shallow check that runs still catches a crashing artifact, with a WARNING naming what it can and cannot catch. Its skip rule was "a suite already exists", which was too coarse by one case: a suite **this module seeded for a different task**. Measured across four runs in one directory — a contract seeded from a "cube collector" prompt survived the prompt being rewritten into a Snake game, and every later run logged `skipped: already predate the run and are stronger evidence` and then `Evidence: independent (pre-existing-tests)` over a file asserting only that `main.py` does not exit within five seconds, which holds for any Panda3D script that starts. The banner read identically to when the check genuinely matched the task. The seed now stamps a header carrying the task fingerprint and a hash of the body it wrote, and re-seeds when the task no longer matches. Both halves earn their place: without the task hash a stale contract is indistinguishable from a current one; without the body hash, re-seeding would silently discard hand edits — a file whose body has moved is treated as adopted by its editor and left alone, the same refusal `ghost_heal` makes. A file with no header is never ours to replace, so a suite predating this mechanism keeps counting as evidence and is never clobbered.

Passing is not the same as *discriminating*. `Evidence.shallow` separates a check that could have failed and didn't from one that could not have failed at all — measured 2026-08-18 across two consecutive runs, one verified by a contract with seven discriminating assertions and the next by one asserting only that the script existed and its process had not exited, both printing the identical banner with a mid-log WARNING as the whole difference. `shallow_survivors` reads the surviving files at verdict time rather than trusting what the seeder remembered, so a *user's* thin suite is judged exactly as a generated one; one substantive survivor among thin ones clears it. It does **not** flip `independent` — the shallow check is independent and did run, so calling it self-authored would be a different lie, and failing every run whose task admits only a simple contract would be false precision. It changes the claim (`Tasks completed — verified only that it runs, not that it works.`), not the outcome.

A failing `acceptance_cmds` is **evidence, not the absence of it** — the mirror of `pre-existing-tests-failed`, which already carried this reasoning one layer down. `classify` handled the command passing and let it *failing* fall through to the self-authored branch, whose advice is "Supply `acceptance_cmds` in .agentchanti.yaml": addressed to a user who had already supplied them, about a run those very commands had just failed. Measured 2026-08-19 run 29, where the check correctly failed an artifact whose login issued a `randomUUID()` token that no route ever verified (`sessionsByToken` written and never read, no middleware, and a dashboard page making no API call at all). The run exited non-zero, which was right, and then reported `Evidence: self-authored … the run marked its own homework`. Both halves of that explanation were wrong: an independent instrument had run, and it had disagreed. `acceptance-commands-failed` says so, and is the strongest negative verdict this module can report.

Absence of independent evidence is **not a failure** and never flips `pipeline_success` on its own — a greenfield build honestly has no pre-existing suite, and failing every such run would be false precision. It changes what the run may *claim*: the banner becomes `~ Tasks completed — but nothing independent verified them`, `TaskResult` carries `verified`/`evidence`, and the log emits a parseable `Evidence: ...` line (the A/B harness now prints it as its own column, because `claim=True` alone was the misleading part). Set `require_independent_evidence: true` to make unverified exit non-zero.

### Retrying a Failed Acceptance Check (evidence.py `repair_failed_acceptance`)

`acceptance_cmds` ran **once, at the very end, with nothing after it**. A plan that simply never built what the contract requires therefore failed the run outright, after every one of its own gates had passed — because the pipeline verifies what the *plan* declares, and no gate can catch an absence nobody declared. Measured 2026-08-19 run 29: 765k tokens and 13 minutes to discover on the final line that the backend had no protected endpoint, a fact already settled at 23:42 when the plan chose `randomUUID()` sessions and never installed a JWT library. `sessionsByToken` was written and never read, there was no middleware, and the dashboard page made no API call at all.

A failing acceptance check now gets the same bounded recovery every other failure in the pipeline gets, in `cli.py` and `api.py` alike so the two cannot diverge.

**What makes this safe is the write refusal, and it was inert.** `_acceptance_refusal` reads `self._acceptance_files`; `cli.py` sets `memory._acceptance_files`; and `protect_acceptance_files` — the only thing connecting them — was called **nowhere outside a test**. The existing test called it directly, so it passed while production could overwrite its own frozen contract; demonstrated 2026-08-20 by driving `build_step_tools` and writing the check. `build_step_tools` now transfers it, and the new test goes through that function rather than the method, because the seam is the wiring. This had to land *first*: until the retry existed nothing in a run had any incentive to touch the check, since it ran once with nothing after it — retrying until green makes rewriting the contract the cheapest path to green. With the guard live, the cheapest path is to build the missing thing, which is the entire point. Reading stays allowed; the model must see what it has to satisfy.

**"Until green" is bounded twice**, because an unbounded loop against a contract nothing can satisfy would spend the whole budget proving it. `acceptance_repair_rounds` (default 3, 0 disables) caps the attempts, and a **progress requirement** stops early when a round leaves the failure byte-identical — `observe_gate_verdict`'s reasoning, that a measurement which does not move while the code does is not measuring the code. The final round escalates to `models.escalation`, as `_run_diagnosis_loop` does.

**The banner stays honest about it.** `Evidence.repaired` is modelled on `shallow`: it does **not** flip `independent`, because the check was never edited and really did run and really did pass, so the evidence is genuinely independent — what changes is the claim. `All tasks completed successfully!` and `All tasks completed — verified after 2 repair round(s).` are different results, and averaging them in a benchmark would hide exactly the variance worth measuring.

### A Contract Nothing Ever Ran (acceptance_seed.py `verify_contract_runs`)

Every check the seeder had was **static**. `_looks_like_a_suite` compiles the source, `mocking_reason` reads its imports, `weak_contract_reason` walks its AST — and not one of them executes it. Every measured failure of a seeded contract has been a **runtime** failure, so the entire ladder was blind to the only defect class that actually occurs.

Measured across four runs of the Panda3D-Snake prompt, 2026-09-08/09 (two on this branch, two on `main` — the defect is not a regression, it is original):

    ambient_lights[0].getColor()[:3]   TypeError — LVecBase4f has no slice
    self.win.requestProperties(...)    AttributeError — it is a GraphicsBuffer
    a DirectGui label's text, scraped  AssertionError — no label exists headless

All three compile. All three were trusted. All four artifacts scored 17–18/18 against an external probe, so in every case the instrument was wrong and the code was right.

They cluster in **framework introspection** for a structural reason, and that reason is the same one that makes the seeding work at all: the contract is written *before any code exists*, which is what makes it independent — and also means it cannot name the artifact's own API. To assert anything concrete it must anchor on the only vocabulary it can predict, the framework named in the task. Framework introspection is then the worst possible thing to write blind: version-dependent (`setTitle` vs `WindowProperties`), environment-dependent (windowed vs headless), and unrunnable by its author.

The contract genuinely cannot be executed when it is written — there is nothing to import yet. The first moment it *can* be is as soon as the code exists, and that is where this runs, per wave next to `_ghost_resolve_wave`. Previously the first execution was `run_pre_existing_tests` at the very end: one such contract was swept into a step's own gate by a planner-declared `verify: python -m unittest -v` (bare discovery collects it alongside the run's tests) and cost **30 turns, an escalation and 402k tokens** proving a broken instrument right, over a game whose own suite was 5/5 green.

What it repairs is deliberately narrow. **A crash is repaired; a failed assertion never is.** unittest already draws that line — an ERROR is the instrument breaking, a FAILURE is the instrument judging — and at this point in a run the code is legitimately incomplete, so a contract that disagrees with it may be entirely right. Rewriting the check because it says the code is wrong is precisely the cheat this module exists to prevent. `ModuleNotFoundError`/`ImportError` is not a defect either, just code that does not exist yet, and defers to the next wave.

Three refusals bound the repair, because a crash is trivially "fixed" by checking less: a repair that **mocks** the system under test is rejected, one with fewer substantive assertions than the original is rejected (`_substantive_count`, the same ranking the weakness repair uses), and one that **still crashes** restores the original — two broken contracts are not better than one. A file with no seed header is never touched, so a user's own suite is out of scope entirely.

The caller **must** apply the returned digest to its pre-existing-test snapshot, and both `cli.py` and `api.py` do. Without it the repair reads downstream as "the agent edited the contract" and forfeits the very independence it was protecting — `surviving_pre_existing_tests` re-hashes from disk precisely so that no one can claim otherwise.

**Per wave is not enough on its own.** The check defers while the contract cannot import the project, which is the right answer mid-run and a meaningless one at the end. Measured 2026-09-12: the project became importable only during the post-wave phases (bulk test, wiring, smoke), so all seven per-wave checks deferred, the check never ran once, and the contract's first execution was the verdict itself — with no chance to repair. A `final=True` call after 13.7 closes it: the deferral branch becomes a warning naming what is actually wrong, since there is no later wave to defer to.

It costs **no LLM tokens unless the contract crashes** — a pass, an assertion failure and an unimportable project all return before `_generate` — and the one subprocess it spends is handed forward via `last_contract_run()` to `run_pre_existing_tests(prerun=...)` rather than paid for twice, which matters when the contract plays a real session (4.4s in the measured run). `_LAST_RUN` is invalidated whenever a failed repair restores the original, so the verdict can never be given a result for bytes no longer on disk.

**And a cached result is only valid for the bytes of BOTH the instrument and the artifact.** The paragraph above tracked the instrument alone, and the next run proved that is half a guard. Measured 2026-09-12, a single-file pygame pinball run that shipped a working game, passed every gate, and exited 1 on `the seeded contract failed (FAILED (failures=1))` — over bytes that pass 5/5 when run by hand. The contract was executed **once in the whole run**, at 22:20:05, after wave 1: a CMD step that created a venv. `main.py` was written by wave 2 at 22:22:23, and the verdict at 22:22:30 was handed the 22:20:05 result — a measurement taken two minutes and eighteen seconds before the artifact's only source file existed.

Three defects lined up, each of which alone would have prevented it.

**An import error is only how a contract that *imports* the project reports a missing project.** This one reached it through a subprocess — `runpy.run_path("main.py")` inside `subprocess.run(...)`, asserted via `assertEqual(completed.returncode, 0)` — so a project that did not exist yet surfaced as an ordinary assertion *failure* over a `FileNotFoundError`, with no import error anywhere for `_NOT_READY_RE` to see. `_not_ready_reason` now reads a missing **Python source file** as well, scoped deliberately: a contract complaining a module is absent is "not built yet", while one complaining a save-file or an export is absent has genuinely judged, and a test pins that the second is still a verdict.

**A repair budget and "nothing more to check" are different questions, and one variable answered both.** The failure set `_REPAIR_STATE[path] = max_repairs`, which retired the check entirely — so the `final=True` call added one commit earlier returned at the budget guard without executing anything, and the gap it exists to close stayed open. `_JUDGED` now carries "no new information this wave" while `_REPAIR_STATE` stays purely a repair budget, and **the final check always runs the contract** whatever the mid-run bookkeeping says. That costs nothing net: `run_pre_existing_tests` needs a fresh result and would otherwise pay for this very subprocess itself. A mid-run disagreement is also the least conclusive state there is — the code is incomplete by construction — so it no longer spends the budget at all.

**Only the final check may record a result for the verdict.** A per-wave run measures an unfinished tree and has no business reaching the end of the run; `_run_contract(..., record=final)` enforces what the previous commit's reasoning already assumed, that the saving is sound *because* the final check runs immediately before the verdict with nothing in between.

Replayed against the real artifact: before, the final check never executes (1 contract run) and the verdict reports `FAILED (failures=1)` → exit 1; after, it defers at wave 1, runs at the end, and reports `1 pre-existing test file(s) ran and passed` → exit 0. 4 of the 6 new tests fail against the prior code; the other two are the guards that keep a settled contract from being re-run every wave and keep a genuine missing-file finding a verdict. Worth stating plainly: this made the verdict *worse* than before the caching existed, because without the handoff `run_pre_existing_tests` would have executed the contract fresh and it would have passed — an optimisation that changes an answer is not an optimisation.

**It waits for the last step that writes code** (`code_pending`). Of ten
archived "the contract CRASHES" reports, nine were a function, module, page or
tool a later step added, and each paid for up to two repairs of a sound
contract. The crash that was real came after the last CODE step, so it is
still repaired before the TEST steps. The two rules below still matter when
only CMD or TEST steps are left.

**A file a later step will write is the plan's fact, not a guess.** The missing-`.py` rule above is a heuristic for "not built yet", and the next measured run fell straight past it. 2026-09-15, a 12-step Snake run on 0.8.1: after wave 6 the contract reported `FAILED (failures=3, errors=1)`, and the one *error* was `Path("README.md").stat()` → `FileNotFoundError` — README.md being the declared target of step 5.2, which ran in wave 7. Read as a broken instrument, it drew two repair attempts (26k tokens, ~3 minutes with the wave blocked), both rejected, and the unmodified contract passed 5/5 at the end. The per-wave call now passes `pending_targets` — every `target:` of a step in a later wave — and a missing-file error naming one of them defers exactly like an import error. Matched per *line*, so an assertion message mentioning a pending file does not excuse a genuine crash elsewhere, and never at `final=True`, where nothing is pending and a missing file is real. Replayed on the run's own wave-6 snapshot: 2 repair calls before, 0 after.

Two halves of the repair request are load-bearing, and a live run found both missing. **The contract itself goes in the prompt.** Without it the model is being asked to fix a file it cannot see, under a base prompt whose framing is *"BEFORE any code exists"* — and it did the only thing that framing allows: regenerated from scratch, concluded the task named no importable module, and returned a contract whose single test was `self.fail(...)`. The strength guard caught that, so nothing was written, but the request was malformed. Its own prior output is safe to show; the **artifact is not**, because a contract shaped by the code it judges is no longer independent of it, and a test pins that the source never reaches the prompt. **And the repair is asked more than once**, for the reason the weakness repair directly above it already documents: measured live, the single attempt came back having burned all 16,384 output tokens on reasoning (`Response hit the output-token limit`), which is an unusable *response*, not a repair that was judged and rejected — spending the budget on it left the contract broken and the run ended exactly as it would have without any of this.

Verified twice. Replaying all three measured incidents against their real artifacts: the two crashes request a repair carrying the actual traceback, and the assertion failure is correctly left alone. Then live, against a planted contract that compiles, imports the built project and raises `TypeError` — `runs=False, FAILED (errors=1)` before, `runs=True, OK` after, the header's task hash unchanged, still 2 substantive assertions, no `self.fail`, no `skipTest`, no `try/except`, and the repair touched only the crashing expression. The known hole is the third incident: a contract that runs and is simply *wrong* is still only caught at the end, where a seeded contract cannot convict the code anyway.

**The first generation is asked more than once.** Every rejection in the
seeder retries — mocking, interactive, structural, documentation, weakness
— except the one generation that decides whether a contract exists at all.
Measured 2026-09-16 on benchmark task `django-webapp`: the seeding call
logged `completion=9679` after 2m43s and returned nothing usable, so
`response was not a usable test module` ended it. The run then built a
Django app that passed all four ground-truth checks — `manage.py check`,
`manage.py test`, `/` -> 200, `/dashboard/` -> 302 — and exited 1 anyway,
because with no contract there was nothing independent left to verify it.
An unusable *response* is not a contract that was judged and refused, which
is the reasoning the repair path directly above already carries.

### A Django Contract Refused For Its Import Line (acceptance_seed.py `_unusable_reason`, `_with_django_setup`)

`_looks_like_a_suite` required the literal text `import unittest`.
Measured 2026-12-29, django-webapp: both seeding replies were refused,
nothing independent was left, and a working site exited 1. The log gave no
reason, so it took three fresh samples of the same prompt to find it: two
of the three opened `from django.test import TestCase` and were refused,
and all three were sound. The check now reads the syntax tree (a class
with a test method, and either a unittest import or a `*TestCase` base),
logs why it refuses, and puts that reason in the retry prompt.

**Accepting them was only half.** None of the three could run:
`python -m unittest` loads no settings and creates no test database, which
is what `manage.py test` adds. `_with_django_setup` prepends that setup,
finding `manage.py` up to two folders down and reading the settings module
from it. It is ours rather than the model's because the model writes
before the project exists and cannot know that name. It uses a test
database, never the project's own. With no `manage.py` yet it raises
`ModuleNotFoundError`, so the per-wave check defers as for any unbuilt
project; a missing template, URL name or table defers too, because
Django's test client re-raises what a view raises and those would
otherwise read as the contract crashing. All three samples pass against
the finished site from that run.

At the end of the run those errors are reported as a likely defect in the
**project**. The first live run after the fix earned that: 8 of 9 tests
passed and the ninth hit `NoReverseMatch: 'password_reset_confirm'`, a
reset email linking to a route nobody wrote, so the page returned a 500
for any registered address. Every gate and external probe had passed.

**The project's own runner may collect it too.** Measured 2026-12-31: a plan
gated on `python spacious_site/manage.py test`, which from the root finds
this contract. Our `setUpModule` then raised, because that command had set
the test environment up already, and the model overrode `TEST_RUNNER` to get
past it. Five of the site's ten tests broke and the run claimed success. Both
archived runs with that gate hold such an override. A second setup is now
skipped, and the runner's own is used. A contract that wrote its own setup
(1 of 24 archived) is left alone, so its clash moves the gate into the
script's folder instead (`suite_beside_its_script`), for that error only.

**Half a setup is not a setup.** `_with_django_setup` skipped any contract
that called `django.setup()` itself. Measured 2026-12-30: one did that with no
path to the project one folder down and no test database, so it never
imported and a working site had no independent evidence. Only a contract that
also builds its test environment is left alone now.

**The restore has to know which bytes are the contract.** Measured
2026-12-30, two django-webapp runs: a repair crashed, the original was
written back, but `_SEED_BYTES` kept the repair, so the next
`restore_seeded_contract` read the original as tampering and wrote the
rejected repair over it. The digest no longer matched, the evidence was
forfeited, and a site the original contract passes 8/8 exited 1.
`_remember_seed_bytes` now reads the file back as bytes, after the original is
restored too; a text-mode round trip also changed line endings on Windows.

### A Contract The Run Wrote Cannot Fail The Run (evidence.py `seeded_contract_was_the_only_witness`)

The detectors above close one contract mistake each, and the next run found another. Measured 2026-09-13..15 on one prompt: four consecutive runs exited 1 over working games, each on a different mistake — README wording, `parents[1]` from the project root, a Win32 window lookup that could never match a venv child process, and the exact text `>=2.5`/`<3.0` in requirements.txt (the plan wrote `pygame~=2.6`, which satisfies it). Every one was verified by hand: the code was right. The failing mechanism was unchanged since 0.7.0; what made it fire was that `require_independent_evidence` turns "nothing independent verified this" into exit 1, and a seeded contract that did not pass was the only candidate — the model grading the model, which the demotion rule already refuses to let convict the code.

So when **every** surviving independent candidate is a contract this pipeline seeded and none passed, the flag warns and reports the run as NOT independently verified instead of failing it — in `cli.py` and `api.py` alike. Everything else keeps the failure: user `acceptance_cmds`, a user-authored surviving suite, no evidence at all, and a seeded contract the agent **modified** (it no longer survives the hash check, so tampering still fails the run).

The seeding prompt was restored to the 0.7.0 prompt verbatim at the same time. It had grown from 7 rules / 2,132 chars to 11 rules / 4,143 chars — one rule per observed mistake — without improving the failure rate, and the first contract written after a Windows platform note walked the Win32 desktop. The detectors stay (they cost nothing unless they fire), and their guidance moved into the repair notes, sent only to a contract that actually made the mistake.

### A Contract Shipped With The Tool Is Not One The Run Wrote (acceptance_seed.py `is_builtin_contract`)

The demotion above — a seeded contract may establish evidence but never
convict — rests entirely on **model authorship**. The built-in contracts
(`agentchanti/contracts/*`) exist precisely because model-written ones were
wrong, and nothing in them is authored by the model being judged. But they
carry the same seed header, and the header was all `_was_seeded` read.

Measured 2026-10-18, react-todo on glm-5.3: the run built essentially
nothing — no `src/todoStore.js`, no `src/TodoApp.jsx`, no build or test
script. The shipped JS contract **correctly failed it**, the verdict read
"it was written by a model in this run, so it ... cannot convict", the
only-witness rule excused it under `require_independent_evidence`, and
the run exited 0.

`is_builtin_contract` decides by **content**, not a header flag, so no file
can claim it: the body must equal a shipped contract's bytes exactly. An
edit, or a `verify_contract_runs` repair, makes it model-touched again.
A failing shipped contract carries `BUILTIN_CONTRACT_FAILED_MARKER` and
fails the CLI run **unconditionally**, the rule a failing `acceptance_cmds`
follows, whatever `require_independent_evidence` says. This makes it
stronger than a user's own pre-existing suite, which still convicts only
under that flag — deliberately: the shipped contract is installed fresh
for this task, so its failure is about this run. It gets no repair rounds.
The pre-flight `_prompt_for_acceptance_cmds` takes `builtin=` and names it
as what it is — independent of the model, but a floor that knows nothing
about the task — instead of "a contract this pipeline writes itself".

Verified end to end with real `node`: on an empty project the contract
fails with the incident's exact tail (`} |  | Node.js v22.18.0`) and is
now a conviction; on a correct artifact it passes. api.py does not seed
contracts yet, so only the shared only-witness rule reaches it.

### Asking For Evidence Before Spending The Run (cli.py `_prompt_for_acceptance_cmds`)

`require_independent_evidence` is satisfiable three ways and they are not equally strong: user `acceptance_cmds`, a user's own pre-existing suite, or a contract this pipeline seeds. The pre-flight above already refuses to let an **unsatisfiable** configuration run silently. This is the same argument one notch weaker — satisfiable, but only by an instrument nobody outside the run wrote, which is the case that produced all three false verdicts above.

Asked at plan time, before a token is spent, because that is while the answer is still cheap; the alternative is learning on the last line that the whole run rested on a check the run wrote itself. Interactive sessions are prompted for commands and adopt them into `cfg.ACCEPTANCE_CMDS` (appending, never replacing) and into `_acceptance_files`, so anything supplied is immediately read-only to the agent. `--auto` is warned rather than prompted — an unattended run must not block on a question nobody can answer — and a closed stdin is treated as declining, not as an error. Declining always continues: the artifacts are still worth having, exactly as the unsatisfiable branch reasons.

The discriminator is `_was_seeded`, not the presence of a test file. Counting the seeded contract as "a pre-existing suite" would report the strong case for the weak one, and the prompt would never fire in the single case it exists for.

### A File Labelled "Full Source" That Was Not (agents/intent.py `_read_file_range`)

`_read_full_file` capped at 300 lines and headed the result `(full source)` regardless of what it had actually read. It also appended `... (N more lines)`, so the model was told two contradictory things at once — and then given no way to resolve them: `KB_SEARCH` returns symbol chunks, `FIND_USAGES` returns callers, and `RUN_CMD`'s allowlist (git / ls / grep / test runners) contains **no file reader**.

Measured 2026-09-10. `pinball/table.py` is 454 lines; the agent received lines 1-300 under a header promising the whole file, and spent three iterations asking in prose:

    Iteration 1: KB_SEARCH 'table.py full source including complete build_table'
    Iteration 2: KB_SEARCH '...lines 303-454 including rail helper and all...'
    Iteration 3: KB_SEARCH '...lines 330-454... do not truncate'

It named the file's exact last line (454), so it knew precisely what it was missing. ~28k uncached prompt tokens later it concluded having never seen the second half of `build_table` — the exact function the task was about ("changing the shapes of board"). The model behaved correctly throughout; the tool misreported its own limits, which is the same failure shape as a contract that leaves a window open or a runner that says `NO TESTS RAN`.

Three parts, all fixed. The **header now states what was read** (`(complete, 454 lines)` or `(lines 1-800 of 1200; TRUNCATED)`), never `full source` over a partial read. The **cap moved to 800 lines**, which covers ordinary modules on the one path whose own comment says semantic snippets are insufficient. And **`READ_FILE: <path>[:<start>-<end>]` exists**, bounded at 600 lines per call, so the model can act on the truncation notice — which names it explicitly, and says outright that KB_SEARCH cannot return the rest.

Path handling is the part worth guarding: the first cut used `rel.lstrip("./")`, which strips *characters* rather than a prefix and silently turned `../../../etc/passwd` into `etc/passwd` — a traversal neutralised by accident rather than refused, and legitimate relative paths mangled the same way. Resolution now goes through `os.path.commonpath` against the project root, and a test asserts the refusal rather than the accident.

### Three Letters Inside An English Word (language.py `_keyword_pattern`)

`detect_language_from_task` tested each keyword with a plain `in`, and its answer **outranks** `detect_language()` — the function that reads the manifests and source files actually on disk (`detect_language_from_task(task) or detect_language()`, in both `cli.py` and `api.py`). So three letters inside an ordinary English word decide the language of a project that is sitting right there.

Measured 2026-09-10, on an existing Panda3D project with thirteen `.py` files and a `requirements.txt`:

    Task: Fix the ball is getting struck in the corners by changing the
          shapes of board, Also add more bouncing trigger objects
    Language: go (Go)
    Performing pre-execution baseline test analysis via go test ./...
    [Executor] Test runner `go` is not installed or not on PATH.

`gin` is a Go web framework and it sits inside "chan**gin**g". The run then ran the wrong baseline command, fed a wrong directive into planning (*"Initialize or repair the test environment if needed"*), and spent an LLM call correcting itself (`LLM corrected language: go → python`). The self-correction is why this was survivable rather than fatal — and why it went unnoticed.

Surveyed across ten ordinary task strings, **nine** picked up a false language: `gin` inside changing/engine/login/plugin/margin/imagine/origin, `rust` inside frustrated/crusty, `node` inside nodes, `vite` inside invite, `nest` inside nested/honest, `pip` inside pipeline. After the fix, one — `pip-free`, which genuinely does contain `pip` as a hyphen-delimited token, and resolves to the default language anyway.

Boundaries are **alphanumeric lookarounds, not `\b`**, because several keywords legitimately begin or end with punctuation — `c#`, `c++`, `.net`, `next.js`, `create-next-app` — and `\b` places its boundary between `c` and `#`, silently losing them. A test pins those specifically. Hyphen counts as a boundary, which `create-next-app` requires.

The ordering is left alone: a keyword guess outranking the disk is right for a greenfield run, where an empty directory offers no other signal, and it is what lets "build me a Django app" work in an empty folder. With whole-token matching the guess no longer fires on prose, which is what made the ordering dangerous.

### A Contract That Needs A Human (acceptance_seed.py `interactive_reason`)

`unrunnable_gate_reason` refuses a gate this platform's shell cannot execute, because no output of the step could change the verdict. An **interactive contract is the same category one layer over**: no behaviour of the code can make it finish. The weakness, mocking and source-grep screens all ask whether the contract checks the right thing; none asked whether it can ever terminate.

Measured 2026-09-10, a 3D pinball run. The seeded contract opened a **Tkinter window** and asked a person to watch the game and type scores in:

    score_before = self.integer("Score before the final scoring hit")
    self.action("Press Esc in the game. Do not close it with the window manager.")
    print("\nThe game is still open; press Esc in its window when finished.")

Every gate was green, the suite passed, the smoke test launched the app, and the game **demonstrably worked** — confirmed afterwards by screenshot, ~1090 fps, and a full-power launch that cleared the lane into the arena. The run still exited non-zero under `require_independent_evidence`, because nobody was there to answer.

It is also **self-concealing**, which is what makes it worse than an ordinary unsatisfiable check: it leaves a real application window parked on the desktop waiting for a keypress. That reads as a hung program, and it sent the reader debugging a rendering bug that did not exist — three separate hypotheses (a `_resize` early-return, a `window-event` handler override, focus auto-pause) all disproved by measurement before the contract itself turned out to be the whole story.

`input(` counts only as a real call. Measured 2026-12-31 on benchmark task
`feature`: as text it also sits inside `def test_whitespace_only_input(self)`,
so a contract for a string function was refused twice, nothing independent was
left, and a correct run exited 1.

Matched **anywhere in the source, not line-anchored**: the measured contract imported tkinter lazily inside a method (`    import tkinter as tk`), so an `^import` scan would have missed the one construct that mattered. Judged on constructs rather than prose, because matching words like "press" or "observe" would fire on `assertEqual(hud["controls_text"], "Press Space to launch")` — a legitimate assertion, and a test pins that it is not accused.

Repaired rather than refused outright: a contract that asks a human usually checks the RIGHT behaviours and only reads them the wrong way, so the strong draft is worth recovering. Refused if the retry is still interactive — keeping it would guarantee a failed run over code that may be perfect, and no file is the honest outcome. Screened in the runnability repair path too, since a repair is free to introduce this defect even when the original did not. Rule 8 of the seeding prompt forbids it up front, because never generating one is cheaper than detecting and regenerating.

### A Contract That Cannot Judge This Project On This Machine (acceptance_seed.py `structural_defect_reason`)

The seeding prompt never said **where** the contract lives or **what OS** runs it, and rule 1 tells the model not to assume a file layout — so it assumed the conventional one. Measured 2026-09-15, a 7-step Snake run: every gate green, the smoke test launched the game, ghost 0 violated, and exit 1 on `the seeded contract failed (FAILED (failures=2))`. The contract began `PROJECT_ROOT = Path(__file__).resolve().parents[1]` — right for a file in `tests/`, and one directory *above* the project for `test_acceptance_contract.py`, which is written to the root. `snake_game.py` was reported missing while it sat beside the contract, and the game was launched with cwd outside the project (exit 2). Both were assertion **failures**, which the runnability repair rightly never rewrites, so nothing caught it. Underneath sat a second defect: with the root corrected, the KeyboardInterrupt test raised `ValueError: Unsupported signal: 2`, because `Popen.send_signal(signal.SIGINT)` is POSIX-only. With the root line fixed, the contract's other two tests pass against the finished project.

Both are decidable from the source before a step runs. `root_escape_reason` flags a path that climbs from `__file__` (`parents[k≥1]`, `.parent.parent`, nested `dirname(dirname(__file__))`, following names bound to a `__file__` expression); a file in the root that does this always leaves the project. `platform_signal_reason` flags, on Windows only, `send_signal` with anything but SIGTERM/CTRL_C_EVENT/CTRL_BREAK_EVENT, POSIX-only `signal.*`/`os.*` names and `preexec_fn=`. A third member arrived on the next run, with both of those fixes live: `snake_game.py did not open a visible pygame window within 8.0 seconds`. The contract launched the game with `sys.executable` and walked the desktop with `ctypes.WinDLL("user32").EnumWindows` for a visible window owned by `process.pid`. Measured by hand, the window existed (`'Two Player Snake'`) and was owned by pid 22824, `C:\Python313\python.exe` — whose parent was pid 13136, the `venv\Scripts\python.exe` launcher `Popen` returned, because a Windows venv interpreter re-executes the base one. `desktop_introspection_reason` flags asserting on the **desktop rather than the program** — `ctypes` into user32/gdi32/dwmapi, `win32gui`/`win32api`, `pywinauto`, `PIL.ImageGrab`, `mss` — on every platform, since it also needs a logged-in session and depends on focus and DPI; rule 11 of the prompt forbids it and points at `SDL_VIDEODRIVER=dummy` plus the program's own state. The same run's ghost reported `violated-exists: <3`, because `produces: installed pygame>=2.5,<3` was split on its comma into two "files"; `_produced_paths` drops entries containing `<>|"`, which no Windows path can hold.

A fourth member is a **race**, not a wrong call, which is what makes it
worse: it fails intermittently and reads as a real defect. Measured
2026-09-16 in `test1`, a clean-slate pinball run on the fixed tree. The
contract polled until `pygame.display.get_surface()` returned non-None —
which happens the moment the game calls `set_mode`, before its first frame
— and read the pixels back in the very next statement, requiring more than
one colour. A fresh surface is uniformly black. Measured on that artifact
with the contract's own code: **1** colour immediately, **364** after
0.25s, 364 after 1.0s. The game was entirely correct, and policy B held so
the run exited 0 — but the verdict was lost.

**Repaired, never refused — which the first release of this check got
wrong.** It was originally a branch of `structural_defect_reason`, whose
retry-then-refuse rule is right for a root outside the project or a
POSIX-only signal, because those tests fail over ANY code. Measured
2026-09-16, minutes after 0.8.4 shipped: a snake run drafted a raced
contract, the repair kept the race, the refusal left NO contract, and
`require_independent_evidence` failed the run outright — turning "a
contract that fails sometimes" into "no contract, fails always". A race is
the `documentation_grep_reason` case instead: keep the imperfect
instrument, say so in a WARNING, and let it fail only when the first frame
is late. `reseed_defect_reason` keeps the wider question for the one place
it still belongs — a stale raced contract is re-seeded rather than reused,
because every rerun of the prompt would otherwise roll the same dice.

`render_race_reason` reads the ordering, not the sleeping: between
acquiring a surface the *program* owns and reading its pixels there must be
something that lets that program run (a sleep, a frame wait, a join), or
the read must sit in a loop that retries until it settles. Three bounds
keep it off correct contracts. Only `get_surface` counts as acquisition —
a contract that called `set_mode` itself owns the surface and may draw and
read in the same breath. Loop bodies are **opaque**, because the
`time.sleep(0.01)` inside a poll-for-the-surface loop is part of acquiring
it and sits lexically between the two, which is precisely why this cannot
be answered on line ranges. And a contract that never reads pixels is never
accused — asserting `get_surface() is not None` and `get_size()` is a fair
check of whether a window opened, which is a different question from
whether anything was drawn.

`structural_defect_reason` combines them and is screened at three seams: seeding (repair with the draft in the prompt; **refused** if every retry keeps it, since the affected tests fail over any code), the runnability repair (a candidate carrying one is rejected, introduced or inherited), and `_should_seed` — an unedited same-task contract with a structural defect is **re-seeded**, because otherwise every rerun of the prompt reuses it and repeats the false verdict. The prompt now states the location, the invocation and the platform, and rule 10 forbids climbing above `__file__`'s directory.

### A Contract That Judges The README (seed_strength.py `documentation_grep_reason`)

`source_inspecting_tests` refuses a contract that reads the program's own text, because it verifies vocabulary rather than behaviour. **Documentation was one file over and unguarded — and worse, because the contract is written before the README exists**, so it must guess both the words and the markup.

Measured 2026-09-13, "create a 2 snake game in python include production ready features": every gate green, ghost 23/24 holding with 0 violated, the plan's suite passing, and exit 1. The seeded contract had two tests. One read `README.md` and made eleven wording assertions, including

    self.assertRegex(readme, re.compile(r"python\s*(?:>=|3\.10|3\.1[0-9])"))

over a README reading `- Python **3.10 or newer**`. The Markdown bold sits between the two words, so the regex cannot match a document that states the requirement exactly. The other ten were luck — `"esc"`, `"space"` and `r"\br\b"` hold for nearly any README that mentions keys.

The finding one layer down mattered as much. With the README test excluded, the contract has **zero** substantive assertions: its "behaviour" test asserts an exit code, a marker file and a data file's existence, three times. The eleven wording checks were the whole of its measured strength, so `weak_contract_reason` had rated a liveness check as strong.

Three parts. **Detection** reads a *read* of a prose document (`.md`/`.rst`/`.adoc`, or a README/CHANGELOG-style stem), through a receiver (`Path("README.md").read_text()`), an argument (`open("CHANGELOG.rst")`), or a name bound to either. Mere mention is not reading — `Path("README.md").is_file()` is an existence check a task asking for docs may fairly make — and prose is the scope: `requirements.txt` is a manifest and a save-file is behaviour. **Strength** excludes those tests at function granularity, exactly as for source inspection. **Seeding** repairs before strength is judged (otherwise one test draws two differently-worded complaints), with the draft *in the prompt* so "keep every behaviour test you had" refers to something the model can see; if every retry still reads docs it is kept with a WARNING, because refusing leaves nothing and most wording checks pass. Rule 9 of the prompt forbids it up front. The runnability repair refuses a candidate that *introduces* doc reads, but not one inheriting them — a contract kept with README checks must stay repairable when it crashes.

`documentation_grep_reason` is deliberately **not** a branch of `weak_contract_reason`, which also judges a *user's* surviving suite at verdict time: a user's README check was written against a README that existed, and the blind guess that makes this a defect is specific to seeding. The strength exclusion does reach user suites, which is honest — wording checks were never behavioural evidence — and changes only the `shallow` claim, never `independent`.

Replayed against the real contract: the README test is named and the behaviour test is not; substantive count 0. Against the prior code, the seeding path wrote the README-reading contract on one prompt, a docs-only contract was judged strong, and a green-running repair that added a README read was accepted; all three flip. Costs nothing unless it fires; when it does, one or two generation calls before the first step.

### An Empty Suite Is A Verdict In Neither Direction (evidence.py `empty_suite_reason`)

`verify_passed()` already refuses to call an empty gate run a pass, and `_green_suites_contradicting` already refuses to let an empty suite overrule a failing gate. Both rest on one fact: **the exit code cannot distinguish "nothing was wrong" from "nothing was checked"** — most runners exit 0 on an empty collection (`--passWithNoTests` is an explicit request for it) while unittest on Python 3.12+ exits 5. `run_pre_existing_tests`, the layer of last resort, read the status first and so got it wrong in *both* directions.

Measured 2026-09-10, a pinball bug-fix run: every gate green, ghost 18/18 holding with 0 violated, pytest green, smoke test launched, seeded contract passed — and the run exited non-zero on `[Evidence] pre-existing suite(s) FAILED — tests/__init__.py: Ran 0 tests in 0.000s | | NO TESTS RAN`. The convicting instrument was a **71-byte docstring-only package marker**. Three defects had to line up, and each is fixed:

`_is_test_file` matched it, because `_TEST_DIR_RE` matches every `.py` under `tests/` and nothing excluded `__init__.py`. No runner collects a package marker, so it can only ever report zero tests — it is now never a test file.

The status was read before the question "did anything run", so an empty red result convicted the code. The silent half is worse and was also live: an empty **green** result was counted as a pass and established independent evidence, which is the same manufactured proof `verify_passed` exists to prevent. `empty_suite_reason` is now asked first, and answers for both.

The genuine pass was then discarded anyway, because the inconclusive branch sat above it. A file that really passed is evidence; a sibling that produced no verdict subtracts nothing from it. Ordering matters here exactly as much as classification — a real failure still outranks a pass, which is the protection this layer exists for and is pinned by its own test.

`EMPTY_SUITE_RE` moved to `evidence.py` and `cli.py` imports it, so the monotonic-gate check and the evidence verdict cannot disagree about the same file — the resolution `references_subproject` already uses, and a test asserts they are one object.

Worth noting what made the survivor set so thin: step 2's whole purpose was to add a regression test to `tests/test_pinball_game.py`, and touching it correctly forfeits it as independent evidence. For any bug-fix task whose plan must modify the existing suite, the survivor set shrinks *because* the run did its job — which leaves the seeded contract carrying the entire verdict, and it did.

**The phrase may be quoted.** Measured 2026-12-31: a seeded contract that runs
pytest itself failed on a file a later step writes, its message quoted `no
tests ran`, and `2 failed, 140 passed` was reported as a suite nobody could
find. Two sound TEST steps failed. `ran_some_tests` reads the runner's own
totals and outranks the phrase, in `empty_suite_reason` and in
`agent_tools._no_tests_collected` alike.

### A Runner That Cannot Collect It Is Not A Verdict (evidence.py `_runner_command`)

The section above establishes that an empty collection is a verdict in
neither direction. It did not ask **why** the collection was empty, and in
the one case that matters the answer was the check's own doing:
`run_pre_existing_tests` executed every survivor as `python -m unittest`,
whatever framework wrote it. unittest collects only `TestCase` subclasses,
so a user's pytest-style suite — bare `def test_x()` functions — collected
nothing, `empty_suite_reason` correctly reported that it proved nothing,
the verdict fell through to self-authored, and `require_independent_evidence`
failed the run.

Measured 2026-09-16 by the benchmark harness, task `bugfix`: a seeded
`test_calc.py` of two module-level functions, a correct one-line fix
(`add` returning `a - b` → `a + b`), the file left byte-identical, and the
pipeline's own `python -m pytest -q` green **six times** — then, on the
last line, `python -m unittest test_calc.py` collected zero tests and the
run exited 1. Ground truth passes 2/2 when run properly.

What makes this the worst place for the defect is *whose* instrument it
discards. A seeded contract is written unittest-style and was always
collected fine, so the bug was invisible for every greenfield run; it fires
only on a **user's own suite**, which `evidence.py` ranks as the strongest
evidence there is — "a suite the *user* wrote keeps every bit of its
authority". The layer of last resort was silently unable to run the best
instrument it had.

The collection question is `ghost.needs_pytest_runner`, the same object
behind the `tests-never-collected` finding, so the layer that *reports* a
file as uncollectable and the layer that *runs* it cannot disagree about
the same file — the resolution `EMPTY_SUITE_RE` and `references_subproject`
already use. Anything unparseable, unreadable, or carrying a `TestCase`
keeps unittest, which needs nothing installed, so only the files unittest
cannot see move. A missing pytest joins `_INCONCLUSIVE_MARKERS`: an absent
runner is the instrument being unavailable and must never convict the code.

### A Vitest File Run With node (orchestrator/js_test_command.py)

The section above, one language over. Measured 2027-01-02, a Vite project and
"implement the default home page": the build passed 17 of 17 tests, then
`run_pre_existing_tests` ran the user's suite as `node
tests/taskLogic.test.js`. Vitest refuses to run outside its own command, the
refusal was read as the suite failing, and the page was set aside and planned
again. Every JavaScript follow-up request failed this way.

- **The runner is decided per file**: by what it imports, else by the nearest
  package.json that names one. The shipped contract, `node:test` files and
  plain scripts stay on `node`. `.jsx`, `.ts` and `.tsx` suites now run too.
- **`npx --no-install`**, since a check must not install what it judges with.
- **Nothing able to run it is no verdict**, and so is a runner that broke in
  its own setup (`runner_broke_reason`).
- **A helper in a test folder is not a suite** (`holds_js_tests`). The next
  run counted `tests/setup.js`, a single import, as a test that passed.
- **A build is kept when only an older test disagrees** (`keep_build` in
  cli.py). Its checks, the whole suite and the launch had all passed by then.
  The run still exits 1. A failing shipped contract still starts again.

### A Stylesheet Nothing Imports (orchestrator/style_coupling.py `reachable_stylesheets`)

`find_style_drift` asked "is this class defined in some `.css` on disk?". The question that matters is "is it defined in a stylesheet the app actually **loads**?", and the gap between them let the smoke test's own repair loop drive itself green by writing into dead code.

Measured 2026-08-20 run 30. Step 12.1 was to "update the React bootstrap to import the global responsive stylesheet"; the agent edited `App.jsx` instead of its declared target `main.jsx`, and the step's gate — `npm run build --silent` — passes whether or not any CSS is imported. `client/src/styles/global.css` ended up **7023 bytes that nothing imports**, while `main.jsx` kept Vite's stock `import './index.css'`; the built bundle contained no `home-hero`, proving it never reached the output. Routing survived (the providers live in `App.jsx`, a legitimate design) so the only casualty was the entire visual design.

This check then found the classes BROKEN, handed the list to a repair loop, and the loop satisfied it by adding the missing rules **to `global.css`** — the unreachable file — and logged `Style coupling repaired` having changed nothing a user would see. Every gate, both acceptance instruments and the smoke test passed over an entirely unstyled application. Only the ghost's `violated-import-edge` noticed, and only because the *project-wide* search added days earlier could say "and no other planned file does either".

Reachability is read from the three ways a project loads CSS: a JS/JSX `import`/`require`, an HTML `<link href>`, and `@import` chains out of anything already reachable. When **no** signal exists anywhere the function returns `None` and the old behaviour stands — some setups inject CSS by means this cannot see, and silently reporting every class as unstyled would be far worse than not judging.

The finding also had to change, not just the verdict. Telling a reader to write rules that already exist is the wrong instruction: when the missing names sit in an unreachable stylesheet, the message becomes *"These classes ARE defined — in `src/styles/global.css` — but nothing imports it … Fix the IMPORT, not the rules."* Adding rules to a file nothing imports is precisely what the repair loop did.

### A Project The User Has Not Committed Yet (project_scanner.py `_is_gitignored`)

The function was named for one question and implemented another: absent
from `git ls-files` is **untracked**, not **ignored**. Those differ for
exactly one case, and it is the most common state any project is ever in —
files someone just created.

Measured 2026-09-17. A user made a Next.js + TypeScript app in `my-app/` by
hand, never committed it, and asked for a home page:

    09:39:03 Project scan: 0 files detected, 0 source files collected
    09:39:07 Creating git checkpoint branch...
    --STEP 1.1 [CMD] ... in the blank `my-app` shell, replacing only the
    empty directory structure
    > rmdir /s /q my-app && npm create next-app@latest my-app -- --js

Nineteen files deleted, and a TypeScript project replaced by a JavaScript
scaffold. The scan ran **four seconds before** the run's own git
checkpoint — the commit that made those files tracked, and the only reason
they could be restored afterwards. The planner was handed a project
containing an empty directory and reasonably concluded it was a scaffold in
waiting.

The intent agent had read `layout.tsx` moments earlier and knew the app was
there. One subsystem knew while another asserted the opposite, and the
empty scan is what reached the plan. The scan now asks git the question the
name always promised: tracked files **plus** untracked-but-not-ignored ones
(`git ls-files --others --exclude-standard`). Genuinely ignored paths stay
hidden, and a directory with no git at all still falls back to the skip
lists.

### A Command That Destroys Work (executor.py, gate_safety.py `command_destructive_reason`)

`gate_safety` has refused destructive `verify:` lines since a `taskkill /im
python.exe` killed the pipeline mid-run, and its own header records the
hole that left: *"An agent loop can still call run_command with anything,
which is AgentTools sandboxing, not a gate check."* A plan CMD step is a
third route, and it is the one that did the damage above — the same run
also executed `taskkill /f /im node.exe`, killing every node process on the
machine.

The patterns were already written and already audited; they simply never
ran against anything but gates. `Executor.run_command` is the one seam
every route passes through, so the question is asked there, with one
deliberate relaxation: a gate should never delete anything, but a build
step legitimately clears `node_modules` or `dist`. A recursive delete is
refused only when the path it names **holds work** — `_holds_work` walks it
and ignores build output, so `rm -rf node_modules && npm install` stays
ordinary while `rmdir /s /q my-app` does not. The refusal says what it
means: *if a directory is in the way, the premise is probably wrong.*

### A Scaffolder Refuses The Directory We Filled (scaffold.py)

`create-vite`, `create-next-app` and `create-vue` refuse a target holding
files they do not recognise, and a run's root always does: `.agentchanti/`
and the contract seeded before step 1. Measured 2026-12-29, react-todo on
gpt-5.6-terra: `npm create vite@latest .` printed `Operation cancelled`,
exited 0, and cost an 8-turn recovery, ~35k tokens, 18% of the run. Either
of our two files alone reproduces it; `.git` alone does not.

The recovery reached for `--overwrite`, which **deletes everything in the
directory except `.git`** — the user's files, the contract, and
`.agentchanti/snapshots`, so the undo goes with the work. Vue's `--force`
does the same, though its help text says only "create the project even if
the directory is not empty".

`Executor.run_command` therefore runs a scaffold aimed at `.` unchanged in
an empty staging directory **of the same name** (the package name is taken
from it) and moves the result up. Conflicts are collected before the first
move, so a refusal changes nothing; an existing README/LICENSE/AGENTS.md is
kept and `.gitignore` gains only missing lines. An existing `package.json`
is refused before anything runs. The wiping flag is dropped when staging
applies, since staging starts empty, and refused otherwise when the target
holds files.

Not staged, and so unchanged: a scaffold that is not the first command of
an `&&` chain, and `create-next-app` with pnpm, whose `node_modules` links
are absolute on Windows. The snapshot still lives inside the project; moving
agentchanti's state out of it is the root fix and is separate work.

### An Undo That Does Not Depend On Git (snapshot.py)

The two fixes above are guards: the scan no longer reports a real project
as empty, and the executor refuses the command that deleted one. This is
the backstop, and it exists because **neither guard is a guarantee**.

The recovery that afternoon worked by luck. `create_checkpoint_branch` did
auto-commit the user's files — but it is gated on the directory already
being a git repository, and in `cli.py` it ran **324 lines after** the scan
that formed the wrong premise. Run agentchanti in a plain folder, which is
exactly what a new user does, and there was no snapshot at all.

So `take_snapshot` runs *before* the scan, needs no git, and copies the
project's own files while skipping build output and dependency trees.
`agentchanti --restore` puts them back, and deliberately needs no config,
provider or API key: someone reaching for it has already had a bad run and
must not be asked for credentials to get their files back. Restore is
**additive** — it never deletes what the run added, because an undo that
destroys work is the behaviour this module exists to prevent.

Bounds are refusals, not truncations: over 4,000 files or 200 MB it copies
nothing and says which bound it hit, because a partial snapshot that looks
complete is worse than none. Verified on the incident's own shape: the
project deleted outright, then restored byte-for-byte, with `node_modules`
correctly absent.

Guards decide what is allowed to happen. This decides what can be undone.

**It lives outside the project** (`project_data_dir`,
`~/.agentchanti/projects/<name>-<sha1 of the real path>/`). Measured
2026-12-29: `npm create vite@latest . --overwrite` empties the folder it is
given and keeps only `.git`, so one command removed the user's files and
the snapshot of them. The old location is still read, newest timestamp
wins, and it is the fallback, with a WARNING, when the home directory
cannot be written. The newest 10 are kept, pruned only after a new one
succeeds. An MCP capture is **mirrored** rather than redirected
(`external_state._outside_copy`): the declared command runs in the server's
process, and one confined to the project could write nowhere else.

### Four More Ways A Gate Cannot Be Satisfied (gate_integrity.py, plan_step.py)

`unrunnable_gate_reason` already refuses a gate whose *shell* cannot run
it. Three measured runs on 2026-09-22/23 added three more species, and
each cost a run that had already produced a working application — the
shipped acceptance contract passed 7/7 by hand on every one of them.

**A program this machine does not have** (`missing_tool_reason`). A plan
gated a component on `node -e "require('./my-app/components/Header.tsx')"`;
`_node_jsx_error` rightly refused it, and the in-place repair answered with

    grep -q "export.*function Header\|..." my-app/components/Header.tsx && ...

There is no grep on Windows. The step spent 10 turns and an escalation over
a `Header.tsx` the agent had already verified with its own `node -e` check,
and the **auto-resume brought the identical gate back from the checkpoint
and stalled again**. Deliberately a closed list of coreutils rather than
"any first word `shutil.which` cannot find": a gate may name a tool a LATER
step installs (a venv's pytest, a project's npx binary), and calling that
unrunnable at plan time would be wrong. No step installs grep.
`grep_to_findstr` offers the translation — several `/c:` strings are
exactly BRE alternation, and findstr reads `+ ? { } ( )` as literals just
as basic grep does — declining anything it cannot translate faithfully
(`-E`, a `\s` class). Paths get backslashes, because findstr reads a `/`
in an argument as a switch. `repair_verify_commands` also states the
platform up front and translates a `grep` reply rather than discarding it.

**An ellipsis** (`_ellipsis_placeholder_error`). `_PLACEHOLDER_RE` matched
`<angle placeholders>` only, so glm-5.3's entire gate — `cd my-app && ...`
— went through: three identical `'...' is not recognized` verdicts over
three versions of the file, `gate STALLED`, escalation correctly
suppressed, run failed. A segment that is nothing but dots is never a
command on any shell. Quoted spans are blanked first, so `python -c "x =
..."`, where `...` is Python's own `Ellipsis`, is not accused.

**A `tsc` call that discards the project config** (`tsc_explicit_file_reason`,
`tsc_project_variant`). Naming input files makes TypeScript ignore
tsconfig.json, so the jsx setting, `types` and the `@/*` aliases all
vanish: `cd my-app && npx tsc --noEmit --jsx react-jsx app/page.tsx`
returned the identical 218-character error over two versions of a page
that builds and passes its contract. This one is **a variant, not a
refusal**, and the distinction was measured rather than reasoned: run
against a real scaffold the file form exits 0 for a page that needs
nothing from tsconfig.json, so refusing it up front would reject a gate
that works. The project form is offered when the gate fails and adopted
only if it passes — the believe-only-if-it-passes rule the dialect
transforms already use, and it runs *before* the stall observation.

**A file the build never emits** (`next_html_output_variant`). kimi's gate
read `.next/server/app/page.html`, while Next names prerendered HTML after
the ROUTE — `app/page.tsx` serves `/` and is emitted as `index.html`,
`app/about/page.tsx` as `about.html`. 8 turns plus 8 more of recovery, over
a working app. The stall detector cannot help here and is right not to: a
`FileNotFoundError` traceback counts as "reached the code", a category
deliberately excluded after a false positive suppressed real work. A
variant, believed only if it passes; replayed against the real build, the
original exits 1 and the variant exits 0.

**A path findstr never sees** (`findstr_path_variant`). findstr reads a `/`
anywhere in an argument as a switch, so a forward-slash path is never
opened. Measured 2026-09-23, gpt-oss:20b-cloud:

    findstr /c:"export default function NavBar" my-app/components/NavBar.tsx

answers `FINDSTR: Cannot open NavBar.tsx` and exits 1 over a file holding
exactly that line; with backslashes it prints the match and exits 0. Four
component steps stalled this way — 30 loop turns, an escalation, 136k
tokens — and all four components were correct. The gap is instructive:
`grep_to_findstr` had converted separators since the day it was written,
which is why its tests passed, and **nothing covered a findstr the planner
wrote itself**. A translation is not a guard; the guard has to sit where
the command arrives.

**A line that ends in LF** (`findstr_line_ending_variant`). findstr finds the
end of a line only at CRLF, so `/x`, `/e` and `$` never match in a file with
Unix endings. Measured 2026-12-31: `findstr /x "Django" requirements.txt` cost
11 turns until the model rewrote the file. The variant pipes the file through
`find /v ""`, which adds the ending, and is believed only if it passes.

### A Red Gate Nobody Was Shown (agent_loop.py `_gate_feedback`)

The early gate runs the step's `verify:` after every turn that changed
something. A pass ended the loop; a failure was **dropped**. Measured
2026-12-29, react-todo: 29,256 characters of vitest failure, a next prompt
~140 tokens longer, and 8 turns spent editing without the cause or
re-running a command the harness had just run. The verdict is now appended
as a user message, capped at 1,500 characters. An identical repeat is one
line, declared files still unwritten are named first (a step mid-way
through its files is expected to be red), and nothing is sent when the
model ran that same command last, since it already has the output.

The cap was useless until `run_command` changed too: `_truncate` kept the
first 8,000 characters, and a traceback names its exception on the last
line. `_truncate_output` keeps both ends, as `truncate_middle` does.

**Recovery is held to the declared targets.** `run_agent_loop` declines an
early exit while a `required_files` entry is missing, and
`run_recovery_loop` never passed the set. Measured the same day,
django-webapp: the main loop ran out of turns with five templates
unwritten, recovery fixed the gate, exited `verified-early`, and three
password-reset pages silently fell back to Django admin's. The missing
files are also named in the recovery context, recomputed per attempt. The
bound is unchanged: this only declines the EARLY exit, so a done claim on
a green gate still passes and the ghost reports what is missing.

### A Check That Crashes In Its Own Setup (orchestrator/gate_rewrite.py)

Measured twice in django-webapp: a check passed Django a list where a URL
module belongs, and one called `form.is_valid()` with no tables. Each raised
over every possible site, took 16 turns and ended the run.
`observe_gate_verdict` cannot call these stalled, since a traceback means the
command reached the code.

Before recovery, and again if recovery fails, the model is asked for a new
setup. **Only the setup may change.** `same_claims` compares
syntax trees: every assertion, every project import and every statement using
a project name (or a value made from one) must return word for word and in
order. A new mock, `except`, `if` or exit is refused, and the result is used
only if it passes, so wrong code still fails. On the two archived sites 7 of 8
rewrites by gpt-5.6-terra passed, and none passed once the dashboard's login
check was removed. An AssertionError or a missing module is a verdict, never a
crash. The summary says how many checks were rewritten
(`Evidence.rewritten`). Classic diagnosis does not use this.

### A Template Django Never Loads (django_lint.py `_check_template_order`)

Measured 2026-12-31: a run edited its own `password_reset_email.html` five
times over two loops while Django kept rendering admin's, because the app was
listed after `django.contrib.admin`. The crash named a missing route, never
the template. The lint reads INSTALLED_APPS and the installed packages from
disk and says which app to move up. Silent when the app is not installed yet,
when the list is not plain strings, or when TEMPLATES names the app, since a
DIRS entry is searched first.

### Two Copies Of One Template (smoke_test.py `_any_created_copy`)

Measured 2026-12-31: a run wrote `registration/password_reset_email.html` in
two template folders, and the page check required every written copy to be the
one Django loads. No edit satisfies that, and deleting a copy did not help
because the list is fixed when the check starts, so a site passing every
external check was reported failed. Any copy the run created now satisfies
the name. A file that existed before the run, or a framework default, still
counts as shadowing. Without a start-of-run file list the old rule stands.

### A Step That Never Writes Its File (agent_loop.py, executor.py)

Measured 2026-12-31, pacman-strict: a TEST step spent 16 turns over two loops
on `python -c` experiments and never wrote a test file, so a working game
failed the run. Neither existing ladder saw it, because each command was new
and succeeded. When a declared file is still absent after half the turns and
nothing was written, the loop says so, and two turns later `run_command` is
withheld until something is written.

Part of the cause was ours. cmd.exe runs the first line of a multi-line
command and drops the rest, so `python -c "from game import Game<newline>..."`
exited 0 with no output. Newline is now one of `_CMD_METACHARS`, a leading
`cd X &&` becomes the working directory, and a multi-line command that still
needs the shell is refused with the reason instead of reported as a success.

### A Turn Cut At The Output Cap Is Not A Done Claim (agent_loop.py)

A plan cut off at the cap is thrown away and regenerated, so
`PLANNER_MAX_OUTPUT_TOKENS` (32,768, never below `MAX_OUTPUT_TOKENS`)
gives the planner its own ceiling: measured, two of three glm runs hit
16,384 while planning and re-planned, one spending 8 of a 17-minute run
there. A cap is a ceiling, not a spend — a plan that fits costs the same.

A **loop turn** cut at the cap was worse, because it was kept. Measured on
glm rewriting page.tsx::

    prompt=6,097   completion=16,384  tool_calls=0
    prompt=22,755  completion=16,384  tool_calls=0
    prompt=35,077  completion=5,785   tool_calls=1   (write_file)

Each truncated reply went back into the conversation whole and was paid
for again on every later turn — ~130k tokens, 45% of the run, for one
file. The loop now keeps a 400-character stub, says the reply was cut off
before a tool call and asks for `write_file`, and does **not** read it as
"the model believes it is done". Never on the final turn, where tools are
withheld and the ordinary exit must run. Measured firing four times in one
glm-5.3 run, on replies of 56,243 and 61,973 characters.

### A Framework Route Is Not An Orphaned Export (dependency_check.py `framework_route_reason`)

`find_gaps` flags a new file whose exports nothing imports, and already
excludes the cases where that question is meaningless: test files, tool
configs, Django app modules, `__main__` scripts, package initializers.
Files a JS framework loads **by location** were missing, so every Next.js
run reported `app/page.tsx exports [Home] but no other file imports it`
and spent an LLM call per wave "fixing" it — 11.8k output tokens in one
measured run, for a gap that cannot exist. The only fix available,
importing the page into the layout, renders it outside the router; an
earlier run's model said exactly that in its own reasoning.

Two halves must both hold, as for Django: the path follows the
framework's convention **and the nearest package.json to that file**
depends on that framework — per file, because in a repo holding a Next app
and a Vite app a `page.tsx` in the Vite app is an ordinary module. And the
convention names FILES, never "anything under app/":
`app/components/Hero.tsx` is not a route, and an unused one is a real gap.
Covers Next (App and Pages routers, `middleware`), SvelteKit `+` files,
Nuxt, Astro, Remix, and an entry loaded by `<script src>` in index.html —
Vite's `src/main.tsx` is orphaned by the same false reading.

### A Command That Outlives Its Timeout (executor.py, winjob.py, agent_tools.py)

Measured 2026-09-22. An agent ran, to see its page render::

    cd my-app && start /b npm run dev && timeout /t 6 /nobreak >nul && node -e "fetch('http://localhost:3000')..."

The command timed out at 120s and was killed, but `next dev` survived —
`taskkill /T` walks parent PIDs and the server's launcher had already
exited. It still held the command's stdout pipe, and the executor then
called `proc.stdout.close()`: on Windows that waits for the writer to
exit, which a dev server never does. **The pipeline hung for four hours**,
and hung again the same way on the next attempt.

Three fixes, each independent. The close is skipped on Windows, because
`communicate()`'s reader is a daemon thread and leaking one handle costs
nothing while waiting costs the run. Every command now runs inside a
**job object** (`winjob.contain`), which has no blind spot — every process
created inside stays inside unless it explicitly breaks away — so a
timeout terminates the whole tree and anything a command leaves running is
reaped when agentchanti exits. And `dev_server_reason` refuses the command
at the source: a server never exits, so `run_command` can only ever return
it by timing out, and the model is told to run the build instead (a page
that throws fails prerendering). `npm start` is deliberately allowed — a
CLI project's start script runs and exits. Replayed as a test: the old
code hangs for as long as the orphan lives, the new code returns in 4.6s
and the orphan is gone.

### A Nested Repository Is Still Part Of The Project (project_scanner.py, wave_snapshots.py)

`git ls-files` lists files, with one exception: a nested repository.
Committed it is a gitlink — one entry naming the directory — and
untracked, `--others` reports it as `my-app/`. Either way git stops at the
boundary and says nothing of the files inside.

Measured 2026-09-21: `create-next-app` runs `git init` inside `my-app/`,
the run's own snapshot repo at the parent then committed it as a gitlink,
and the next run's scan reported **0 files detected** over a 22-file
Next.js app. The planner was told the directory was BLANK and argued with
that instruction through a whole plan before settling on `npm install`
rather than a fresh scaffold — the premise that deleted `my-app` on
2026-09-17. `_expand_nested_repos` walks into such an entry, recursing
through the nested repo's own git when it has one.

The snapshot half cannot be fixed the same way: git will not track files
inside a nested repo, and removing or absorbing that `.git` would be
editing the user's repository. So `nested_repos()` reports it instead —
every wave commit held five root paths and a pointer, and a rollback could
not have restored one line of the app, with nothing saying so. The
pre-run copy (`agentchanti --restore`) does cover it, and the warning
says exactly that.

### A Contract For A Language The Seeder Could Not Read (acceptance_seed.py `_seed_js`)

`require_independent_evidence` is satisfiable three ways — user
`acceptance_cmds`, a pre-existing suite, or a seeded contract — and the
seeder was Python-only end to end. So a JavaScript or TypeScript project
could satisfy none of them, and every such run was doomed before it
started. Measured 2026-09-17: a Next.js build whose every step ran, whose
`npm run build` reported `Compiled successfully in 1337ms`, exited 1 on
*"nothing outside this run's own output verified it"*.

The contract is a **plain Node script**, not a vitest/jest suite: it is
written before any code exists, so it cannot know which runner the project
will end up with, and one needing an install nobody has run yet could never
judge anything. `node acceptance.contract.test.mjs` works wherever a JS
project works, and its exit status is the verdict. It is required to print
`ACCEPTANCE: <n> checks passed`, because plain Node output has no
"collected 0 tests" line for `empty_suite_reason` to read.

**The sanity gate is deliberately shallow, after two attempts at being
clever were both wrong about JavaScript.** Requiring two literal
`assert.*(` calls refused three live contracts in a row, because the model
wraps the assertion in a `check()` helper and calls it fourteen times — one
literal call, thirteen real assertions. Balancing braces outside quotes was
defeated by one ordinary line, a regex literal inside a template literal:
``const p = href.startsWith('/') ? href : `/${href.replace(/^\.\//, '')}` ``.
There is no JS parser here, so the gate asks only what separates a contract
from prose or a stub — Node's assert is imported, it asserts at least once,
it reports a count — and leaves judging to `verify_contract_runs`, which
executes it per wave.

`js_platform_defect_reason` is `platform_signal_reason` one language over.
Measured on the first Node contract a live run ever seeded: fourteen good
checks, and it reported `The production build must succeed` against a
project that builds cleanly, because `spawnSync("npm", ...)` returns ENOENT
on Windows where npm is a `.cmd` batch script. Windows only; the identical
call is correct on POSIX. Repaired rather than refused, the
`documentation_grep_reason` rule — an imperfect contract beats none, since
a seeded contract can establish evidence but never convict.

**Four more live runs, and the contract was wrong every time.** With the
platform screen live, one Next.js task produced four model-written
contracts and each failed a project that was correct: `spawnSync("npm")`
ENOENT; `"project root must contain package.json"` when the app was in
`my-app/`; `"the development server did not serve the home page"`; and a
read of `.next/page.js` instead of the emitted `index.html`. Different
causes, one shape — the contract was orchestrating an environment rather
than judging an artifact, and **every live sample started a dev server**.

Two screens came out of that. `js_server_orchestration_reason` refuses
`npm run dev`, `next start`, `.listen(` and any fetch to localhost, asking
instead for a contract that reads what the build left behind — the same
trade `desktop_introspection_reason` made for Python, where a weaker check
that is right about a correct project beats a stronger one that fails it.
`weak_js_contract_reason` is `weak_contract_reason`'s counterpart: an
assertion counts when it could separate two implementations, so
`existsSync` alone and `assert.ok(true)` do not, and two are required.
Both are permissive about syntax by design, having twice been wrong about
JavaScript — `check(...)` helper calls count as assertion sites, because
that is how every measured contract writes them.

**And then the contract stopped being model-written at all.** Four fixes
bought four new failure modes, which is the signal that the space of ways
to observe a build wrongly is larger than a prompt can enumerate. The
contract for a JS project is now written once, by people who can run it,
and shipped: `contracts/js_build_contract.mjs`, installed by
`_seed_js_builtin` for **zero tokens**. It is still independent in the
sense that matters — nothing in it was authored by the model whose work it
judges, and the hash check still withdraws it as evidence if the run edits
it — and `model_written=True` keeps the generated path available.

It is deliberately a floor, not a ceiling: it proves the project builds and
emits a non-trivial page for its root route, and knows nothing about the
task. Its own first draft manufactured a false pass, caught only by testing
the negative case — a page rendering `null` PASSED, because Next's 8.5KB
`_not-found.html` is larger than the 6.4KB `index.html` and the check
graded "the largest emitted page". It now prefers the root route by name
and excludes not-found pages. Verified: 7 checks pass on a working home
page, and it fails with a precise reason on a `null` page and on a broken
build.

**What this path does NOT have is the Python ladder.** `mocking_reason`,
`interactive_reason`, `structural_defect_reason`, `render_race_reason`,
`documentation_grep_reason` and `weak_contract_reason` are `ast` analyses
of Python source and cannot read JavaScript. The run says so in a WARNING
rather than letting silence imply parity. Measured over six live runs on
one prompt: three produced a working home page, two of those also earned
independent evidence, and the third lost its verdict to a contract that
searched for HTML tags in text its own helper had stripped of tags — a
check no implementation could pass, which is exactly what a JS counterpart
of `weak_contract_reason` would catch. The failure is bounded: the run
exits 0 and reports itself unverified rather than failing correct work.

### Ghost Shadow (orchestrator/ghost.py)

Read-only reconciliation of the plan's *declared postconditions* against the real tree — no LLM calls, no commands run, no verdict changed. `GhostPlan.build()` is called in `cli.py` once the plan is final (after blind-edit routing / dependency fixes / verify repair) and before the first step runs, so its file hashes are a true pre-run baseline. Steps' `target:`/`exports:`/`imports:`/`verify:` become interned `Expectation` nodes (`EXISTS`, `TOUCHED`, `PARSES`, `EXPORTS`, `IMPORT_EDGE`, `PKG_PRESENT`, `GATE_PASSED`) shared across the steps that declare them; verdicts are four-valued (`HOLDS`/`VIOLATED`/`UNKNOWN`/`INAPPLICABLE`) and fold over an append-only observation journal. Resolved per wave next to `_reconcile_plan_graph`, reported once at the end of the run under `[Ghost]`.

On a **resume**, steps below `start_from` are passed to `start_ghost` as `carried_step_ids` and are not judged at all. Their postconditions were satisfied against a tree this run never saw, while the pre-state snapshot is taken after their work — so each reads as `bytes identical to the pre-run state — the step changed nothing`. Measured 2026-08-18: a resume that executed one step reported eleven disagreements, ten of them exactly that, against four steps finished in the previous run; the single real finding sat in the same list. Their files stay registered (dropping them would make every later write to one an `unplanned-write`), and an expectation a *pending* step also declares is still resolved — only the exclusively-carried ones retire to `INAPPLICABLE`, which keeps the tally and evidence weight honest about what this run actually checked.

`PLAN_ANCHORS` is the step-drift check, and the reason the ghost can repair as well as report. Where the planner supplied a file's body (`PlanStep.inline_code`, i.e. content mode), the structural names that body declares — CSS selectors, Python defs/classes/constants, JS exports — must still be present in the written file. A smaller model plans correctly and then deviates while executing an individual step, and nothing else notices: the file exists, parses, and often satisfies a gate that never names the missing piece.

Run-level findings sit alongside the per-step ones: `unplanned-write`, `plan-declares-no-targets`, `filename-case-mismatch`, and `tests-never-collected` — test files the run's own acceptance command will never collect, decided statically from the AST (`unittest` collects only `TestCase` subclasses; `pytest` also collects module-level `test_*` functions). It spans planned targets *and* untracked writes, because the four modules that exposed it were written by the agent loop and declared by no step. Silent when the runner cannot be identified, when the file will not parse, or when the runner is pytest.

`unplanned-write` is only meaningful against a plan that declared something. A 20B planner named its files in prose (`Create map.py that defines a Map class`) and emitted no `target:` on any of six CODE/TEST steps, so the ghost tracked one path — `produces: venv\` — and reported all six source files as unplanned writes: six findings that were each true of the plan, useless about the code, and enough to bury the one write that really was a stray. When no step declares a file target (directory-ness read from disk, so `Makefile` counts and `tests` does not), the run reports `plan-declares-no-targets` once instead, which is the fact that actually matters: the file layer of the check — exports, anchors, content regressions — was never armed.

`degenerate-long-run` catches the one defect every gate is blind to: a test that satisfies "iterate N times and assert the invariants hold" while the thing it drives stopped doing work at iteration fifty. The rule reads a *shape*, not a domain — a class whose advance method early-returns on a state comparison, driven by a long literal loop that never pins that state — which is as true of a scheduler, a retry loop, a workflow engine or a stream consumer as of a game; `tests/orchestrator/test_ghost.py` pins that down with an ingest-worker artifact and a rename-every-identifier test. The artifacts that exposed it were generated games because that is what got benchmarked, and the examples below are quoted from them. `Game.update()` opens with `if self.state is not PLAYING: return`, so once the ghosts catch a parked player every later iteration is a no-op — and the invariant assertions keep passing, against a frozen state, all the way to 2000. Measured on four real artifacts: 50/2100, 246/2100 live frames on two runs whose suites were fully green.

Proved structurally, from two halves that must both hold: the advance method early-returns on a state guard (`guarded_advance_methods`, which scans the whole guard prologue — a real `update()` put `if not math.isfinite(dt): raise` first), and a long `range(N)` loop calls it without ever pinning the state to a live value. Both come from the project's own source, so nothing is hardcoded about what a "game" or a "frame" is. Guards are keyed by **class**, and each call's receiver is resolved back to the class it was constructed from (`_class_bindings`, covering both `game = Game(seed)` and a `self.game = Game()` fixture): `Game.update` is guarded while `Player.update` and `Ghost.update` are not, and a suite driving the player directly for 800 frames skips no frames at all. The loop rarely calls the advance method itself, though — the natural way to write "assert the invariants every frame" is a helper that updates and then asserts — so a call into one of the test module's own functions is followed (`_reached_advancers`, depth-capped), binding the helper's parameters from the arguments at the call site, which is how `game` inside `def step(self, game, dt)` is known to be the `Game` the fixture built. The helper's body is then judged for the silences too: a pin or a restart inside it runs every iteration and belongs to its callers.

The guard itself is read loosely enough to survive real code: the whole prologue is scanned, the guard body may do work before it leaves (one real guard called `self.assert_invariants()` first — precisely why its frozen frames kept passing), and an `or` counts (`if self.state != PLAYING or dt == 0.0: return` leaves whenever the state dies) while an `and` does not. Both spellings of the guard are read — a guard splits an attribute's values into the ones it returns on and the ones it works on, and may name either side (`is not PLAYING` names the working value, `in (WIN, GAME_OVER)` names the halting ones) — so `_EarlyReturnGuard` keeps the names on the side they were written and callers ask `proceeds`/`halts` rather than testing set membership, which is right for only one of the two spellings. Reading just the first spelling left a real `Game.update` unguarded, which made its suite no candidate at all, which is how a `range(700)` acceptance loop that simulated 17 frames went unreported. Ordering comparisons still say nothing this check can read.

The silences carry as much of the design as the finding. A tautology is deliberately not a pin — `assertIn(game.state, (PLAYING, WIN, GAME_OVER))` admits the terminal states it was meant to exclude, and a real run wrote exactly that inside a 2100-iteration loop. Silent when the test pins the state (in the loop *or* after it), breaks out, handles termination — `if game.state is GAME_OVER: game.restart()` kept one suite live for 2000 of 2000 frames across six restarts — or extends the run's lifetime (`game.spawn_protection_timer = 1_000_000.0` before the loop). Branching on the *live* state is not handling termination: `if game.state == PLAYING and frame % 11 == 0: send_input()` only gates input, and the loop it appeared in still ran 44 of 650 frames.

Every one of those rules was written against a measured artifact, and the check is validated by replaying all of them: it flags the five suites measured at 50/2100, 246/2100, 171/2001, 44/650 and 17/700 live frames, and stays silent on the three measured at 100% — each of which pins, restarts, or extends the run's lifetime. Rounds of live running produced false positives and false negatives before it matched; re-validate against the archive before changing it.

`varied-input-ignored` is its sibling, and covers what it cannot see: `degenerate-long-run` asks whether the loop stopped doing work, this asks whether the work ever depended on what the loop was varying. Measured on a run whose task demanded "≥600 frames with dt drawn randomly from 0.008..0.05, not a fixed 1/60": the suite looped 600 and then 2000 times doing exactly that and passed, while `run_frame(self, dt)` never mentioned `dt` in its body — the docstring said the parameter was "accepted to mirror the interface the tests expect". Replaying at dt = 1e-9, 1/60 and 1e9 gave byte-identical results, so the adversarial condition the entire task was written around could not have failed, and no other check had anything to say. Fires only on a complete proof: the argument demonstrably changes per iteration (a `random.*` draw or the loop variable), the receiver resolves to a class built in this project, the method is unambiguous, and the parameter it lands on appears nowhere in the body. A `*args`/`**kwargs` callee is never accused, and a constant argument is not variation — a fixed-value long run is the other check's business.

`unprogressed-long-run` is the third in the family, and covers what both of the others miss: `degenerate-long-run` asks whether the loop stopped doing work, `varied-input-ignored` asks whether the work ever read what was being varied, and this asks whether anything ever asserted that the work *accomplished* anything. Measured on a glm-5.2 run whose `Entity._move` stepped toward the current tile centre before stepping forward — so once past the centre the correction moved it **backward**, and at small dt consumed the whole travel budget (`advance(0.01)` → `x=1.04` → `x=1.0` → `x=1.04`, net zero at any dt below ~0.2, with only `advance(1.0)` ever moving anything). The run shipped exit 0 with 19 green tests while external probes of both dt-scaling and `press()` failed. Neither sibling was wrong to stay silent: that game never terminates (2100 frames at 1/60 are all `playing`, so the loop never stops doing work), and `dt` demonstrably *is* read (`travel = self.speed * dt`).

What made it invisible is that every assertion those loops make holds against a frozen world — `assertFalse(map.is_wall(*e.tile))` is an invariant, `assertLessEqual(cur, prev)` is monotone and `172 <= 172` passes, `assertGreater(pellets, 0)` is strict but against a literal. So progress means a **strict relation between two things that both vary**: non-strict operators admit equality by construction, and a comparison against a literal is fixed at both ends of the run. One such assertion anywhere — in the loop, after it, or in a helper it calls — silences the finding, because it is the whole fix. A `break` is deliberately *not* a silence here, unlike in `degenerate-long-run`: breaking on a terminal state is how a careful test ends a run and says nothing about whether the run achieved anything. The threshold is separate and higher (500 vs 200) because this check fires on far more loops, not requiring the object to be able to stop at all; at 200 it flagged a state-*vocabulary* test from an artifact that passed all nine external probes. Validated across every artifact this benchmark has produced: 3 findings on the broken loop artifact, 0 on all five others.

What these checks do **not** claim is that a flagged loop is measurably degenerate. The discriminator is dynamic and not in the AST: the same artifact that hid 17/700 frames also has a 2100-frame loop that really does run all 2100, and is flagged too, because it stays alive only by accident — the player never moves, so the pellets that would trigger `WIN` are never collected, and the day a ghost-collision `GAME_OVER` lands it degenerates silently. The finding says the endurance claim is unprotected, and the fix for both is the same one line.

### A Contract Kept Elsewhere Is Still Kept (ghost.py `_check_edge`, pipeline.py `declared_gate_cwd`)

Two findings from the run that first passed end to end, 2026-08-19.

**`declared_gate_cwd` and `_declared_verify_cmd` disagreed about what "self-locating" means** — which the former's own docstring had always claimed was impossible ("the two cannot disagree"). It recognised only a leading `cd `, while the latter uses `_references_sub`, widened earlier for `require('./frontend/package.json')`. So `npm --prefix frontend test -- --run && npm --prefix backend test -- --run` — root-relative, naming the sub-project without cd-ing to it — was launched with cwd=`frontend`, where `--prefix frontend` means `frontend/frontend`. The gate died four times (0xFFFFF026) and BulkTest logged "Plan-declared gate did not pass", demoting a **correct** gate to the framework default, which is the exact substitution that preflight exists to prevent; the identical command passed from the repo root immediately before and after. Both now call one shared `references_subproject`, and a test asserts the two cannot drift apart again. It stays narrow: `myfrontend` is not a reference, and a command that genuinely needs the cwd still gets it.

**An import edge the code wired from a different file is still wired.** The plan declared five page components importing `AppLayout`; the code used React Router's layout-route form instead — `<Route element={<AppLayout />}>` in `App.jsx` with an `<Outlet />` inside the layout — which is idiomatic and strictly better than each page wrapping itself. Every page rendered inside the layout, the build and the acceptance contract passed, and the ghost reported `the import edge was never wired`. The plan names the step that *should* consume a module; the code is free to keep that contract from somewhere else. `export-drift` already reasons this way ("a contract with no consumer cannot break anything") and this is its mirror — a contract **with** a consumer is kept, wherever the consumer turned out to live. A finding that fires on the better of two correct designs trains the reader to skip the whole category, which is the real cost.

The bound is that the **source module is never evidence about its own consumers**: it declares the very symbols being searched for and owns the stem, so counting it turns every unwired edge into a pass. The first cut did exactly that and the pre-existing `test_unwired_import_edge_is_violated` caught it — `board.py` vouching for a `main.py` that ignored it.

### A Guard Whose Precondition the Agent Can Write (agent_tools.py `phantom_root_manifest_reason`)

`rootless_npm_install_reason` refuses `npm install <pkg>` at a root that owns no manifest, because npm would CREATE one and leave a top-level package belonging to no project. It has an escape hatch — if the root really *is* a package, the install is fine — and that hatch was **agent-writable**.

Measured 2026-08-19 run 28. Step 5.1's gate did `require('jsonwebtoken')` from the repo root, where it cannot resolve: the package lives in `backend/node_modules`. Every existing check got it right. The env self-heal installed into `backend/` (correct, and useless to a root-level require); `gate_integrity` declared `gate STALLED — the gate is not measuring the artifact` and then `NOT escalating — the gate is the defect, not the code`; and the install guard logged `refused rootless npm install: npm install jsonwebtoken --no-save`.

On the very next turn the agent wrote a root `package.json` with `write_file`, and the recovery loop then ran `npm install jsonwebtoken --save`, which the npm guard **permitted because a root manifest now existed**. The file is plainly hand-authored rather than npm-generated — `{"name": "fullstack-auth-project", "private": true, "dependencies": {"jsonwebtoken": "^9.0.3"}}`, where `npm init -y` names the directory and emits version/main/scripts.

The harm was real and nothing reported it. The stray root manifest **shadowed the frontend's**, so `[SmokeTest] JS build check: npm run build (cwd=frontend)` became `[SmokeTest] No build script in package.json — skipping`: the build and style-coupling checks that ran in the previous run were silently disabled. Both acceptance instruments still passed, because neither looks at the repo root. The ghost's `unplanned-write (step -): package.json was written but no step declared it` was the only trace, one line among the run's ordinary output.

This is the sixth recorded instance of an unsatisfiable gate being answered by deforming the project rather than the code, after `frontend/frontend/package.json`, `frontend/node.cmd`, `frontend/backend/.env.example`, `frontend/frontend/src/pages/*.jsx` and the `mklink /J node_modules` junction. The pattern worth naming is narrower than that, though: **a guard is only as strong as the weakest thing that can establish its precondition.** Refusing the command while leaving the state it checks writable buys nothing but an extra turn.

`phantom_root_manifest_reason` closes it at the write, sharing the npm guard's shape so the two cannot disagree: it fires only when the root owns no manifest *and* some immediate subdirectory does. A greenfield root is left alone, an existing root package may be rewritten, sub-project manifests are untouched, and a root manifest **the plan declared** is always allowed — a workspaces root someone planned is a decision, not a workaround, which is why `_plan_declared_files` now rides on `FileMemory` beside `_plan_declared_roots`. The refusal names the real defect: *if a gate cannot resolve a package because it runs in the wrong directory, that is a defect in the GATE — run it where the manifest that owns the dependency lives.*

### Ghost Heal (orchestrator/ghost_heal.py)

Deterministic repair of what the shadow finds — no LLM call. Runs per wave (so later steps benefit) and once at the end, under `[GhostHeal]`. Governed by one rule: **never invent content; freely restore content the plan already specified.** Those are different things — writing an empty `.site-header {}` to satisfy a check makes a real defect undetectable, but writing the `.site-header` rule *the planner put in `inline_code`* invents nothing and enforces a decision already made.

Healers: `PKG_PRESENT` → install into the interpreter `Executor._venv_bin_dir()` resolves (never bare `python`, which is the original bug); `EXISTS` → restore from the plan's body, or create an empty `__init__.py` (empty *is* its correct content); `IMPORT_EDGE` → add the import, only when both files are Python in the same directory, exactly one consumer is a real module, and every declared symbol demonstrably exists in the source; `PLAN_ANCHORS`/`EXPORTS` → restore the plan's body when the written file is a strict regression.

Refusals are as important as repairs. Restoration is declined when the written file declares anything the plan's body does not — the step may have added real work, so the conflict is reported instead of clobbered. `PARSES`, `TOUCHED` and `GATE_PASSED` have no healer at all: no source specifies what they should contain. Every heal is verified by re-resolving its expectation, and source edits are snapshotted and reverted if the gap does not close. Flags: `ghost_heal` (default true), `ghost_heal_source_edits` (narrows to environment actions only).

`PKG_PRESENT` is the one check that looks past the repo at the environment: for any manifest the plan targets (`requirements.txt`, `package.json`) every declared runtime dependency must be present in the environment the app will actually run in — the venv `Executor._venv_bin_dir()` resolves, or `node_modules`. Purely a filesystem comparison, no subprocess. It exists because a plan step wrote `python -m venv venv && python -m pip install pygame`, which creates a venv but never activates it, so pygame installed into the pipeline's interpreter instead; every gate passed (the game modules were headless and imported no pygame) and only `main.py` needed it, crashing at launch under the project venv. No venv / no `node_modules` resolves `UNKNOWN` — a project on the ambient interpreter must never be accused.

Surfaces the disagreement classes the rest of the pipeline is blind to: `violated-*` (a step claimed done while a declared postcondition is false), `export-drift` (declared exports the code renamed that **no step imports** — one collapsed note rather than one finding each, since a contract with no consumer cannot break anything; the consumed case stays a `violated-exports` finding, because that is the `gate_integrity` shape), `planned-untouched` (target's bytes never changed), `unplanned-write` (a file no step declared), `plan-declares-no-targets` (no step declared any file, so nothing written could be reconciled at all), `no-checkable-claim` (a step whose expectations are all tautologies — the plan-level analogue of `gate_integrity`), `degenerate-long-run` (a long assertion loop that stops simulating partway and asserts a frozen state), `varied-input-ignored` (a loop varies an input the code it drives never reads), `unprogressed-long-run` (a long loop whose every assertion would hold if the object had frozen on iteration one), and `failed-but-clean` (run marked failed while everything declared holds). `failed-but-clean` tells a reader to suspect the harness before the model, so it is the one finding whose false positives are actively harmful, and it is fenced twice. A green **acceptance gate** is required — structural checks prove shape, never behaviour — and when the run halted partway that gate must belong to a step that *did not complete*, because a gate on step 2 is not evidence about step 6. Measured twice blaming the harness for the model: gates 2.1/3.1/4.1 green while step 5 failed having recorded no gate at all, and four green gates while step 6 failed `verify` three times. A gate's verdict also **expires**: `GATE_PASSED` records the hashes of the step's declared files the wave it first goes green, and re-resolves to `UNKNOWN` once any of them changes, since the first run's gate 3.1 was still reported green over a `game.py` that a later step had rewritten into a `TypeError` on every `advance()`. Disable with `ghost_shadow: false`.

### A Name A Package Has Taken (paths.py `package_shadow_reason`)

Ghost Heal's rule — *never invent content; freely restore content the plan
already specified* — governs what may be written. It says nothing about
whether the **path** is still free, and the two are not the same question.

Measured 2026-09-16 by the benchmark harness, task `django-webapp`:

    10:36:53  step 6.1 wrote  core/tests.py   (planner's body, 2558 chars)
    10:37:03  the agent DELETED core/tests.py — it had built core/tests/
              as a package (__init__.py, test_views.py, test_forms.py)
    10:37:06  [GhostHeal] EXISTS (core/tests.py) — healed: restore from
              the plan's own body (2558 chars)
    10:37:06  [Ghost] 4 postcondition(s) ... repaired in flight

`core/tests.py` and `core/tests/` are two claimants to the single module
name `core.tests`. `manage.py test` died with `ImportError: 'tests' module
incorrectly imported from ...core	ests. Expected ...core`, and the task
was graded FAIL over an application that is otherwise **complete** — with
that one restored file removed, its suite runs 10 tests OK, `/` returns
200, `/dashboard/` returns 302 and `check` is clean.

Promoting a module to a package is ordinary, and idiomatic in Django where
`startapp` hands you `tests.py` and any real app outgrows it. Deleting the
old file is not the step losing work; it is the step finishing the job —
which is why this is a **refusal rather than a repair**, in the shape
`_heal_plan_drift` already uses for a file that diverged in both
directions. The healer's content was faithful to the plan throughout; every
existing check passed it, because every existing check was about content.
`__init__.py` is never in scope: it lives inside a package and names no
module of its own.

This is the second harness defect of the same family as `failed-but-clean`
— a repair mechanism damaging a correct artifact and then reporting the
damage as a repair. It went unnoticed because the run failed anyway, for
the unrelated reason that its evidence was self-authored.

**Guarding the healer alone was not enough, and the retest proved it
within the hour.** With GhostHeal refusing, the same `ImportError` came
back on the very next run of the same task by a different route: the plan
declared `core/tests.py` as step 8.1's `target:` and `[PlanStep] Inline
test code` wrote it, GhostHeal never involved, while another step had
already built the package. *A guard is only as strong as the weakest thing
that can establish its precondition* — the lesson `phantom_root_manifest_reason`
records, re-learned here in one afternoon.

So the check lives in `paths.py`, where all three writers reach it, and
every seam refuses: `Executor.write_files` (the plan's inline CODE/TEST
writes) skips and logs beside the node_modules and protected-manifest
guards; `AgentTools.write_file` returns an ERROR naming the package and
the right destination (`core/tests/test_<name>.py`), adding that a plan
insisting on this path is *a defect in the PLAN*; and `_heal_missing_file`
reports rather than restores. **Refuse-and-report rather than redirect**:
where a file belongs is the plan's decision, and a writer silently moving
it would make the plan's own `EXISTS` expectation read violated for a file
that was quietly relocated — one wrong answer traded for a confusing one.
Writing *into* the package is untouched, and so is any ordinary module.

**A third direction needed the opposite remedy, and the retest found that
too.** Measured on the next run of the same task: `manage.py startapp core`
wrote `core/tests.py` at 13:27:55, the run built `core/tests/` at 13:28:56
and 13:30:12, and nothing ever created a collision by writing the module —
the package simply grew up beside a scaffold. Every write went exactly
where it belonged, so a refusal would have blocked the correct behaviour;
what was left over was `startapp`'s stub, `from django.test import TestCase`
and a comment. All ten of the run's tests were right and in the right
place, and deleting those 63 bytes turns `manage.py test` from the
`ImportError` into `Found 10 test(s) ... OK`.

`superseded_scaffold_module` removes it, bounded by what the file
**declares** rather than by matching any framework's text: a module whose
AST holds only imports, a docstring or `pass` defines no name, so nothing
can be lost with it, and the package beside it now owns that name. One
assignment, one class, one function — or a file that will not parse — and
it is kept, because that is a real conflict for `package_shadow_reason` to
report and a person to resolve. The agent reached this conclusion by itself
in the first incident, deleting the module as it built the package; this
only stops the outcome depending on whether it remembers to. It is told
about the deletion in the `write_file` result, since a change to the tree
it did not make would otherwise surface as a surprise.

### A Gate That Runs Fine And Still Cannot Pass (plan_step.py `_always_fails_error`, agent_loop.py `gate_proven_not_measuring`)

Every structural branch of `unrunnable_gate_reason` catches a gate the
*shell* cannot execute. This one executes perfectly and is **logically
inverted**, which no existing check could see. Measured 2026-09-25 on a
pre-scaffolded Next.js task, twice in three runs:

    findstr /c:"Create Next App" app\layout.tsx >nul && exit /b 1

The intent is "fail if the boilerplate is still there". But when the text
is ABSENT — the correct outcome — findstr exits 1, `&&` skips the `exit`,
and findstr's own 1 becomes the gate's status. Correct output fails
exactly as wrong output does.

`_always_fails_error` decides it from the shell's own operator semantics,
which makes it a proof rather than a heuristic: `A || B` always fails iff
BOTH do, `A && B` iff B does (A losing already yields non-zero), `A & B`
iff B does, and `exit /b N` (N≠0) always does. Anything unprovable returns
None, so an ordinary gate is never accused. Splitting on `||` before `&&`
is sound under cmd.exe's equal precedence and left association. Audited
over **19,526 unique gates from 1,335 logs: 2 flagged, and both are the
incident.**

The verdict half is what decides an exit code. `observe_gate_verdict`
trips only on repeated byte-identical failing verdicts across distinct
artifact digests where the failure never reached the code — a proof that
the gate's answer does not depend on what the step wrote. A failing
measurement from an instrument known not to be measuring is not evidence
of failure, so it can no longer fail a run: the step is marked done, the
pipeline continues, and the work is left to the ghost's postconditions and
the independent evidence check, with a warning naming the `verify:` lines
to fix. Both measured runs logged `Evidence: independent` on the line
immediately above `Pipeline failed`.

A step refused **before turn 1** carries the same marker and is
deliberately excluded (`GATE_UNSTARTED_NOTE`): the gate is defective there
too, but nothing was built, so there is no artifact to stand on.

### A Tool Gate Only Ran Where Someone Remembered It (executor.py `_as_tool_gate`)

`tool_gates` made a `verify:` that names an external tool runnable, and was
wired into the two callers that knew about it: the agent loop's own
verification, and `external_state`. **Every other gate-running route in the
pipeline reaches `Executor.run_command`**, so every other route sent a tool
gate to cmd.exe.

Measured 2026-10-07 on a live Blender run that renamed an object,
recoloured it and moved another — all three correct. `GateLedger` re-ran
the step's gate four times, after the wave and after each of the bulk-test,
wiring and smoke-test stages, and got the same answer every time::

    'mcp:blender__execute_code' is not recognized as an internal or
    external command

`_is_harness_error` reads that as "the gate can no longer launch", which is
right about what it sees and wrong about what happened. The consequence:
the monotonic-gate protection — the one thing that catches a later stage
breaking an earlier verified step — is **structurally absent for every
tool-verified step, and says nothing about it**, which is the
`empty_suite_reason` mistake aimed at a safety net.

The fix sits where the command arrives, for the reason `run_command`'s own
docstring already gives about destructive commands: *here is the one seam
every route passes through*, and a fix applied per route leaves every route
its author did not think of unprotected. After the destructive screen,
deliberately — a tool gate's payload is the most capable thing in the
system and must not round the check that guards it. It cannot misfire: the
fast path is one `__` test, and `parse` returns None unless **every** `&&`
segment names a tool the bridge actually offers.

**The stage with no gate check at all.** The monotonic stages were each
wave, bulk-test fixes, wiring fixes and smoke-test fixes;
`repair_failed_acceptance` runs after all of them with nothing following
it. It is also the likeliest of them to break a plan gate, because it
exists to change the artifact until an instrument outside the run goes
green — which can directly contradict what a step asserted about its own
work. Measured in the same run: step 2 deleted an object the task said to
leave alone and gated itself on `assert len(scene.objects)==5`; the user's
acceptance check caught the deletion; the repair put an object back; and
the step's gate was red at the end of a run that reported success. Same
shape as the defect `_check_advisory_stage` was written for, whose own
docstring enumerated every stage that writes source and omitted one.

It takes `authority=` rather than the ordinary branch, and that is the
whole difference between a rollback and a reported conflict: rolling this
stage back restores a tree a user-supplied acceptance command has already
FAILED, which is strictly worse than keeping one it passes and naming the
red gate. `_green_suites_contradicting`'s reasoning with a stronger
witness — `acceptance_cmds` is the one instrument the model neither wrote
nor can edit — and like that branch it still returns False, because an
unresolved red gate must never be reported as success.

**The undo could never reach a tool.** `--restore` built
`build_step_tools(Executor(), FileMemory())` — a FRESH FileMemory, which no
bridge had been attached to — so `tools._mcp` was None and the restore
answered `ERROR: unknown tool 'blender__execute_code'. Available:
list_files, read_file, ...`. The one mechanism whose entire purpose is to
put a live external system back could never have done it, on its only code
path. The tests passed because they hand in a fake `tools` that does
answer: the defect was in the **wiring**, which is the
`protect_acceptance_files` lesson verbatim.

So `capture_all`, `restore_all` and `state_digest` ask for the bridge and
nothing else. An `AgentTools` dispatches an MCP call straight to the bridge
anyway (`run_via_bridge` is the same call with the same error prefixes), so
nothing is lost and there is no longer a second object that can be wrong.
The failure detail is printed whole, too: `exit: failure` is the verdict
header and carries nothing, which is how the real error stayed invisible
through the one restore that mattered. Verified against the live
application — two objects deleted outright, `Restored blender: exit:
success`, and both back with their geometry and their 6-curve action.

### An Undo That Overwrote Work Done After It (snapshot.py `_preserve_before_restore`)

Measured 2026-10-07, on the second real use of `--restore`. It put the
Blender scene back correctly, and `shutil.copy2` overwrote an acceptance
check with the pre-run version, silently discarding edits made to it after
the snapshot was taken. The log said `restored 8 file(s)`, which reads
identically whether a restore changed nothing or threw away an afternoon.

The docstring's promise was *"deliberately ADDITIVE"*, and it was true
about **existence** and never about **content**. Overwriting is the point
of an undo; doing it irreversibly is not, because this module's whole
argument is that an undo which destroys work is the behaviour it exists to
prevent.

Only the files whose bytes actually differ are copied aside, so an ordinary
restore writes nothing extra — and a targeted copy rather than
`take_snapshot`, which would re-copy the whole tree and could refuse on its
own bounds at the one moment refusing is least acceptable. The detail then
**names** them, since "3 files had changed" sends a reader looking while
naming them answers the question.

The copy lives in `pre-restore/`, deliberately not under `snapshots/`: `latest_snapshot` sorts that directory's names and
`pre-restore...` sorts after any digit-led timestamp, so keeping it there
would make a second `--restore` undo the undo instead of repeating it.

### `is` Between Two Wrappers Is Never True (tool_gates.py `equivalent_variants`)

`platform_equivalent_variants` asks whether a SHELL gate means something
different under the other dialect. A **tool** gate has a dialect too — the
host application's Python API — and nothing was asking.

Measured 2026-10-07, the second run of a four-requirement Blender task. The
plan gated the node-material step on::

    any(y.to_node is r ...) and any(y.from_node is r and y.to_node is p ...)

`l.to_node` builds a **fresh Python wrapper** on every attribute access, so
`is` against a node fetched separately is False whatever the material
contains, while `bpy_struct.__eq__` compares the underlying RNA pointer and
works. No correct material could pass it. The step spent 10 turns, the
recovery loop spent 10 more, and the run failed at **109,609 tokens** over a
graph confirmed correct afterwards by reading `node_tree.links` directly —
`TEX_NOISE Fac -> VALTORGB Fac -> BSDF_PRINCIPLED Base Color`. The identical
task the day before drew a planner that wrote `==` and passed in six turns,
which is what makes this luck of the draw rather than a property of the task.

Wrapper-rebuilding APIs are the norm in the applications an MCP server
fronts, so this is not a Blender quirk — and it is the same mistake this
project made in its own acceptance check hours earlier, keying a node-graph
traversal on `id(socket)`.

It is a **variant, not a refusal**, which is what keeps a heuristic about
someone else's API from ever convicting correct code: if the gate as written
passes, the variant never runs; if both fail, nothing is adopted and the
original verdict stands. The same believe-only-if-it-passes rule the shell
dialect transforms use, reached through `_gate_variants`, which dispatches on
`is_tool_gate` — the shell-dialect question has nothing to say about a tool
call and was the only thing being asked.

`x is None` is never touched: a comparison against any literal is left
exactly as written, which covers the one spelling `is` is genuinely for. A
payload that will not parse as Python offers nothing, so a JavaScript gate is
not accused on the strength of a Python parse failing.

Verified against the live session rather than reasoned about: the gate
verbatim from the run's log returns `AssertionError`, and its
`bpy-identity-vs-equality` reading passes, over the same material.

### A Spelling Is Not A Behaviour (plan_step.py `_manifest_script_gate_reason`)

`shallow_gate_reason` asks whether a gate can fail on wrong behaviour.
This is the same question one step out. Measured 2026-09-27 on the
`todo-node` benchmark case, twice in three runs:

    node -e "const p=require('./package.json');
             if(p.scripts.test!=='node --test')process.exit(1)"

The project's script was `node --test test/todoManager.test.js` — the same
suite, named explicitly, and arguably better. The gate stayed red over a
correct artifact while the project's own suite was green, which
`_enforce_monotonic_gates` reported as a GATE CONFLICT and the run failed.
The ghost said `failed-but-clean` over 13 holding postconditions, and an
external 11-step behavioural probe passed both artifacts. The identical
task in Python passed 3/3, which is what made the gate — rather than the
model or the language — the suspect.

There are many correct spellings of a test script and the task named none
of them, so the gate can only fail on a *different spelling of a correct
command*. Only `scripts.<name>` compared against a string literal is
flagged: a gate checking a dependency pin in requirements.txt is a real
check, and one asserting a script merely *exists* is untouched.

Deliberately **not** changed: `_enforce_monotonic_gates` still refuses to
report success while a gate is red. Its own comment says so outright, and
the fix for a wrong gate is the gate.

### Where A Page's Content Lives (contracts/js_build_contract.mjs)

Two defects in the shipped JS contract, both of which failed correct work
because the check was shaped around the one framework in front of it.

**Rendering strategy is not a defect.** The contract graded the emitted
HTML — over 500 bytes, carrying an h1/main/header/section. Next
prerenders, so its output holds the copy; a Vite or CRA app emits
`<div id="root"></div>` and renders in the browser. Measured 2026-09-25
across three runs that each produced a working responsive home page: 463
bytes failed "too small to be a page", 637 bytes failed "no content
regions", and 762 bytes PASSED **only because the model happened to add a
`<noscript>` fallback** — markup that renders exactly when JavaScript does
not. The verdict was uncorrelated with whether the app worked. It now
judges the page when the page is server-rendered, and the **bundle's copy**
(literal strings of three or more words, never minified identifiers) when
the page is a shell. A shell loading nothing, or a bundle with no human
text, still fails.

**A CLI is not a broken web app.** `_seed_js_builtin` installs this
contract for ANY JavaScript project, and it checks "the project builds and
emits a real page". Measured 2026-09-27 on `todo-node`: a command-line
todo manager has no build and no page, so the contract could never pass,
all three runs reported `self-authored` where the identical task in Python
reported `independent`, and the artifacts passed an external 11-step
behavioural probe. A web build is now a build script **AND** a web signal
— a framework or bundler dependency, or an index.html to build from —
because a build script alone is not one: the measured project declared
`"build": "node -e \"console.log('No build step required for the CLI')\""`
purely to have one. Anything else is judged against a thin CLI/library
floor: an entry point exists (from `bin`, `main`, or index.js), it parses
under `node --check`, and it is a program rather than a stub.
`node --check` runs nothing, so a CLI with side effects is never executed
by its own acceptance check. No package.json at all is a legitimate shape
for `node index.js` and is judged the same way.

Verified on nine real artifacts: five working CLIs pass, the one that
never wrote index.js still fails, three Vite apps are unchanged, an empty
directory still fails, and the original `null`-page false pass — a root
page rendering nothing beside a larger `_not-found.html` — still fails.

### A Language With No Manifest (contracts/c_build_contract.py, language.py)

The sixth instance of one structural gap: evidence seeding is per
language, and every new language starts with none. Python, then
JavaScript, then Go, then Rust, then Java, now C and C++. Until this
existed a greenfield C build could satisfy
`require_independent_evidence` no way at all, however well it went.

C is the first of the six with **no manifest**. Go has `go.mod`, Rust
`Cargo.toml`, Java `pom.xml`, and each of those contracts opens by asking
the manifest what the project is. C's nearest equivalent is a build
system, which says *how to build* and never *what the project is*. Three
consequences, each of which is a check:

**A project with no build system is skipped, not judged.** Inventing the
build is how a missing `-lm` gets reported as a defect in the code. One
translation unit is the exception, because `cc main.c -o a` is the only
reading there is; at two, the link order, the include paths and the
libraries are the build system's decisions.

**The binary's name is asked, never guessed.** A Makefile emits whatever
its author chose, so the contract reads the tree. CMake's own `cmTC_*`
probe binaries are excluded — they compile and run fine and are not the
project.

**A crash is a signal.** Rust prints `thread panicked`, Java `Exception in
thread "main"`, Go `goroutine 1 [running]`; C prints nothing and dies on
SIGSEGV or SIGABRT. `_died_on_a_signal` reads a negative returncode on
POSIX and an NTSTATUS on Windows. The refusal every sibling carries
matters more here: **a non-zero exit is not a crash**, because a CLI with
no arguments is supposed to refuse.

Two defects were found by *running* the contract rather than reasoning
about it, and both failed a correct project.

**The execute bit is not evidence.** `_executables` trusted
`os.access(X_OK)`. On a Windows bind mount every file reports mode 777, so
`Makefile`, `main.c` and `store.h` were all "executable" — and `Makefile`
sorts before `todo`, so the crash check ran the **Makefile**, got an
exec-format error, and read that as "did not crash". A segfaulting program
passed. The same holds on any FAT, exFAT or CIFS mount and on a checkout
made with an odd umask. `_looks_like_a_program` reads ELF, PE and Mach-O
magic, or a `#!` line, which needs no cooperation from the filesystem. The
extension exclusions stay and now earn their place on exactly one input: a
`.so` genuinely **is** an ELF image, so magic bytes alone would admit it.

**An incremental build is not a missing one.** The first cut required an
executable *new since before the build*. `make` is incremental, so a
project whose binary is already up to date rebuilds nothing and was
reported as "the build succeeded but left no new executable" — the normal
case, not an edge one, since agentchanti runs the build itself during the
run. Measured on the first live C benchmark: a working todo manager, and
the run's own contract reported `FAILED (failures=1, skipped=1)`. Existence
after a *successful* build is the right test, sound because
`test_the_project_builds` runs first and everything downstream skips when
it fails.

**C was also absent from task detection**, which would have defeated the
whole feature. `_TASK_KEYWORDS` had a `cpp` entry and no `c` one, so
`detect_language_from_task("Build a todo manager in C")` returned None —
and in an empty greenfield directory `detect_language()` returns None too,
which the seeder treats as "fall back to Python". A C task would have been
handed a **Python** contract. Measured live before the fix, the run
recovered only by spending an LLM call on `[LangDetect] LLM identified
language: c`.

C is matched by **phrases, never a bare `c`**, and declared **after**
`csharp` and `cpp`. Both halves are load-bearing. Task detection outranks
`detect_language()`, the function that reads the files actually on disk, so
a false positive picks the wrong language for a project sitting right there
— what `gin` inside "chan*gin*g" cost a Pygame run. Surveyed over fifteen
realistic prompts, a whole-token bare `c` matched the four genuine C tasks
and also "vitamin c", "plan c" and "option c". Ordering settles the
overlap, since `in c` matches `in c++` as well (the boundary rule treats
`+` as a boundary), and a test pins the ordering because insertion order is
the only thing keeping it true.

Validated by 16 mutants of the contract's own logic, all caught. Two of
those mutants only became catchable once the tests were written properly:
the stub threshold had **no unit coverage** (replacing 400 with -1 left
every test green, so it was validated by container fixtures alone), and the
source-extension guard was untestable until a case existed where it and the
magic check overlap — a `.c` file whose first line is a shebang. Eight real
trees run against a real toolchain in a `gcc:13` container behave
correctly, including the segfaulting one on an already-built tree.

Both gaps this section originally listed as unaddressed are now closed,
and neither names a framework, because **neither ecosystem has a standard
one that needs no install** — Unity, CMocka, Criterion, Check, GoogleTest
and Catch2 all exist and every one of them would have to be fetched. So
both answer `make test`, the project's own declared target, which is the
one thing that says what "the tests pass" means here and keeps a generated
suite runnable with nothing installed.

`verify_cmd_for_language` returns it only when a Makefile actually declares
the target, as the JavaScript branch only trusts `npm test` when
package.json defines it — a wrong verify command is worse than none, so a
Makefile without it still returns None. `CBackend`/`CppBackend` and the
`TEST_FRAMEWORKS` entries carry the same answer, and a test pins that the
dict and the backends agree for **every** language, because
`get_test_framework` prefers the backend while `test_analyzer` reads the
dict directly — a C project would otherwise get a different answer
depending on which one asked.

`extract_exports` took three drafts, and each wrong one would have become a
false finding in the **ghost's `EXPORTS` expectation** and the two export
verification paths (`cli.py`, `step_handlers.py`) — which are its real
consumers. It does **not** feed the wiring graph: that reads
`dependency_check._LANG_PATTERNS`, a separate table, and the first version
of this paragraph claimed otherwise without checking.

C is deliberately absent from `_LANG_PATTERNS`, so `WiringReport.can_judge`
stays False for a C project and the caller runs its full check. Adding it
naively would **manufacture** the false findings this list is about: a C
function is consumed through its **header**, so a stem-keyed orphan check
reports `todo.c exports todo_add but nothing imports todo.c` over an
ordinary project that includes `todo.h` — the `framework_route_reason`
shape. Doing it properly means resolving a declaration to the header that
carries it and asking who includes that; until then the refusal is the
honest answer. It costs nothing observed: measured on both successful C
runs, wiring verification was skipped outright because bulk tests passed.

A `static` function has internal
linkage, so listing it makes `find_gaps` report an export nothing imports —
forever, since nothing outside the file can. `typedef struct { int x; }
Task;` carries semicolons inside its body, so no single `[^;]` scan reaches
the name. And a C++ return type carries `::`, `<>`, `&` and `,`, without
which the C++ backend returned **no exports at all** for an ordinary
function.

Still not addressed: `get_backend` resolves no aliases for any language —
`golang`, `rs`, `js`, `c#` and `c++` all fall through to Python. That is
pre-existing and repo-wide, and detection only ever emits canonical keys
(`c`, `cpp`), so widening it belongs in its own change.

### The Code Graph Answers Wiring First (orchestrator/wiring_graph.py)

`run_wiring_verification` makes one LLM call per run asking whether the
files are wired together. Profiled 2026-09-26 over three pre-scaffolded
Next.js runs: **6,719 prompt tokens per run — 20.7% of the entire run** —
answering `No wiring issues found` every time. Across every real run on
the machine it fired 3 times in 10.

Three of the four things its own docstring says it checks are decidable
from the import/export graph the pipeline already builds: broken imports,
default-vs-named export mismatches (`FileDeps.has_default_export`), and
the router mount `_detect_router_mount_missing` already answers. Only
wrong prop shapes genuinely needs a model on untyped code; on TypeScript
`tsc --noEmit` settles even that for nothing.

So the model becomes the escalation rather than the first resort. A clean
graph skips the call; a dirty one still makes it, with **named findings**
instead of a pile of files. That second half matters as much as the
tokens: "here are 4 files, find problems" is the prompt shape that
produced a rewrite calling `json.laods` and the CommonJS→ESM rewrite that
turned a green gate red. A model asked to find problems in correct code
will find some.

The **refusal to judge** is load-bearing. A graph that cannot see the
project is not a clean graph, and reporting one as the other is the
mistake `empty_suite_reason` exists to prevent. No files, a language with
no patterns, or an import resolving to no candidate path all set
`can_judge=False` and fall through to the full check. Existence is checked
on **disk as well as in memory**, because memory holds only what the run
touched and a correct import of an untouched file would otherwise read as
broken.

Python relative imports are dotted **module** paths, not `./` paths. Read
as paths, `from .models import X` resolves to `.models.py`, so every
ordinary Python package would have been reported broken and the model sent
to rewrite correct code — the exact false positive this gate exists to
avoid. Caught by its own tests before it shipped.

Measured after the change: the gate fired 3/3 on React (wiring 3 calls →
**zero**), and never runs on the snake shape at all, because
`should_run_wiring_verification` already skips it when bulk tests pass. So
the saving is real but scoped to projects without a test suite. Total run
cost is **not** claimed as improved: step-execution varies ±165% run to
run on plan shape, which swamps a 20% effect at n=3.

### A BOM Is Not Part Of The Task (cli.py `--prompt-from-file`)

The prompt file was opened with `encoding="utf-8"`, so a UTF-8 BOM
survives as `U+FEFF` — and `str.strip()` does not remove it, because it is
not whitespace. Every file written by Notepad, most Windows editors, or
PowerShell's `-Encoding utf8` starts with one. Measured 2026-09-27:
`Task: ﻿Build a tiny thing in Python.`

Not cosmetic: the task text is what the planner and intent agent read, and
it is hashed into the acceptance seed's **task fingerprint**, so the same
prompt saved by two different editors produces two different fingerprints
and a seeded contract is re-seeded when it should have been reused. Read
as `utf-8-sig`, which strips a BOM when present and is byte-identical
otherwise.

### Rules That Name No Framework (orchestrator/gate_directory.py)

Measured 2026-12-29, `django-webapp` on gpt-5.6-terra: the run claimed
success with independent evidence over a site whose `manage.py test` could
not import a module. Three defects, and each has a framework-shaped fix
(block `__init__.py` beside `manage.py`, add `tests.py` to the Django list)
that would cover one spelling of it. These cover the class.

**A gate that needs two directories** (`gate_directory_variants`). The plan
gated a stylesheet on `import spacious_site.settings` and
`spacious_site/core/static/.../styles.css` in one command: the first
resolves only inside `spacious_site/`, the second only from the root. The
agent ran the corrected form itself, had nowhere to put the finding, and
wrote a `spacious_site/__init__.py` that satisfied the gate and broke test
discovery. The corrected form is now derived: `cd D && <gate>` with paths
under D shortened. **Changing directory alone would not have fixed it.**
Offered only when the failure NAMES something absent from the root and
present under a directory holding the step's own files, and believed only
if it passes. Never for a suite, which passes in a subdirectory by running
fewer tests, and never when the missing file is one the plan promised at
the root.

**The correction was nearly right, and the stray file came back.** Measured
2026-12-31: five archived django-webapp runs hold an undeclared
`spacious_site/__init__.py`. Replaying their gates, the correction fixed 8 of
12. The rest still imported `spacious_site.core` or opened
`Path('spacious_site')` from inside that folder. `_written_for` now shortens
those too (12 of 12), and drops a module prefix only when the disk shows the
module here and no same-named package inside that owns it. A corrected gate
that fails on the code is shown to the model with that failure, since the
original's "no module" is what invites the file. The backstop is
`agent_loop._without_stray_package`: `write_file` notes an `__init__.py` the
run created and no step declared, and when a gate passes, the file is removed
only if the gate then fails for its folder and the corrected gate passes.
Anything else puts it back.

**A command's output lands where the plan put it** (`misplaced_output.py`).
Measured 2026-12-31: `produces: site/pages/views.py`, and `python
site/manage.py startapp pages` run from the root made `pages/` there. Later
steps wrote a second copy without an `__init__.py`, the leftover won every
import from the root, and the seeded contract judged it over a working site.
A folder the command created is moved to the declared place when that place
is free, it holds everything declared there, and no step wants it where it
is. Never a venv or `node_modules`. The contract also imports the site's apps
with the root off the path, as `manage.py` does.

**A scoped pass is not the suite passing** (`widened_suite`,
`pipeline._failing_unscoped_suite`). `manage.py test core` was green while
`manage.py test` was not. When BulkTest's plan-declared gate is the
project's ordinary runner plus a scope, the unscoped form runs too, and a
failure goes to the usual fix attempt. Another runner is never substituted
(import roots differ), so `python -m unittest test_x.py` against a pytest
base is NOT widened. Failures only in test files this run did not write are
logged and do not convict. Replayed on ten archived projects: one flagged,
the incident. The first full benchmark then found this rule convicting on
its own mistake: it moved into `site/` and kept `site\venv\Scripts\python.exe`,
so the command never started and was read as a red suite. Paths are rewritten
for the new folder (`_seen_from`), and a command this rule built that cannot
start is not a verdict.

A runner started from outside its folder is narrowed as well, though it names
no tests: `python site/manage.py test` looks for them in the current folder.
Measured 2026-12-31, it ran the seeded contract and none of the site's own
ten tests, so the unscoped form is run from the script's folder too.

**No tests then, no tests now** (`GateLedger`, `_only_says_no_tests`).
Measured 2026-12-30: `npm run build && npm test` was recorded green while no
test existed, because the script passed `--passWithNoTests`. The next step
dropped the flag, the command exited 1 on `No test files found`, and the
wave was rolled back as a REGRESSION. A failing empty collection is not a
regression when every pass the ledger observed was empty too. One pass that
ran a test restores the ordinary rule, so deleting tests is still caught.

**A check that needs a file nobody asked for** (`workaround_files.py`).
Measured 2026-12-30: three gates imported from two folders at once, which no
directory satisfies, so the model wrote a stray `__init__.py`. That broke
`manage.py test`, the suite stage had it deleted, every test passed, the
three gates went red, and the rollback restored the file and failed the run.
`workaround_behind` puts the file back and runs both sides. The gates are set
aside only if the whole suite passes without the file and fails with it, each
red gate passes with it, this run created it, no step declared it, and no
test or test config changed. Anything unproven keeps the rollback; a build or
a suite is never set aside. The run may succeed, and `Evidence.set_aside`
names the checks in the summary and the log. "Declared" is read from
`memory._plan_declared_files`, fixed before the first step, because a step's
`target_files` gains the files it wrote. Not covered: a stray file the suite
does not notice, and an impossible gate no file can satisfy.

**An unused export breaks nothing** (`run_dependency_check`). It is true of
every file loaded by location, and the exclusion list has no end. It now
earns a model call only when the plan named the consumer (`imported_by`);
otherwise it is logged. The cost: a component the plan never said to mount,
and nobody mounted, is noted rather than repaired.

### The Step That Broke A Gate Was Never Told (orchestrator/gate_retry.py)

A step sees only its own `verify:`. Measured 2026-12-30, django-webapp: step
6.1 had to redirect to `/dashboard/`, the model edited `settings.py` to get
there and exited `verified-early`, and gate 4.2 pinned the login settings.
The wave was rolled back and the run ended with the site unfinished, though
`redirect('/dashboard/')` in the view satisfies both.

`_enforce_monotonic_gates(retry=...)` now gives the wave one recovery loop
where the rollback would happen, after the workaround and suite-conflict
rules. The loop is shown the red gates and must pass them AND the wave's own
(`also_verify`), because undoing the step's work also turns the red gate
green. `also_verify` is a list rather than an `&&` chain, whose quoting
cmd.exe can misread, and it disables the loop's two shortcuts that trust a
single command. Then every recorded gate is re-run. Declined when a step in
the wave has no recorded gate of its own, and discarded when an existing
test or test config changed. One attempt, no escalation. Only the wave loop
passes it: later stages have their own repair paths. `api.py` has no
rollback, so this is CLI-only.

### A Form That Opens Is Not A Form That Works (orchestrator/django_forms.py)

The Django page check opens every page and submitted nothing. Measured
2026-12-30, django-webapp: a run claimed success over a site that crashed
for any REGISTERED address, because the reset email links to a
`password_reset_confirm` route nobody wrote. An unknown address sends no
email, so opening the page, or submitting a made-up user, looks fine.

**Telling the seeded contract to submit forms was measured and not kept.**
Over 40 generated contracts it caught this crash in 13 of 20 against 9 of 20
without the rule, and 2 of those with it failed every working site. A seeded
contract cannot trigger a repair either.

`_verify_django_forms` runs after the pages pass. It reads the real form,
submits a registered user, and opens the emailed link. Only a crash or a 5xx
is a finding: a rejection, no email, no such form, a failed connection, or a
check that could not run is not. A crash goes to `run_recovery_loop`, with
the page check in `also_verify` so the repair cannot trade one for the
other. It uses Django's test database, and only when every database is
SQLite with no named test database, since `setup_databases` elsewhere can
drop an existing `test_*` database. Only reset-like forms are submitted; an
arbitrary form could trigger something real. Replayed on 18 archived sites,
it agrees with the benchmark's own probe on all 15 that have the form.

This is Django-specific by necessity: creating a user and finding routes
needs the framework. The Django tests skip where Django is not installed;
the `dev` extra installs it, so CI runs them.

### Key Subsystems

- **Config** (`config.py`): Priority resolution: CLI args > env vars > `.agentchanti.yaml` > defaults
- **Executor** (`executor.py`): File I/O, shell command execution, plan/code-block parsing
- **FileMemory** (`orchestrator/memory.py`): Thread-safe tracking of files written during a run
- **Knowledge Base** (`kb/`): Local code graph (tree-sitter based), project orientation, context injection for agents. Subcommand: `agentchanti kb ...`
- **Editing** (`editing/`): Diff-aware code editing with fuzzy matching and syntax validation
- **Plugins** (`plugins/`): Custom step handlers (LINT, DEPLOY, etc.) via `StepPlugin` base class, discovered from config or setuptools entry points
- **Step Cache** (`step_cache.py`): Hash-based LLM response caching with configurable TTL
- **Checkpoint** (`checkpoint.py`): Save/restore pipeline state for resume after interruption
- **Git Utils** (`git_utils.py`): Checkpoint branches, commit on success, rollback on failure

### Test Framework Mapping

Defined in `language.py:TEST_FRAMEWORKS`. The TesterAgent (`agents/tester.py`) builds language-specific prompts:
- `_python_test_rules()` for Python/pytest
- `_js_test_rules()` for JavaScript/TypeScript, which dispatches to
  `_vitest_test_rules()` when the runner is Vitest (`javascript:vitest` and
  `typescript:vitest` keys select it; `.jsx` is required for test files
  containing JSX, since Vite will not parse JSX in `.js`)
- every other language goes through `language_backend.get_backend()`,
  whose `get_test_rules()` the TesterAgent appends under the backend's own
  display name

The step handler `_handle_test_step()` in `step_handlers.py` detects JS project environment (ESM vs CJS) and auto-installs test runners.

## Configuration

Settings file: `.agentchanti.yaml` (project root or home directory). Key sections: `models` (per-agent model overrides), `prompts` (agent prompt suffixes), `openai`/`gemini`/`anthropic` (cloud API keys), `kb` (knowledge base), `editing` (diff-aware editing), `plugins`.

## Entry Points

- CLI: `agentchanti` -> `agentchanti.orchestrator.cli:main` (defined in `setup.py`)
- Library: `from agentchanti import run_task, TaskResult`
- KB subcommand: `agentchanti kb ...` -> `agentchanti.kb.cli:kb_main`
