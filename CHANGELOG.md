# Changelog

All notable user-facing changes to `agentchanti` land here. This
project follows [Semantic Versioning](https://semver.org): breaking
changes bump the minor (until 1.0), bugfixes bump the patch.

## Unreleased

### Fixed

- **JavaScript and TypeScript tests are judged with their own runner.** An
  existing Vitest, Jest or Mocha test was run with plain `node`, which cannot
  run it, so a finished feature was reported as failed, removed and started
  again. A test nothing can run is no longer counted as a failure. A build
  that passed all its own checks is also no longer replaced because an older
  test fails: it is kept, and the run reports the failure.
- **Cached tokens are shown for Ollama.** Ollama reports them, but they were
  never read, so runs looked as if nothing was cached. Needs an Ollama version
  that sends the count.
- **`vite preview` and `vite` with options are refused at once**, instead of
  waiting two minutes for a server that never exits.
- **A working build is no longer thrown away because its check ran no
  tests.** When a check finds none of the tests that are there, agentchanti
  now uses a command that does find them. If no test ever ran, the build is
  kept and reported as not verified. If a build is replaced, the end of the
  run says where the first one is. A build that passed its checks and only
  lacks independent evidence is kept too.
- **A build's check holds only the check.** A remark after the command, Linux
  shell syntax, or starting the app made it fail or time out whatever was
  built. The generated acceptance test can no longer fail it either.
- **A run no longer succeeds without a program to start.** When the promised
  entry file is missing or does nothing, the build is sent back to write it,
  and the run fails if it still cannot be started. Before, the launch check
  was skipped.
- **A feature list that cannot be read, or that gives two modules one name, is
  asked for once more**, and items numbered `1:` are accepted.
- **A `pytest` check leaves out the generated acceptance test**, which could
  still get a working build discarded.
- **A generated acceptance test that hangs gets one minute after the first
  time**, not three minutes at every check.
- **The finished program is started before the build is accepted**, and a crash
  goes back to the model that wrote it. A window program that closes at once
  with no error no longer counts as launched.
- **A new pygame program is played before it is accepted.** Random keys and
  clicks for 12 seconds, in copies of the project. A crash, or a game in which
  nothing ever moves, goes back to be fixed; if it cannot be, the run fails and the build is kept.
- **The file you are told to run has to start the program.** One that only
  imported the game was accepted because another file could start it.
- **A review that names no feature is asked for again**, and features nobody
  confirmed are listed at the end of the run.
- **When Ollama or LM Studio is not running, the run says so** instead of
  ending in a traceback.
- **A build whose first reply writes nothing is asked once more**, and writing
  a Python file with a syntax error says so at once.
- **A test suite that hangs is no longer run two more times** under other
  commands.
- **A test package is never launched as the program**, and a launch fix that
  changed nothing is followed by a repair that can edit every file.
- **Features the model itself calls unfinished are sent back.** A review that
  said "not implemented" or "placeholder" was logged and ignored. They are now
  built, up to two more rounds, and the summary names any that remain. The
  review also asks for speeds a person can follow.
- **A generated acceptance test that uses mocks is asked for again** instead of
  leaving the run without one, and a run that fails only for want of
  independent evidence says so.
- **Starting again no longer trusts notes about the build that was removed.**
  The planner took its files for existing ones, and could report an empty
  project as finished.
- **The generated acceptance test is put back if the build moves or edits
  it.** In new projects this never worked, so the evidence was lost.
- **Single quotes work in commands on Windows.** `-p '*test.py'` matched no
  file, so a check written that way could never pass.
- **`set NAME=value && ...` no longer adds a space to the value** on Windows,
  which broke headless pygame runs.
- **`pip install pygame>=2.5.0` keeps its version limit** instead of creating
  a file named after it.
- **Checks that only prove a file imports are sent back**, such as
  `assert hasattr(main, '__name__')`.

## 0.14.0 — 2027-01-01

New projects and features are now built from an agreed feature list, in any
language, with extras that fit the request. Also many fixes for correct
projects being reported as failed, and for resuming after an undo.

### Changed

- **New projects and features are built from an agreed feature list.**
  agentchanti first writes a short checklist of what you asked for plus what
  a polished version needs (for a game: a start screen, settings, sound,
  rising difficulty, saved scores), then builds all of it in one
  conversation and goes back through the list to confirm each item can be
  reached. Large projects are built in stages. In an existing project,
  extras stay inside the feature you asked for and your existing tests are
  read-only. Say "simple", "minimal" or "only" for just the basics. Fixes,
  refactors and small edits are planned step by step as before, and so is
  any build that cannot pass its checks: its files are moved to
  `~/.agentchanti/projects/<name>-<id>/set-aside/` and the task starts
  again.
- **The undo is kept outside the project.** Snapshots for `agentchanti
  --restore` now live in `~/.agentchanti/projects/<name>-<id>/` instead of
  `.agentchanti/snapshots/`, so a command that empties the project folder
  no longer removes the undo with it. The copies `--restore` makes of files
  it overwrites moved too, and an MCP server's captured state is copied
  there as well. The newest 10 snapshots per project are kept. Older
  in-project snapshots are still found and restored. Moving or renaming a
  project folder means `--restore` no longer finds its snapshots; the
  message says where it looked.

### Fixed

- **Undoing a run and trying again really tries again.** `--restore` put the
  files back but kept the saved progress, so the next run skipped the step
  that made the change and reported success. Restoring now clears it, and a
  resumed run redoes a step whose work is no longer in the project.
- **Saved progress is used only for the request it came from.** With `--auto`,
  a new request after a failed run could continue the old one.
- **A small change no longer breaks a name your tests use.** A plan could
  rename something nobody asked it to, demand the old name be gone, and then
  undo the step that repaired your tests. The name is now kept.
- **A project built in a subfolder is checked from that folder.** Its test
  command was run one level up, so correct projects were changed until the
  wrong command passed.
- **Installing a dev server such as Vite is no longer refused** as if it
  started one.
- **Plain websites, canvas games and Node servers can pass the built-in
  JavaScript check.** It required a build script or an `index.js`, so a
  correct site made of HTML, CSS and a script always failed the run.
- **A JavaScript project's own test script is used.** A Vite app tested with
  `node --test` was run through Vitest, which finds no tests in such files,
  so working tests were rewritten and the run failed.
- **A command that only mentions "shutdown" is no longer refused.** The
  safety check matched the word inside a printed message.
- **A Django site's forgot-password form is now submitted, not just
  opened.** A site could pass every check and crash for any registered user
  who asked for a reset, because the page the email links to was never
  created. After the page check, agentchanti submits the form as a
  registered user, in a temporary test database with no email sent, and
  repairs the site if it crashes. It runs only when the site uses SQLite.
- **A step that breaks an earlier step's check gets one more try.** The
  run used to undo the step and stop, and the model was never shown what it
  had broken. It is now shown the failing check and must pass that and the
  step's own check together. If any recorded check still fails afterwards,
  or the retry edited an existing test, the run stops as before.
- **Recovery no longer finishes a step whose planned files are missing.**
  The first attempt at a step keeps going while a file the plan declared
  has not been written; the recovery attempt did not check. A Django run
  was marked complete with five password-reset templates never created.
- **Django acceptance contracts are accepted, and can run.** A generated
  contract was refused unless it contained the text `import unittest`,
  which a suite built on `django.test.TestCase` does not need. Accepted
  ones could not run either, because `python -m unittest` loads no Django
  settings and creates no test database. Both are handled now. A refused
  reply also logs its reason, and the retry is told what was wrong. They
  also run when the site's own test command picks them up; before, that
  crashed, and the model could break the site's test settings to avoid it.
- **The model is shown why the automatic check failed.** After each edit
  agentchanti runs the step's check, but a failure was not passed on, so
  the next turn was spent editing blind or re-running it.
- **Long command output keeps its end.** Output over 8,000 characters was
  cut to its start, which dropped the traceback's last line and the test
  tally. Both ends are kept now.
- **A check written for the wrong folder is corrected.** When a step's
  check fails because something is missing at the project root but present
  in the folder the step works in, it is retried from there, and used only
  if it passes. Before, the model could add stray files to satisfy it.
  Python import paths are corrected as well as file paths. If the corrected
  check still fails, the model is shown that failure, and a stray
  `__init__.py` that only the wrong form of a check needed is removed.
- **A plan check that crashes in its own setup no longer ends the run.** Its
  setup can be corrected, but everything it asserts must stay word for word,
  and it still has to pass. The summary says when this happened.
- **An API account with no credit stops the run at once and says so.** It used
  to be retried as a rate limit and end with "Some tasks failed".
- **A test suite with failures is no longer reported as "collects no tests"**
  because a failing test quoted those words.
- **A Django template hidden by Django's own copy is named, with the fix.** One
  run edited its password-reset email five times with no effect.
- **Two copies of a Django template no longer fail a working site.** The page
  check required both to be the one Django loads.
- **`findstr /x` checks work on files with Unix line endings.**
- **Multi-line commands work on Windows.** Only the first line ran, and it
  was reported as a success.
- **A step that must create a file is reminded to write it.** One spent all
  its turns on experiments and failed a working project.
- **A correct check for code in a subfolder is no longer rewritten into a
  broken one.** agentchanti ignored `cd site &&` when reviewing the plan's
  checks and had them rewritten to import from the wrong folder.
- **An acceptance test is not judged before the code is written.** It used to
  run between steps, so "function not found" was read as a broken test and
  paid for a rewrite. It now waits for the last step that writes code.
- **An acceptance test is no longer refused for having "input" in a name.**
  A test called `test_whitespace_only_input` was read as one that waits for
  a person, which could fail a run whose code was correct.
- **A command that creates a folder in the wrong place is corrected.** When
  the plan says where the folder belongs, it is moved there, instead of
  leaving a copy that later steps and tests can mistake for the real one.
- **A passing check on some tests no longer stands for all of them.** After
  the plan's own test command passes, the project's whole suite runs too,
  from the project's own folder.
  Failures in tests the run did not write are reported, not held against it.
- **"No tests found" is not a regression when there never were any.** A
  test command that passed before any test existed, then failed for the
  same reason, rolled back correct work and ended the run.
- **A plan check that needs a stray file no longer undoes a good repair.**
  A plan can contain a check no correct project passes, and the model may
  add a file just to satisfy it. When that file breaks the test suite and
  is removed again, the check is set aside instead of the file being put
  back. This needs proof: the whole suite must fail with the file and pass
  without it, the check must need it, and no test may have changed. The run
  can still succeed, and its summary names every check set aside.
- **A rejected contract repair no longer costs the run its evidence.** The
  original contract was put back, then overwritten with the rejected repair
  by the next integrity check, and a working project could be reported as
  failed. On Windows, restoring an edited contract also changed its line
  endings, with the same result. Both now restore the exact original.
- **A generated Django contract with half its setup now runs.** One that
  called `django.setup()` itself was assumed to be complete, could not find
  the project one folder down, and judged nothing.
- **More test commands are recognised as test suites:** `manage.py test`,
  Maven, Gradle, `make test`, `dotnet test`, `swift test`, `node --test`
  and `ctest`.
- **Unused code no longer costs a model call.** A new file nothing imports
  is repaired only when the plan named the file that should import it.
- **Scaffolding a new Vite, Vue or Next.js project no longer trips over
  agentchanti's own files.** `npm create vite@latest .` was cancelled
  because `.agentchanti/` and the acceptance contract were already in the
  folder. The scaffold now runs in an empty staging folder and is moved up.
  If it would replace a file you already have, nothing is changed and the
  conflict is reported.
- **`--overwrite` (Vite) and `--force` (Vue) can no longer delete your
  files.** Both empty the target folder first, including agentchanti's own
  restore snapshots. The flag is dropped when the scaffold can be staged,
  and the command is refused when the folder holds work.

## 0.13.2 — 2026-12-28

A bugfix release. A failing built-in contract was ignored, and a passing
unit suite could hide a broken production build. Both have been seen to
cost a verdict on real runs: once a near-empty project was reported as
done, once a working app was reported as failed.

### Fixed

- **A failing built-in contract now fails the run.** The contracts that
  ship with agentchanti (`agentchanti/contracts/*`) were treated as if a
  model had written them during the run, because they carry the same
  header. So when the built-in JavaScript contract correctly failed a
  project with no source files and no build script, the verdict said it
  "was written by a model in this run" and the run exited 0. A built-in
  contract is now recognised by its exact content, and its failure fails
  the run whatever `require_independent_evidence` says, as a failing
  `acceptance_cmds` does. A contract the run edited, or one a model wrote,
  keeps the old rule. The warning shown before the run now describes the
  built-in contract correctly.

- **The smoke test's style repair must keep the production build
  passing.** A repair left a stray block in a stylesheet, passed its own
  style check, and broke `vite build`. The build command that passed just
  before the repair is now one of the checks the repair has to keep green.

- **A passing test suite no longer overrules a failing build.** Test
  runners such as vitest and jest do not build or minify, so a green suite
  says nothing about the build. A failing build or compile step now always
  rolls back to the last good snapshot. When the style repair was the
  smoke test's only change, the run now stands on the rolled-back tree
  instead of failing. Replayed on the run that found this: before, the run
  failed and left the broken build on disk; after, it rolled back to a tree
  that builds and passes every external check.

### Benchmarks

- **Ground truth no longer counts the pipeline's own contract.** Running
  `python -m unittest` or vitest from the project root picked up the
  contract the pipeline had written, so a game that passed all six external
  probes was recorded as FAIL. `run_ab` now sets those files aside while
  the ground-truth commands run, then puts them back.

## 0.13.1 — 2026-12-04

A bugfix release. The main fix is a regression from 0.13.0: every resumed
run crashed before its first step.

### Fixed

- **`--resume` and auto-resume no longer crash before the first step.**
  The external-state capture added in 0.13.0 read the MCP bridge from a
  variable that only the fresh-planning path assigned. Resuming from a
  checkpoint skips planning, so the run died with `UnboundLocalError`. The
  traceback went only to the log because the live display owned the
  terminal, so the run appeared to exit without a message. The capture now
  asks the bridge module for the active bridge, which both paths have
  attached by then.

- **`.git/` is no longer detected as a sub-project root.** Dot-directories
  are skipped when looking for the project's real root. `write_file` and
  `edit_file` now refuse paths inside VCS metadata (`.git`, `.hg`, `.svn`,
  …). `.gitignore` and `.github/` stay writable.

- **An inline script that only mentions a dev server is no longer
  refused.** A `node -e` or `python -c` gate that asserted a README contains
  `npm run dev` was refused as if it started the server, eight times in one
  run. `cmd /c` and `bash -c` payloads that really start one are still
  refused.

- **The smoke test's style repair can no longer delete rules a plan gate
  asserts.** The repair now checks the green plan gates that name a
  stylesheet or the drifted markup (`style_coupling --keep-gates`). A repair
  that removes an asserted rule therefore fails inside the repair loop,
  instead of surfacing afterwards as a GATE CONFLICT. The repair prompt now
  says to add missing rules and leave existing ones alone.

### Changed

- LM Studio requests use temperature 0.2.

## 0.13.0 — 2026-10-18

A run can reach a **live external application** through an MCP server — a
Blender session, a FreeCAD document — and be measured while it does.
Making the tools reachable was the small half; every layer that was
supposed to verify such a run turned out to be blind to it, because every
net in this project is made of files and git and a tool-only run writes no
files. Developed against a live Blender server, with each finding measured
on a real run rather than reasoned about.

### Added

- **External tools from MCP servers.** Declare a server under `mcp:` in
  `.agentchanti.yaml` and its tools become available to the agent loop
  alongside the built-in ones. The SDK is an **optional extra** — `pip
  install "agentchanti[mcp]"` — not a dependency: it pulls roughly thirty
  packages including a web-server stack, and a run that configures nothing
  never imports it, never mentions it, and sends a byte-identical planner
  prompt. Both stdio and HTTP transports, across `mcp>=1.2,<3`.

- **`agentchanti mcp list | get | add | add-json | remove`.** Configuring a
  server used to be write-and-hope: the only way to learn whether the entry
  worked was to spend a whole run and read the log. `list` and `get`
  connect briefly, report what each server offers versus withholds, and
  exit non-zero when one fails — needing **no provider and no API key**,
  because you should not have to supply credentials to find out why a
  server is not working. `add` starts the server once and builds the
  `allow:` list from the tools it really offers, since a server with no
  fence is rejected at load and hand-writing one means guessing names.
  Config edits **insert lines only**: comments, key order and formatting
  survive, an ambiguous file shape is refused rather than guessed, and
  add-then-remove is a byte-for-byte round trip. Documented in
  [docs/mcp.md](docs/mcp.md).

- **A `verify:` can be a tool call.** `mcp:<server>__<tool> {json}`, chained
  with `&&`. Before this a tool-only run was unmeasurable by construction:
  the gate was sent to cmd.exe, `target:` was not a file, and the evidence
  weight was 0. Gates that call only a reader are reported — they pass
  whenever the server is reachable, including over the state that existed
  before the step ran.

- **An undo for state that is not a file.** A server may declare a
  `snapshot:` capture/restore pair and a read-only `state_probe:`, in the
  same `mcp:` syntax with `{path}` substituted. Declared by the operator
  because there is no general way to snapshot an arbitrary system — saving
  a `.blend`, dumping a database and exporting a browser profile share no
  vocabulary. **Nothing is ever restored automatically**: the measured run
  FAILED while leaving a CORRECT scene, so a rollback on failure would have
  destroyed exactly the work that was wanted. Recovery stays explicit,
  through `agentchanti --restore`.

- **`--scope user` for servers you want in every project.** The `mcp:`
  section is the one part of the config that merges across
  `~/.agentchanti.yaml` and the project's; everything else stays
  first-file-wins, because a provider resolved half from one file and half
  from another would be worse than one source. The project wins a name
  collision and the shadowed entry is reported rather than dropped.

### Fixed

- **A tool gate only ran where someone had remembered to wire it.**
  `GateLedger` re-runs every recorded gate after each later stage through
  `Executor.run_command`, which sent a tool gate to cmd.exe and got `'mcp:…'
  is not recognized` — read, correctly for what it saw, as "the gate can no
  longer launch". So the monotonic-gate protection, the one thing that
  catches a later stage breaking an earlier verified step, was
  **structurally absent for every tool-verified step and said nothing about
  it**. Now handled at the one seam every route passes through.

- **The acceptance repair round had no gate check at all**, while being the
  stage most likely to contradict a plan gate — it exists to change the
  artifact until an instrument outside the run goes green. Measured: a step
  deleted an object the task said to leave alone and gated itself on the
  resulting object count; the acceptance check caught the deletion; the
  repair put an object back; and the step's own gate was red at the end of
  a run that reported success.

- **`agentchanti --restore` could never restore external state.** It built
  its tools from a fresh `FileMemory` that no bridge had been attached to,
  so the one mechanism whose whole purpose is putting a live system back
  answered `ERROR: unknown tool` on its only code path. The tests passed
  because they handed in a fake that did answer.

- **An undo that overwrote work done after it.** `--restore` was
  "deliberately additive", which was true about existence and never about
  content: it silently replaced files edited since the snapshot. Anything
  whose bytes differ is now copied to `.agentchanti/pre-restore/` first and
  named in the output.

- **`is` between two wrapper objects is never true.** Host APIs rebuild a
  Python wrapper on every attribute access, so a gate comparing two
  separately-fetched objects with `is` cannot pass over any state. One run
  spent 10 turns, 10 more of recovery and 109,609 tokens failing a node
  graph that was correct; the same task a day earlier drew `==` and passed
  in six turns. The `==` reading is now offered and adopted only if it
  passes.

- **One accurate message when the MCP extra is missing**, instead of the
  right one followed by a misleading one. A bridge that can reach nothing
  is no longer handed to the rest of the run, where every `if bridge is
  None` guard took the wrong branch and reported a wrong cause — a
  `snapshot:` line that was perfectly correct being named as "not a
  runnable tool call".

- **The empty-collection gate covered Python only.** `verify_cmd` could
  report a pass over a suite that collected nothing in every other
  language (#67).

- **A unit test could read, and then write, the developer's real home
  directory.** `_find_config_file` searches `~`, so any test calling
  `Config.load()` could pick up the machine's own provider or servers and
  change its own outcome; `--scope user` turned that into a write. `~` is
  now redirected per test.

### Notes

- A **seeded contract cannot judge a live application** — it is a file
  check. A task whose artifact exists only inside another program needs
  `acceptance_cmds` comparing against a baseline recorded *before* the run,
  which is also the one thing a gate structurally cannot do: a gate sees
  only the end state, so it can never express "this did not change".

- Still open: the ghost has no postcondition kind for external-system
  state, so a tool-only plan's `target:` stays unreconcilable; and
  `check_gate_quality` has no bridge to ask, so a shallow tool gate costs
  the step its turns before anyone says so.

## 0.12.0 — 2026-10-02

Three more languages can earn an independent verdict, and test generation
stops handing them Python's. Benchmarked against an external behavioural
probe across Go, Rust, Java and C — 24 artifacts — with the probe itself
treated as code under test, because five of its own defects failed correct
projects before any of them was trusted.

### Added

- **Rust, Java and C/C++ projects can earn independent evidence.**
  `require_independent_evidence` is satisfiable three ways, and the seeder
  could write a contract only for Python, JavaScript and Go — so a
  greenfield build in any other language had none of the three however
  well it went. Measured on Rust and on Java: a todo manager that passes an
  external 11-step behavioural probe exited 1 on the last line with
  "nothing outside this run's own output verified it". Each contract is
  shipped rather than generated (zero tokens) and written in Python rather
  than the project's own language on purpose — a `.rs` file lands in the
  crate and is compiled by `cargo test`, a `.java` under `src/test/java` is
  compiled and run by Surefire, and a `.c` file is swept into the build by
  `make` or a CMake glob, so a contract in any of them could break the very
  compilation it exists to measure. A floor, not a ceiling: the project
  builds, a runnable command comes out, and it starts without crashing.

- **C is the first supported language with no manifest, and the contract
  says so rather than guessing.** Go has `go.mod`, Rust `Cargo.toml`, Java
  `pom.xml`; C's nearest equivalent is a build system, which says *how* to
  build and never *what* the project is. So a project with no build system
  is **skipped with a reason** rather than judged by a build the contract
  invented — inventing it is how a missing `-lm` gets reported as a defect
  in your code. The binary's name is read from the tree rather than guessed,
  since a Makefile emits whatever its author chose. And a crash is read
  from the **signal**: C prints nothing when it dies, so SIGSEGV/SIGABRT
  (and an NTSTATUS on Windows) is the signal, while a non-zero exit is
  explicitly not one — a CLI given no arguments is supposed to refuse.

- **C and C++ get their own test generation.** `get_backend("c")` returned
  the *Python* backend, so the TesterAgent was told to write pytest for a C
  project and `TEST_FRAMEWORKS` handed it `python -m pytest`. Neither
  ecosystem has a standard framework that needs no install — Unity, CMocka,
  Criterion, Check, GoogleTest and Catch2 all exist and every one would
  have to be fetched — so both answer `make test`, the project's own
  declared target, which keeps a generated suite runnable with nothing
  installed. `verify_cmd_for_language` returns it only when a Makefile
  actually declares the target, as the JavaScript branch only trusts
  `npm test` when package.json defines it.

- **`benchmarks/verify_todo_cli.py`** — one independent behavioural probe
  for every language the todo-CLI task supports. Not part of pytest; it
  spends no API tokens and judges finished artifacts, as
  `verify_dt_invariance.py` does.

### Fixed

- **A gate proven not to measure the artifact no longer halts the run on
  either failure path.** The guard that treats such a gate's red verdict as
  no evidence was wired into one of the two places a failed step is
  handled; the other went straight to the diagnosis loop, whose own marker
  branch fails the step. Measured on a C run whose gate carried Makefile
  escaping into a shell (`d=$$(mktemp -d)`, where `$$` is the PID, so it
  cannot parse): every layer correctly reported the gate as unmeasurable
  and skipped recovery, and the run stopped at step 3 of 5 anyway with 37
  of 43 postconditions never evaluated. Both paths now share one check.

- **A C task is detected as C.** `_TASK_KEYWORDS` had a `cpp` entry and no
  `c` one, so "Build a todo manager in C" detected nothing — and in an
  empty directory there are no files to fall back on either, which the
  seeder treats as "use Python". A C task would have been handed a Python
  contract. C is matched by phrases, never a bare `c`, which in a survey of
  fifteen realistic prompts also matched "vitamin c", "plan c" and
  "option c"; task detection outranks reading the files on disk, so a false
  positive there picks the wrong language for a project sitting in front
  of it.

- **An empty KB no longer costs a round trip for `ls`.** On a greenfield
  task the intent agent's pre-seed returns nothing, and the very next thing
  it did was spend a whole LLM call whose entire output was `RUN_CMD: ls` —
  for a listing the project scan had logged seconds earlier, and which then
  rode into the next prompt as evidence, so the trip cost twice. Observed
  identically on seven runs across six languages. The listing is handed
  over directly; on an existing codebase the KB is not empty and the branch
  never runs.

### Notes

The probe added above was itself the source of five measured false
verdicts before it was trusted, and each is worth knowing if you write one:
a build sharing a CLI invocation's 30-second timeout failed two correct
Maven projects that build in 36 and 38 seconds; `mvn -q` suppressed the
very `Tests run:` lines the check parses, so a project with **zero tests**
exited 0 with no output and was graded PASS; and a project's own `todo`
wrapper has to outrank a guessed invocation, because one build copies its
dependencies rather than shading them and `java -jar` could never run it.
The empty-collection rule — a green exit with no evidence that anything ran
is a verdict in neither direction — now applies in Go and Node too.

## 0.11.0 — 2026-09-30

Benchmarked against an independent probe across five task shapes and three
languages, 35 artifacts in all. Every artifact the pipeline produced worked;
every defect this release fixes was in the layer that judges them. Four
separate runs failed over applications that were correct, one rewrote three
working programs to fix a bug that did not exist, and a whole language could
not earn a verdict at all.

### Added

- **Go projects can earn independent evidence.** `require_independent_evidence`
  is satisfiable three ways, and the seeder could write a contract only for
  Python and JavaScript — so a greenfield Go build had none of the three
  however well it went. Measured: a Go todo manager that passes an external
  11-step behavioural probe exited 1 on the last line with "nothing outside
  this run's own output verified it". The contract is shipped rather than
  generated (zero tokens) and written in Python rather than Go on purpose: a
  Go file would be part of the module under test, collected by
  `go test ./...` and able to break the compilation it is meant to measure.
  A floor, not a ceiling — the module builds, a runnable command comes out,
  and it starts without panicking.

### Fixed

- **A gate that runs perfectly and can never pass is refused before a token
  is spent.** `findstr /c:"Create Next App" app\layout.tsx >nul && exit /b 1`
  reads as "fail if the boilerplate is still there", but when the text is
  absent — the correct outcome — findstr exits 1, `&&` skips the `exit`, and
  that 1 becomes the gate's status. Decided from the shell's own operator
  semantics, so it is a proof rather than a heuristic: audited over 19,526
  real gates, 2 flagged, and both are the incident.
- **A gate proven not to measure the artifact can no longer fail the run.**
  When a gate returns byte-identical failing verdicts across distinct
  versions of the code, its answer does not depend on what the step wrote. A
  failing measurement from an instrument known not to be measuring is not
  evidence of failure. Both measured runs logged `Evidence: independent` on
  the line immediately above `Pipeline failed`.
- **A CLI refusing an empty command line is not a crashed app.** The smoke
  test launched `python main.py` with no arguments, the CLI exited 1 exactly
  as its task required, and the smoke test called it a crash and rewrote
  `main.py` three times. The discriminator is a traceback, not the output
  text — the measured launch printed nothing at all. Fixing it also cut that
  case's tokens 29%, which is the three repair calls no longer spent on a
  non-bug.
- **A gate cannot read `%CD%` out of the process environment.** `CD` is a
  cmd.exe dynamic variable: it expands on a command line and is never placed
  in a child's environment block, and an inline script runs without cmd.exe
  at all. `path.resolve(undefined, …)` threw before the gate could test
  anything — 167k tokens over an artifact that passes its probe. A command
  that exports the name first is deliberately still allowed.
- **Where a page's content lives is a rendering choice, not a defect.** The
  shipped JS contract graded the emitted HTML, so a Vite or CRA app serving
  `<div id="root"></div>` failed while Next passed. Measured across three
  working home pages: 463 bytes failed "too small", 637 failed "no content
  regions", and 762 passed only because the model happened to add a
  `<noscript>` fallback — markup that renders exactly when JavaScript does
  not.
- **A CLI is not a broken web app.** That same contract was installed into a
  command-line project and asked whether it "builds and emits a real page".
  A web build now needs a build script *and* a web signal, because the
  measured project declared `"build": "node -e \"console.log('No build step
  required')\""` purely to have one.
- **A gate asserting how a script is spelled cannot fail on behaviour.** A
  gate requiring `scripts.test === 'node --test'` stayed red over a project
  whose script was `node --test test/todoManager.test.js` — the same suite,
  named explicitly.
- **A step's gate measures that step.** A bare `python -m unittest -q`
  collects the whole directory, including the seeded contract the step may
  not edit: 20 of a run's 39 turns against a contract it was never allowed
  to fix.
- **A missing name is not a missing module.** `cannot import name 'Game'` is
  true of a missing module and false of a missing name; the plan's
  `exports:` says which.
- **A UTF-8 BOM is not part of the task.** Every prompt file written by
  Notepad, most Windows editors, or PowerShell's `-Encoding utf8` starts with
  one, and `str.strip()` does not remove it. It reached the planner and the
  acceptance seed's task fingerprint.
- **The evidence pre-flight asks the seeder which languages it serves**
  rather than restating them, a list that had already drifted past both
  JavaScript and Go.

### Performance

- **The code graph answers the wiring question before an LLM is paid.**
  Profiled at 6,719 prompt tokens per run — 20.7% of an entire run —
  answering "No wiring issues found" every time. Three of the four things it
  checks are decidable from the import/export graph the pipeline already
  builds. A clean graph skips the call; a dirty one still makes it, with
  named findings instead of a pile of files. The refusal to judge is
  load-bearing: a graph that cannot see the project is not a clean graph.
- **The intent loop's invariant instructions come before its evidence.** The
  evidence grows every iteration and sat ahead of ~2,582 tokens of fixed
  text, leaving successive prompts sharing 38 tokens against a 1,024-token
  cache minimum; now ~2,621. No saving is claimed: measured directly against
  the API with a fresh prefix, `chat/completions` and `/v1/responses` both
  write the cache on every call and never read it back, so the prompt is
  merely eligible.

## 0.10.1 — 2026-09-25

Six more live runs, six more failures over applications that worked. Three
were checks no code could satisfy; two were the run destroying the only
evidence it had; one was a question the project files already answered.

### Fixed

- **A check that greps a file with forward slashes now finds it.** `findstr`
  reads a `/` anywhere in an argument as a switch, so a path like
  `my-app/components/NavBar.tsx` was never opened — four component steps
  stalled over four correct components. The gap is worth stating: the
  `grep`→`findstr` translation had converted separators since the day it was
  written, and nothing covered a `findstr` the planner wrote itself.
- **A check that reads `pyproject.toml` the wrong way is refused up front.**
  `tomllib.load` needs a file opened `'rb'` and raises against any project,
  whatever the file contains.
- **The agent can no longer replace the standard library.** Answering that
  check, one run wrote a `tomllib.py` into the project root — Python searches
  the project directory first, so it replaced the real module for everything,
  including the test runner. Writes and edits to a top-level file named after
  a standard-library module are refused; the list is narrow, because `types.py`
  and `queue.py` are names a project may legitimately own.
- **A run can no longer rewrite the check that judges it.** The contract
  seeded from your task text, before any code exists, is the only verification
  a greenfield run does not author. One run grew it from 52 lines to 394 to
  match a layout it had chosen, and failed on the last line having discarded
  its own evidence — over an application whose own suite passed 350 tests.
  Writes, edits and plan-declared targets are refused, and the bytes are
  restored if anything changes them by another route: a formatter run through
  a shell command (`ruff --fix` removing two unused imports) cost a later run
  exactly the same way. Reading is always allowed, and the refusal says what
  to do instead — change the project, and if the contract assumes a layout you
  did not build, say so.

### Changed

- **The project's own files decide its language**, instead of an LLM call on
  every run. A tree holding `tsconfig.json`, `next-env.d.ts` and `.tsx` files
  is not a question worth asking a model — it cost about 2,800 output tokens
  per run. The model is still asked when the evidence disagrees with itself,
  such as a `go.mod` inside a Django project.

## 0.10.0 — 2026-09-23

Thirteen live runs across three models on one Next.js prompt. Every run
built a working application, and three were reported FAILED anyway — each
by an acceptance check the plan itself had written, and none by anything
wrong with the code. A fourth run hung for four hours.

### Fixed

- **A check naming a program you do not have is refused before it costs
  anything.** A repaired check answered with `grep` on Windows, where there
  is no grep: ten turns, an escalation, and then a resume that reloaded the
  same check from the checkpoint and stalled again. Such a check is now
  translated to `findstr` where that is faithful, and refused where it is
  not. The repair is also told which shell it is writing for.
- **A check left as `cd my-app && ...` is refused.** The placeholder check
  only ever recognised `<angle brackets>`, so a literal ellipsis — a blank
  the plan never filled in — ran verbatim and failed a working app.
- **`tsc <file>` no longer fails a correct page.** Naming a file makes
  TypeScript ignore `tsconfig.json`, dropping the JSX setting, the types
  and the `@/*` aliases. The project-wide form is tried when the check
  fails, and adopted only if it passes.
- **A check reading `.next/server/app/page.html` is corrected.** Next names
  prerendered HTML after the route — `/` is `index.html` — so that path is
  never emitted, and no edit to the page could have satisfied it.
- **A command that outlives its timeout can no longer hang the run.** A dev
  server started with `start /b` survived the kill, kept the command's
  output pipe open, and the pipeline waited on it for four hours. Commands
  now run inside a job object so the whole tree is killed, the pipe is
  abandoned rather than waited on, and the agent is refused a dev server
  outright — a server never exits, so it could only ever return by timing
  out.
- **A nested git repository is no longer reported as an empty folder.**
  `create-next-app` runs `git init` inside the app directory, and the scan
  stopped at that boundary — telling the planner a 22-file app was BLANK,
  the same premise that deleted a project in 0.8.6. Wave snapshots now also
  say plainly that they cannot cover such a directory, and point at
  `agentchanti --restore`, which can.
- **A framework's route files are no longer "orphaned exports".** Nothing
  imports `app/page.tsx` — the router loads it by path — so every Next.js
  run spent an LLM call per wave trying to wire it in, and the only fix
  available would have broken routing. Covers Next, SvelteKit, Nuxt, Astro,
  Remix and Vite entry files.

### Changed

- **The planner has its own output ceiling** (32,768), because a plan cut
  off is discarded and regenerated whole — so hitting the limit costs the
  whole generation twice.
- **A plan cut off is now continued, not rewritten.** The complete steps are
  kept and the planner is asked only for the rest. Measured before this: a
  model hit the ceiling three times in a row, spending six minutes of a
  thirteen-minute run on plans that were thrown away.
- **A model reply cut off mid-file is no longer kept in the conversation.**
  It was being paid for again on every later turn — one measured step grew
  from 6k to 35k prompt tokens that way, 45% of the run for one file. The
  model is now told its reply was cut off and asked to call the tool.

## 0.9.0 — 2026-09-17

### Added

- **Nothing you had before a run can be lost.** The project is copied before
  anything reads or plans against it, and `agentchanti --restore` puts it
  back. It needs no git — the previous safety net only worked in a
  repository, and only from a point after the planning that could already
  have gone wrong. Build output and dependency trees are skipped; a very
  large tree is refused outright rather than half-copied, and says so.
- **A built-in acceptance contract for JavaScript and TypeScript projects.**
  Asking a model to write one before the code exists produced four contracts
  in a row that failed correct projects, each in a new way. The contract is
  now shipped with agentchanti, costs no tokens, and checks that the project
  builds and emits a real page for its root route. It is still independent:
  nothing in it is written by the run, and editing it withdraws it as
  evidence.

### Fixed

- **A seeded JS contract can no longer depend on starting a server**, which
  is the most environment-fragile thing to write blind and the cause of
  three consecutive false failures. Contracts now read what the build left
  behind.
- **A JS contract that cannot fail on wrong behaviour is repaired.** Checks
  that only assert a file exists, or restate a literal, no longer count as
  verification.

## 0.8.6 — 2026-09-17

### Fixed

- **A project you have not committed yet is no longer invisible.** The scan
  counted only files git already tracked, so an app created by hand and not
  yet committed read as an empty directory — and a plan built on that
  premise deleted it and scaffolded over the top. The scan now counts
  untracked files too, and skips only what git actually ignores.
- **A command that would destroy your work is refused.** The checks that
  have long protected `verify:` lines from `rm -rf`, `rmdir /s` and
  `taskkill` now apply to every command the pipeline runs, including a
  plan's own steps. Clearing build output (`node_modules`, `dist`, `build`)
  is still allowed — only deleting a directory that holds real files is
  refused.

### Added

- **JavaScript and TypeScript projects can earn a verified result.** The
  acceptance seeder was Python-only, so a JS/TS project with
  `require_independent_evidence` set could never satisfy it however well the
  run went. Such a project now gets its own Node contract
  (`acceptance.contract.test.mjs`), written before the first step and run
  with plain `node`. It is screened for shape and for commands that cannot
  run on this platform; the deeper checks the Python contract gets do not
  read JavaScript yet, and the run says so.

## 0.8.5 — 2026-09-17

### Fixed

- **A run no longer fails because its acceptance contract was refused.**
  0.8.4 added a check for a contract that samples a game window before the
  first frame is drawn, and refused the contract when the repair did not fix
  it — which left no contract at all, so a run with
  `require_independent_evidence` set failed outright. The check now keeps the
  contract and warns instead, the way the documentation-wording check already
  did. Regression introduced in 0.8.4.
- **A burned seeding response is retried.** If the model spends its output
  budget on reasoning and returns nothing usable, the run used to proceed with
  no independent check at all — measured on a Django build that passed every
  ground-truth command and still exited 1. The first generation now gets the
  same retries every other step of seeding already had.

### Changed

- **Benchmark tasks may set their own timeout**, and a run the harness killed
  is reported as `TIMEOUT` rather than `FAIL` — it is not a verdict about the
  pipeline either way.

## 0.8.4 — 2026-09-16

### Fixed

- **A seeded contract no longer samples the window before anything is drawn.**
  A contract that waited for a pygame surface to exist and then read its
  pixels in the next statement was measuring the blank buffer, not the
  program — a fresh surface is one colour — so it failed a working game
  roughly at random. The seeder now catches that ordering and repairs it.

- **A pytest-style test file no longer loses the run its evidence.** Every
  pre-existing test file was executed with `python -m unittest`, which
  collects only `TestCase` subclasses — so a suite written as plain
  `def test_x()` functions collected nothing, counted as proving nothing,
  and (with `require_independent_evidence` set) failed the run over correct
  code the project's own `pytest` had just passed. Each file is now run
  with a runner that can collect it.
- **A file is no longer written where a package already owns the name.**
  When a step promotes `tests.py` into a `tests/` package — ordinary, and
  idiomatic in Django — both claiming `core.tests` breaks test discovery
  for the whole app (`ImportError: 'tests' module incorrectly imported`).
  All three writers now refuse and say where the code belongs: the plan's
  inline writes, the agent's own `write_file`, and Ghost Heal's restore of
  a plan-declared file. And when a package grows up beside a framework's
  own empty scaffold (`django-admin startapp` writes `tests.py`), the stub
  is removed once the package exists — but only when it declares nothing,
  so a module with real content in it is always kept and reported.

Tested before release: the full benchmark sweep (8 tasks, ground truth 7/8,
zero false greens) plus three clean-slate `--prompt-from-file` runs, the
last of which passes on this exact tree and whose contract runs green three
times by hand.


## 0.8.3 — 2026-09-16

### Fixed

- **A `findstr` check that could never pass on Windows.** `findstr` splits a
  quoted search string on spaces and matches any single word, so a gate
  such as `findstr /x "snake_game 0.1.0"` fails even when the program
  prints exactly that line — and hides the output it rejected, so the model
  cannot see why. Measured on 0.8.2, one such gate consumed 79% of a
  472k-token run before it failed. These gates are now recognised before
  the step starts and run as `findstr /x /c:"..."`, the literal-phrase form.
- **No more recovery turns on a gate already proven broken.** Once a gate is
  marked stalled (it cannot measure the code), the step now stops. It used
  to run a recovery loop and an escalation against the same gate — 20
  wasted turns in the measured run.

Tested live before release on the release-candidate build: the snake prompt
passed 3 times and a second (pinball) prompt passed once, all verified by
their seeded contract.

## 0.8.2 — 2026-09-16

Measured over a series of runs of one ordinary prompt ("create a 2 snake
game in python include production ready features") and a 0.7.0-vs-0.8.2
A/B of three paired runs. In every failure investigated, the generated game
was correct and the harness was wrong.

### Changed

- **A contract the run wrote can no longer fail the run on its own.**
  With `require_independent_evidence: true`, a run used to exit non-zero
  whenever the only independent check was the acceptance contract the
  pipeline wrote from the task, before any code existed, and that contract
  did not pass. Four consecutive runs failed that way over working games,
  each on a different contract mistake. Such a run now finishes, reported
  clearly as **not independently verified**. Your own `acceptance_cmds`,
  your own test files, a run with no evidence at all, and a contract the
  agent edited still fail the run exactly as before. Applied in the CLI and
  the library API alike.

- **The contract-writing prompt is back to the 0.7.0 prompt.** It had grown
  from 7 rules to 11 without improving results. The checks for each
  mistake remain; their guidance is now sent only to a contract that makes
  that mistake.

### Fixed

- **A combined gate could never pass on Windows.** When the pipeline joins
  two `python -c` checks with `&&`, cmd.exe misread a `<` inside them as a
  file redirect and reported `The system cannot find the path specified.`
  on every attempt, while each check passed on its own. A correct step
  ended the run. Each script in such a chain now runs without cmd.exe,
  stopping at the first failure.
- **Contract mistakes caught before any step runs**, with a targeted repair:
  - looking for project files one folder above the project
    (`Path(__file__).parents[1]`);
  - sending signals Windows rejects (`send_signal(signal.SIGINT)`);
  - finding the program's window through the Windows desktop instead of
    testing the program (it could never match a venv's child process).
  An existing contract with one of these mistakes is rewritten on rerun
  when no other tests exist.
- **No contract repairs for files later steps haven't written yet.** A
  contract that needed `README.md` mid-run was "repaired" twice (26k tokens
  and three minutes) before the step that writes it had run.
- **`produces: installed pygame>=2.5,<3` is no longer read as two files**,
  one of them named `<3`.

## 0.8.1 — 2026-09-15

### Fixed

- **A wiring-verification fix could fail a run that ended up correct.**
  Wiring verification asks the model for a cross-file fix and applies it
  to source files, but nothing re-ran the gates after it. Measured on
  0.8.0 with a pygame pinball game: the wiring fix made the game create a
  font before `pygame.init()` and broke a passing gate. The regression
  was only noticed at the smoke test's re-check, which blamed
  "smoke-test fixes" (the smoke test had changed nothing), rolled the
  project back to its last green snapshot, and failed the run. The
  rolled-back game passed every gate, launched, and passed its
  independent acceptance contract.

  Gates are now re-checked right after wiring verification, under its
  own name, before the smoke test launches the app. If its fix breaks a
  gate, the fix is rolled back. When the restored project passes every
  gate, the run stands with a warning, since wiring verification was
  never needed for the run to succeed (a failed wiring fix only ever
  warned). If gates are still red after the rollback, the run fails as
  before.

## 0.8.0 — 2026-09-13

Measured over ~32 runs of a two-root React + Express task and a series of
Python game builds. Most of what changed is in the verification layer: the
checks that decide whether a run may call itself verified. In nearly every
incident the generated code was right and the harness was wrong.

### Changed

- **A failed acceptance check is retried instead of ending the run.**
  `acceptance_cmds` used to run once, at the very end, so a plan that
  never built what the contract requires failed on the last line, after
  every gate had passed. It now gets bounded repair rounds
  (`acceptance_repair_rounds`, default 3, `0` disables). They stop early
  when a round changes nothing, and the last round escalates. The banner
  says `verified after N repair round(s)` rather than claiming a
  first-time pass. The write guard that makes this safe was not actually
  wired in before, so a run could have rewritten its own acceptance
  script. It is wired now.

- **Interactive runs are asked for `acceptance_cmds` at plan time** when
  `require_independent_evidence` could otherwise only be satisfied by a
  contract the run writes itself. `--auto` warns instead of prompting, and
  declining always continues.

- **Exact version pins the task never asked for are relaxed.** An
  unrequested `pygame==2.6.0` in the requirements spec or plan becomes
  `pygame~=2.6`. The measured pin had no wheel for the venv's Python 3.13.
  It cost 16 turns and an escalation, and the run finished by rebuilding
  the venv on Python 3.11. Pins the user named, or asked for in general,
  are kept.

### Added

- **The seeded acceptance contract is executed before it is trusted.**
  Every earlier check on it was static, and every measured failure was
  at runtime. It now runs after each wave and again just before the
  verdict. A contract that crashes is repaired, with its own source in
  the prompt. A failed assertion is never rewritten.

- **`READ_FILE: <path>[:start-end]`** for the intent agent, and file
  headers that state what was actually read. A 454-line file used to be
  labelled `full source` after 300 lines.

### Fixed

- **Evidence verdicts.** Six ways a correct run could be failed or
  wrongly verified:
  - A contract result measured before the code existed was handed to the
    final verdict.
  - A test run that collected zero tests counted as a pass one way and a
    failure the other (`tests/__init__.py` failed a run).
  - A contract that opened a Tkinter window and waited for a person.
  - A contract that grepped README wording
    (`Python **3.10 or newer**` failed `python\s*3\.10`).
  - A failing acceptance command reported as "no evidence".
  - A configured acceptance command that never ran was reported as a
    missing one.
- **Multi-root projects** (frontend + backend). Five places answered a
  per-directory question at the repo root:
  - the whole backend was built inside `frontend/`;
  - a CommonJS module was rewritten into ESM;
  - dependencies were installed at the root;
  - an install was skipped because the package existed in the *other*
    project;
  - a root-level Vite app was mistaken for a sub-project.
- **Gates the agent could only pass by damaging the project** are now
  refused:
  - replacing `node` with a `node.cmd` shim;
  - writing a phantom root `package.json`;
  - aliasing `node_modules` with a junction;
  - gates that ask plain Node to load `.jsx`.
- **Leading dots in file paths.** `lstrip("./")` turned `.gitignore`
  into `gitignore`, `.env` into `env`, and so on, across 16 sites. An
  acceptance instrument under a dot-directory (e.g. `.ci/`) could be
  overwritten despite being protected.
- **Language detection** matched keywords inside words: "chan**gin**g"
  detected Go, "**node**s" detected Node, "in**vite**" detected Vite.
- **The env self-heal no longer installs standard-library names** from
  PyPI (it ran `pip install distutils`).
- **KB docs are scoped to the project's framework**, not just its
  language. A Django doc no longer reaches a Pygame plan.
- **Style checks use stylesheets the app actually loads.** A repair
  loop had "fixed" missing CSS by writing into a file nothing imports.
- **The acceptance repair loop would have raised `NameError`** the
  first time it fired (caught by CI before release).

## 0.7.0 — 2026-08-18

### Fixed

- **A dependency install now lands in the venv the run actually uses.**
  A planner step spelled `python -m venv venv && python3 -m pip install
  pygame`. A Windows venv ships `python.exe` and no `python3.exe`, so the
  name fell through to the ambient interpreter and pip reported "already
  satisfied" against *its* site-packages; the project venv ended the run
  holding nothing but pip, and every later command ran under it.

  `Executor._inject_venv_path` cannot cover this, twice over: it is
  computed before the command runs, so a venv the command itself creates
  is not on PATH for the install that follows it, and prepending
  `venv\Scripts` does nothing for a spelling that directory has no entry
  for. Installs are now redirected to the interpreter by absolute path,
  which settles both without depending on name resolution, and `--user`
  is dropped, since pip refuses it inside a venv. Silent when no project
  venv is in play — a project on the ambient interpreter is never
  redirected into one — and silent after a `cd`.

- **A missing package is repaired in the environment, not by editing the
  app.** Everything downstream of that empty venv ran under it, so the
  smoke test's `python main.py` crashed on `import pygame` every time.
  The smoke test's only repair is an edit, so the only repair it made was
  an edit: measured on both benchmark paths, it came back with a
  graphical entry point that silently falls back to headless mode. The
  app then "launched successfully" and every gate stayed green over a
  game that never opens a window.

  A launch crash naming a package the environment lacks is now installed
  into the project venv before the crash is ever shown to a model, and
  that repair does not consume a code-fix attempt, because nothing about
  the code was wrong. Both crash shapes are read: the
  `ModuleNotFoundError` traceback, and the advice an app prints when it
  caught its own `ImportError`. Names the project defines and stdlib
  names are refused — installing those fetches whatever squats on PyPI
  under the spelling — and with no venv of its own the pipeline declines
  rather than write to the ambient interpreter.

- **`tests-never-collected` now asks where a test file sits, not only
  what it contains.** unittest discovery recurses only into importable
  packages, so a suite written to `tests/` with no `__init__.py`
  contributes nothing to `python -m unittest`. Measured: a step spent
  eight of ten turns watching its gate pass on the seeded acceptance
  contract at the root while the six tests it had just written were
  collected by nothing.

  The check fires only when the plan's own command is bare root
  discovery, since that is the only spelling under which importability
  decides whether tests exist — `discover -s tests` makes that directory
  its own top level, and a named target is not discovery at all. Ghost
  heal closes the gap by creating the marker, which is the `EXISTS`
  healer's rule applied to a file the plan did not name: empty *is* the
  correct content of an `__init__.py`, so it invents nothing and instead
  connects a declared target to a declared gate. Replayed against the
  incident's tree, `python -m unittest` goes from 8 collected to 14.

- **A gate that cannot pass on this platform no longer fails the step.**
  `verify_passed` already encoded "exit 0 is not proof"; this adds the
  mirror — exit 1 is not proof either, because a gate can be an invalid
  instrument rather than a failing test.

  Observed on a React/Vite run. The planner declared a `node -e` gate
  whose regex was double-escaped (`[\\s\\S]` rather than `[\s\S]`). Under
  a POSIX shell the quoting collapses one level of backslashes before
  node sees them and the regex means "any character"; under `cmd.exe`
  there is no such collapsing, so node compiled a character class
  matching a literal backslash, `s` or `S`. Identical plan text was
  therefore satisfiable on Linux and unsatisfiable on Windows. The CSS
  edit was correct on the first turn, but the primary loop, the
  escalation to a stronger model and the recovery loop all grade against
  that one command — so a single broken gate defeated all three at once:
  24 turns, ~182k tokens, and a failed run on working code. The escalated
  model even proved the gate wrong by printing each sub-condition, and
  had nowhere to put the finding.

  On a still-red verdict the loop now re-runs the gate once under the
  other shell dialect's reading of the *identical text*. Only a variant
  that PASSES is believed — that proves the original was unsatisfiable,
  since the two forms differ solely by an escaping step one shell
  performs and the other does not. A variant that also fails proves
  nothing and leaves the original verdict untouched, so genuinely broken
  code still fails. The repair is recorded and reused when the monotonic
  ledger re-checks the gate, which would otherwise re-run the form
  already shown incapable of passing and report a regression on unchanged
  code.

  Deliberately narrow: variants come from one whitelisted pure transform,
  are never authored by a model, and are never semantically different
  commands. A looser rule would be a machine for manufacturing false
  greens — mutate the gate until something passes — which is precisely
  what this project's verification layers exist to prevent. The check is
  language-agnostic by construction: it tests behaviour rather than
  parsing a payload, so it covers `python -c`, `node -e`, `ruby -e` and
  anything else equally. (A syntax check could not have caught this one:
  the broken payload is valid JavaScript.)

- **A log file is created only when there is something to log.**
  `setup_logger()` runs at module scope, so *any* import of the package
  opened a timestamped log — including short-lived subprocess utilities
  that never write a line. The style-coupling gate made this visible by
  running `python -m agentchanti...` once per check: a single run left
  ten zero-byte files beside its real 47 KB log, cluttering exactly the
  directory someone opens to find out what happened. The handler now
  defers opening its file until the first record.

- **Markup and stylesheet are checked for agreement on class names.**
  Two files can each be individually correct and jointly wrong. A
  component step writes `site-footer__content`; a stylesheet step in the
  same wave, unable to see it, writes `.site-footer__inner`. Both gates
  pass, the suite passes, the production build passes — an unmatched CSS
  class is still valid CSS — and the page renders unstyled.

  Four of six consecutive runs on one project drifted this way, once
  completely (7 classes rendered, 0 styled). The decisive case had a gate
  asserting eight structural properties of the stylesheet — background,
  colour, max-width container, grid, hover, divider, flex utility row,
  responsive stacking. All eight were true; all eight described selectors
  the markup never rendered. No single-file assertion can catch this,
  because neither file is wrong on its own — only the join is.

  Runs after the build is green, since it answers what the build cannot,
  and is held to the same check re-run as a command so a repair is
  verified rather than believed. Only "rendered but never defined" counts
  as a defect; orphaned rules are reported as the explanation, never as
  the failure. Refuses rather than guesses whenever the answer is
  unclear — a utility or component framework in the dependencies, Sass
  nesting, CSS Modules, or a dynamic `className` — because a false
  accusation sends a correct run into a fix loop.

- **A self-locating suite gate is no longer given the sub-project cwd too.**
  BulkTest's preflight runs the plan-declared gate before substituting the
  framework default. It passed `cwd=<subproject>` unconditionally — so a
  gate that already opens with its own `cd` had the prefix applied twice:
  `cd react-home && npm test -- --run` launched from `react-home/` looked
  for `react-home/react-home`, and cmd.exe answered "The system cannot
  find the path specified" with exit 1.

  The result was a spurious `Plan-declared gate did not pass`, demoting a
  perfectly good gate to the framework runner — precisely the substitution
  this preflight exists to prevent. Every other caller ran the identical
  command from the repo root and it passed. The test mirrors the one
  `_gate_on_declared_verify` already uses before ADDING such a prefix, so
  the two cannot disagree about what "self-locating" means.

- **A step targeting a file the application never loads is reported.**
  A gate can assert seven true things about a file that is not in the
  build, and every check downstream will agree the step went fine: the
  tests render components rather than styles, the build does not error on
  a file it never bundles, and the smoke test only proves the build
  succeeded.

  Observed on a Vite/React project. `src/main.jsx` carried the app's only
  stylesheet import (`./index.css`) while `src/App.jsx` imported no CSS
  at all, so the scaffold's leftover `src/App.css` was never bundled.
  Successive "restyle the header" runs targeted it and wrote twelve
  `.site-header` rules including a full dark palette; the built bundle
  contained one. Nothing in the browser changed across many runs.

  Stylesheets only, and only where reachability can be established: a CSS
  file no entry point can reach is inert by construction, which is a fact
  about the module graph rather than a heuristic. The same claim about a
  JS module is far weaker — dynamic import, lazy routes,
  `import.meta.glob` — so it is deliberately not made. A file the plan
  itself intends to wire up is not an orphan, and anything ambiguous is
  not judged.

  It replans rather than merely warning. It shipped advisory for exactly
  one run, on the reasoning that the right repair varies between
  retargeting and adding the import — and that run settled the question
  the other way: the warning fired correctly, nothing consumed it, the
  step edited the dead file anyway, every gate went green, and the
  interface was unchanged for the fourth time. An advisory nobody acts on
  is indistinguishable from silence. The correction tells the planner to
  fix the TARGET rather than the verify command, since the gate is not
  what is wrong.

- **A gate that cannot observe its own step's file is rejected.**
  `shallow_gate_reason` clears any command matching a test runner, on the
  reasonable ground that a suite asserts real behaviour — but a suite only
  asserts what it can reach, and a stylesheet is not reachable. No CSS
  edit can turn `npm test` red.

  Observed: a step briefed to add a whole footer layout — brand area,
  navigation grid, legal row, responsive breakpoints — was gated on
  `cd react-home && npm test -- --run`. It deleted two words from a
  selector, wrote no footer styling at all, and passed on turn 2. The
  markup shipped with eight classes and not one of them styled, while the
  suite, the build and the smoke test were all green, because none of
  them could see the difference.

  Deliberately narrow: flagged only when EVERY target is a stylesheet AND
  the gate is nothing but a runner invocation. A gate that also asserts
  something about the file is fine, and any step touching executable code
  is left alone.

- **The export-promise warning stopped crying wolf.** Planners spell a
  default export `default Footer`; the JavaScript extractor reports
  `['Footer', 'default']`. Comparing the two literally warned that
  `default Footer` was missing from a file exporting precisely that — on
  every run for a week, never once correctly. The bare-name form is also
  reconciled against a file whose only export is the default, which is
  the same symbol with the name flattened away. A genuinely absent export
  is still reported.

- **A malformed `node -e` gate is rejected at plan time, not paid for.**
  `unrunnable_gate_reason` already refused a `python -c` gate whose
  payload could not be parsed; JavaScript payloads went unchecked. The
  same defect in the other language therefore cost a whole run: a plan
  put `&& npm --prefix react-home run build` INSIDE the quoted script,
  which is a syntax error, and the failure only surfaced after the loop,
  an escalation and a recovery had each spent their turn budget against
  it. Rejected at plan time it costs one replan instead.

  Dispatch is a table of payload-kind → checker, so a further language is
  a row rather than a branch. Silence is the safe answer throughout: no
  node on PATH, a timeout, or any other surprise means "not judged",
  never "rejected", because a false rejection replans a plan that was
  fine.

- **A valid gate using escaped quotes is no longer called unrunnable.**
  The payload is captured from between the command's quotes, so a `\"`
  written for the shell is still backslash-quote in the capture while the
  interpreter receives a plain `"`. Checking the raw text reported good
  gates as broken — verified for both
  `python -c "... open(\"p.json\") ..."` and its JS equivalent — sending
  the planner off to rewrite a command that was never at fault. A
  latent false positive in the existing Python check, found while adding
  the JavaScript one.

- **A gate accepted via an equivalent form is now recorded that way.**
  The loop had two ways to satisfy a gate that no correct work could
  pass — the platform re-reading above, and the older flag-variant escape
  hatch — but only one of them told the monotonic ledger. The other
  passed the step and then let the ledger re-run the *original*, which
  failed exactly as it always had, which read as a regression.

  Observed: a plan wrote `&& npm --prefix react-home run build` INSIDE
  the `node -e "..."` string, making the payload a JavaScript syntax
  error that no code could satisfy. The loop diagnosed it, ran the
  correct form, and recovered the step — then the ledger rechecked the
  malformed original, reported `REGRESSION`, rolled the wave back and
  failed the run. The work had been correct for two minutes.

  The resolution now happens in `_record_passed_gate`, the single
  chokepoint every path funnels through (loop, recovery, classic),
  rather than at individual call sites where it could drift.

- **A step's real imports now outrank the planner's `imports:` line.**
  `imports:` is the planner's opinion and it is optional, yet two
  mechanisms read only that declaration. When a step editing an existing
  file declared `imports: none`, both failed at once:
  `fix_import_dependencies` added no edge, so producer and consumer
  landed in the same wave and ran *concurrently*; and
  `build_step_context` injected no sibling, so neither could see the
  other even if it had wanted to.

  Observed: `src/App.jsx` — whose first line is `import './App.css'` —
  and `src/App.css` were both declared `imports: none`, scheduled as
  `[[0, 1]]`, and written in parallel. The markup used
  `site-footer__nav-title` while the stylesheet defined
  `site-footer__heading`: 3 of 8 classes unstyled and 6 CSS rules
  matching nothing. Tests and the build both passed, because unmatched
  CSS classes are still valid CSS, and the string-presence acceptance
  gates checked each file in isolation.

  Two fixes, both deterministic. `_resolve_import_to_file` now takes the
  importing file, so a relative specifier resolves at all — `./App.css`
  inside `src/App.jsx` means `src/App.css`, which nothing could know
  without the importer's directory (and which the existing
  `.replace(".", "/")` branch mangled into `//App/css`). And plan fixing
  now derives edges from the files themselves, consulting only files that
  already exist — for a file the run is about to create there is nothing
  to read, and the declared imports remain the only signal.

- **Hoisting a scaffold no longer leaves a second copy of the project.**
  `move dir\*` on Windows moves files but *not* subdirectories, so the
  standard hoist an agent writes after scaffolding —
  `npm create vite@latest scaffold -- --template react` followed by
  `move scaffold\* . && ... && rmdir scaffold` — silently left `src\` and
  `public\` behind. The `rmdir` then failed with "The directory is not
  empty" (exit 1) and the run carried on with two copies of every
  component. Seen twice in one afternoon: a leftover
  `vite-react-scaffold\` and a nested `home_page\home_page\`.

  The cost is not just clutter. Both orphan trees were indexed, so
  semantic search served later steps a stale duplicate of the very file
  they were editing, and the project scan reported 17 files where 11
  existed. The rewrite now adds a subdirectory pass, and leaves the
  (emptied) source directory in place because a later segment of the same
  chained command routinely still refers to it.

  Grouped in parentheses, which is load-bearing: ungrouped, a caller's
  trailing `&& rmdir scaffold` binds to the `for` body rather than to the
  rewrite as a whole, so it runs only when a subdirectory happens to
  exist and silently does nothing — with exit 0 — when the directory is
  flat.

- **A command that fails silently is no longer met with "fix the code".**
  The repeated-failing-command nudge told the model *"the failure is in
  the code, not in how the command is invoked. Read the error above."*
  When the command produced no output there is no error to read, so the
  advice was unactionable — and its certainty was sometimes simply wrong,
  as in the mis-escaped gate above, where the source had been correct
  since the first turn. In that run the model eventually printed the
  check's conditions one at a time and found every one of them true; that
  was the right move, reached far too late.

  A silent repeated failure now asks for that evidence directly: make the
  failure observable, run a form that prints each condition separately,
  and if all of them hold say so and quote the output. The original
  wording is unchanged whenever there *is* an error to read. This cannot
  be used to dodge a step — the acceptance gate is run by the harness,
  not by the model, so talking itself out of the work still does not
  finish it.

Two further defects found by a fourth A/B iteration over the Pac-Man task,
where both modes passed and both artifacts held every wall invariant under
an independent drive (fixed 1/60, jittery, hostile, and dt=1.0). Neither
defect broke the run — both quietly made it more expensive.

### Fixed

- **Inline scripts no longer have their output swallowed by `cmd.exe`.**
  `Executor.run_command` runs everything through `shell=True`, so a
  perfectly ordinary `python -c "...assert n > 0..."` had its `>` read as
  redirection: the command's real stdout was written to a file literally
  named `0` in the project root, and the caller received an empty string.
  Escaped quotes make it worse — they break cmd.exe's quote tracking, so
  even a `>` written inside quotes is treated as an operator. Observed
  live: two agent-loop verification commands returned nothing, the model
  could not see why its own code "failed", and the step burned all eight
  turns and escalated to the stronger model.

  A single inline-script invocation now bypasses the shell entirely. The
  gate is deliberately narrow: the command is parsed with the real Win32
  parser (`CommandLineToArgvW`, not an approximation that would silently
  produce a different argv), and is diverted only when it splits into
  exactly three arguments — interpreter, inline-script flag, script.
  Genuine shell syntax always survives parsing as extra arguments
  (`python -m pytest > out.txt` splits into five), so a three-element argv
  proves there is no shell work to do. Scripts containing no shell
  metacharacter keep the existing path. The interpreter is resolved
  explicitly against the run's PATH, because `subprocess` does *not*
  honour env's PATH when locating an executable on Windows — without that,
  the fix would have quietly moved every inline script off the project
  venv and onto the system interpreter.

- **A crashed test runner is retried instead of believed.** The
  plan-declared suite gate already treated an abnormal exit as "no verdict"
  and retried it; the framework runner it falls back to did not. A green
  10-test pygame suite access-violated (`0xC0000005`) inside an iterative
  BFS — no SDL, no recursion — and the crash was read as a real failure,
  starting a fix cascade against code that was never broken. It now gets
  the same single retry, which passed with zero code changes.

## 0.6.5 — 2026-08-07

Closes the gap left open by 0.6.4's FileMemory work: memory was made to
agree with the filesystem, but nothing stopped the write reaching the
filesystem in the first place.

### Fixed

- **The agent loop cannot replace a manifest it did not write.** The
  classic writer has always refused to overwrite a dependency manifest it
  did not create (`Executor.write_files`); the loop's `write_file` went
  straight to disk with no such check. A model regenerating
  `requirements.txt` or `package.json` from memory could therefore replace
  the project's real one with a shorter version, dropping dependencies —
  and every later step would build and test against a different dependency
  set than the project actually has, which is the kind of failure that
  looks like a code bug for a long time.

  The test is create-versus-overwrite, not existence: creating a manifest
  is legitimate and common (5 of 8 benchmark runs did it), and a run that
  wrote one must be able to update it. Within a step the instance tracks
  what it created; across steps the answer comes from FileMemory, because
  `build_step_tools()` builds a fresh `AgentTools` per step. Only a
  manifest that existed before the run began is refused, and the refusal
  names `edit_file` — exact-match and single-occurrence, so it cannot
  silently discard the rest of the file — as the way to add a dependency.
  Ordinary source files are unaffected.

## 0.6.4 — 2026-08-07

The two defects observed alongside the 0.6.3 fence bug, neither of which
caused that failure but both of which would hide or repeat one — plus four
more found by a third A/B iteration over the Pac-Man task, where both modes
passed (loop 4:45 / $0.43, classic 16:25 / $1.34) and every artifact was
checked against an independent wall-invariance drive.

### Fixed

- **A halted pipeline exits non-zero.** The failure branch logged "Pipeline
  failed", wrote the HTML report, and fell through returning `None`, so the
  process exited 0. A benchmark run that stopped at step 11 of 12 after three
  failed diagnosis attempts, having never written its tests, still returned
  `EXIT=0` — indistinguishable from success to CI, a `&&` chain, or any
  harness reading `$?`. `_main_impl` now returns 0/1 from the
  `pipeline_success` flag it already had and `main` exits with it. Returned
  rather than raised, so watcher and executor cleanup still run first.
  `--version`, the `kb` subcommand and an aborted prompt return `None` and
  stay 0; SIGINT stays 130; an unhandled exception is still re-raised.
- **The fuzzy parser no longer truncates at, or invents files from, inner
  fences.** `parse_code_blocks_fuzzy` searched every pattern's body with an
  unanchored non-greedy `` (.*?)``` ``, so a block ended at the first ```
  anywhere. Two consequences. It returned the same truncated document the
  strict parser did on 0.6.3's README — and then, because Pattern 3 takes its
  filename from the line above a fence, the document's own usage examples
  kept matching: a README's install and run instructions were emitted as
  phantom `requirements.txt` and `main.py` files to write. Separately, an
  unanchored search ends a diff block on its own `+``` ` line, so a diff
  touching any Markdown file was cut at the first fence it added. Fence
  detection is now anchored to line starts and shares one span helper with
  the strict parser; the patterns walk top-level blocks only, and Pattern 3
  resumes past each block it takes so a document's interior can never be
  re-read as further filenames.
- **Sanitising a verify gate no longer corrupts `set VAR=value` on
  Windows.** `_declared_verify_cmd` split a gate on `&&`, stripped every
  segment and rejoined with `" && "` unconditionally — rewriting whitespace
  even when it dropped nothing. On `cmd.exe` that is not cosmetic:
  `set VAR=dummy && next` assigns `"dummy "`, trailing space included. A
  planner wrote `set SDL_VIDEODRIVER=dummy&& ...` precisely to avoid that;
  the space put back made SDL look for a display driver named `"dummy "`,
  failed the gate, and cost a diagnosis round that "fixed" it by adding an
  environment-scrubbing function to the *generated* project's `main.py` —
  harness damage shipped in the delivered artifact. The repair now runs
  unconditionally on the resolved gate — the planner writes the spaced form
  about as often as this module reintroduced one, and a first, narrower fix
  that only repaired chains the sanitiser had reassembled left the
  planner-authored case broken (caught by the next benchmark run: the same
  gate failed three times in a row while the generated `main.py` was
  correct all along). Non-assignment segments keep their spacing, so
  `cd app && npm test` is unaffected.
- **A manifest a step just created is tracked in FileMemory.** The
  protected-basename guard exists to stop a hallucinated replacement
  clobbering a real manifest, but it tests `os.path.isfile()` — true the
  moment the file is written — so a manifest the run had just created
  looked pre-existing and was dropped. The content then stayed invisible to
  dependency checks, context injection and the checkpoint for the rest of
  the run, while the log claimed a skip that protected nothing. Fixed on
  both paths: the agent loop's `AgentTools._record` runs *after* its write
  has landed, so it now records unconditionally; the classic path
  distinguishes create-from-overwrite using the pre-write existence set it
  already computed. A genuinely pre-existing manifest is still protected on
  disk and in memory. Seen in 5 of 8 benchmark runs.
- **pytest is not installed for a runner that never runs.**
  `_ensure_pytest_available` ran before the plan-declared suite gate, and
  that gate passed on every run of a unittest-based project, so each run
  paid a pip install and a network round-trip for a runner never invoked.
  Moved to the fallback path that actually needs it.

### Benchmarks

- **`verify_dt_invariance.py` no longer reports a working game as broken.**
  Two of six artifacts in one session got `VERDICT: FAIL - game raised ...`
  from exceptions raised by the harness's *own* probes rather than by the
  game: `set_direction(1, 0)` against a name-based API raised `ValueError`,
  and `pixel_to_tile(px, py)` against a signature taking one sequence raised
  `TypeError`. Derivation is now separated from the drive loop — anything
  raised while deriving an artifact's vocabulary is a refusal (exit 2), and
  only the drive loop can produce a FAIL; the probes try each known
  convention instead of assuming one. Two selection bugs surfaced while
  fixing it: a two-argument `can_move`/`walkable_neighbor` takes
  `(tile, direction)`, not `(col, row)`, and `is_walkable` tied with
  `is_position_walkable` on every ranking term so `dir()` ordering decided
  the winner — "position" usually means pixels, so it answered in the wrong
  coordinate space. Ranking now prefers the plainest canonical name and is
  deterministic. All six artifacts verify: 6 PASS, matching six independent
  hand-written drives (before: 3 PASS, 2 false FAIL, 1 refusal). One of
  those original passes was luck — it had been using
  `get_walkable_neighbors`, which returns a *list*, as a boolean wall test.

## 0.6.3 — 2026-08-07

One fix, found by A/B benchmarking `agent_loop` on/off over the Pac-Man task.
The classic path halted at step 11 of 12 on a bug in the extractor, not in
the model's output — and because the bug is deterministic, no retry could
ever escape it.

Two full iterations were run per mode, folder cleared between every run.
Before the fix: classic halted (8:01 / $0.800), loop passed (5:29 / $0.524).
After: classic passed 16/16 (9:05 / $0.922), loop passed 8/8 (5:23 /
$0.484). All four artifacts were checked against an independent
wall-invariance drive as well as their own suites. Loop read 35-42% of its
input from the prompt cache in both runs; classic read 0% in both.

### Fixed

- **Generated Markdown is no longer truncated at its first inner code
  fence.** `Executor.parse_code_blocks` matched a file's body with a
  non-greedy group (`` (.*?)\n``` ``), which ends at the FIRST fence line
  inside the block. Correct for source files, wrong for any file whose own
  content contains fences: an 808-token README was written as 15 lines /
  417 bytes, cut off mid-sentence at "install the required dependency:",
  because every command the step's verify gate looked for lived inside a
  fence. The gate failed correctly, but all three diagnosis attempts
  regenerated the same document, hit the same truncation, logged "previous
  fix changed nothing", and the pipeline halted having never written the
  tests. Extraction now splits the response by `#### [FILE]:` marker and
  requires a closing fence at least as long as its opener, so a model that
  wraps ``` content in a ```` fence parses exactly. Where both fences are
  three characters the nesting is genuinely ambiguous and the file's own
  format breaks the tie — outermost fence for `.md`/`.rst`/README-likes,
  first closer for source files, so a follow-up example block is still not
  swallowed into the file above it. The same rerun that halted before now
  produces a 158-line README with its 12 inner fences intact and passes the
  gate on the first attempt. The `agent_loop` path was never affected:
  `write_file` receives content as a structured tool argument and no fence
  parsing is involved.

## 0.6.2 — 2026-08-07

Five fixes from continued A/B benchmarking of `agent_loop` on/off over the
Pac-Man task with adversarial delta-time invariants. The theme is the
harness: in every case the model did work the pipeline then discarded,
hid, or graded against the wrong thing. Each fix carries a regression test.

Benchmarked after these changes, one run per mode, both passing their own
suite and an independent wall-invariance check: loop 5:01 / $0.4778 / 49%
prompt-cache hit; classic 7:55 / $0.5872 / 3%. This is the first classic
run on this task to pass ground truth.

### Fixed

- **A failing command is routed by its error, not its shape.** A step whose
  gate was a bare console script (`ruff check messy.py`, not on the child
  process's PATH) was told "the failure is in the code — edit the source",
  though the source was already correct. Routing now matches the failure
  signature itself (not recognized / command not found / No module named /
  executable file not found / cannot find the path), so any command failing
  that way gets environment advice, including invoking an installed-but-
  unPATHed tool as `python -m <tool>`. Assertions and tracebacks keep the
  original wording verbatim. The run this came from reported failure on a
  task ground truth showed had PASSED, after 22 turns and 61.9k tokens.
- **The repeat-command nudge survives across attempts.** The streak reset
  every attempt, so a command re-run once per attempt across loop →
  escalation → recovery never tripped it. It is now seeded from the attempt
  journal; an edit within the attempt still clears it.
- **A step cannot shadow a dependency whose install just failed.** After a
  `pip install pygame` failure, one run wrote a local `pygame/` package
  whose own docstring said it performs no real rendering — shadowing the
  real library, so every later step and test would have passed against a
  no-op renderer. Blocked only when an install of that exact distribution
  failed in the same step, and only for a new top-level module or package.
- **A rejected chunk edit is no longer re-parsed as whole files.** Pattern 5
  attributed indented method bodies to modules on a single symbol match,
  writing three method bodies over three real files. A complete file passes
  the new check trivially.
- **A test suite the project's own runner cannot find is not done.** A run
  shipped a false green: six steps verified early, the pipeline reported
  success, and the delivered project answered `python -m unittest -v` with
  "Ran 0 tests" — nothing had made `tests/` a package. A path-scoped gate
  proves the file runs and says nothing about discovery, so the TEST step
  now re-runs its own gate with the file scoping stripped and fails when
  that collects nothing.
- **A CONFIG_BUG fix may only touch config files.** Observed rewriting five
  source modules under a triage meaning "the test environment is
  misconfigured", taking a suite from 1 failure in 61 tests to 4 failures
  and 3 errors in 64. A repeat CONFIG_BUG verdict that changed nothing now
  routes to the source path.
- **Compound commands are never token-rewritten.** `pip install -U pygame
  && pip freeze > requirements.txt` was reassembled into `pip install -U
  requirements.txt && freeze`, became a step's gate, and killed a run at
  step 1 of 9 with an otherwise correct plan.
- **The plan's own test runner is honoured.** A task whose acceptance was
  `python -m unittest -v` had pytest installed and used anyway. Relatedly,
  `unittest discover -v tests/test_x.py` read the path as a start directory
  and ran zero tests, recording a game with 61 of 63 tests passing as 0/2.
- **Windows: `| head -N` is dropped rather than failing the command.** head
  does not exist there, so the pipeline died before the command ran. pip
  self-upgrades now route through `python -m pip`.

### Performance

- **A loop step ends as soon as its gate goes green.** Steps averaged 7.6
  turns against a max of 8, so they essentially never finished early, and
  the whole conversation is resent every turn (~27k prompt tokens on late
  turns against ~2k at the start). The gate is now checked as soon as an
  edit lands — one subprocess, no tokens. On the same 7-step plan: 305,306
  tokens rather than 821,235 (-63%), 282s rather than 517s, avg 4.4 turns
  rather than 7.6, with the artifact still passing its suite and the
  independent dt-invariance check.
- **The Anthropic chat path asks for a prompt cache.** `agent_loop` keeps
  its system prompt byte-identical *for* prompt caches, but the request
  never set `cache_control`, so a run billed 1,224,846 tokens sent and 0
  cached. Three breakpoints take the hit rate to 65% and cut full-price
  input per loop turn from 18,688 to 7,492. The billed prompt is now
  reported as input + cache_read + cache_write, since `input_tokens` alone
  makes a working cache look like a shrinking prompt.
- **A weak `verify:` is repaired in place instead of regenerating the plan.**
  A re-plan cost 8,214 sent / 3,219 received to fix one line and churned the
  step decomposition; the repair costs ~500 tokens. Shell-level assertions
  count as teeth; `assert True` does not.
- **An empty response that billed output tokens is treated as a reasoning
  burn even when `finish_reason` is "stop".** Only cap-hits were detected,
  so a burn wearing a clean stop fell through to the anti-`<think>`
  preamble, which cannot help server-side reasoning and mutates the prompt,
  losing prompt-cache reuse. Gemini's thinking cap is now persisted in
  `~/.agentchanti/effort_floors.json` alongside the OpenAI floor,
  namespaced so a numeric budget and an effort string cannot be confused.
- **A failing command re-run unchanged is nudged, then `run_command` is
  withheld.** Commands compare with `cd` prefixes and output pipes
  normalised away, since the retry usually arrives redressed rather than
  repeated. One step spent turns 4–7 re-running one gate from four
  directories (~38k tokens) while the defect went untouched.
- **A chunk edit whose line range no longer matches splices the named
  symbol** instead of discarding the fix and spending an attempt on nothing.

### Benchmarks

- `verify_dt_invariance` no longer refuses a game it can drive: a 3-arg
  `is_rect_wall_free` outranked `is_walkable` purely by spelling "wall" and
  carried the opposite polarity. The probe now reads arity and polarity
  before it trusts a name.

## 0.6.1 — 2026-08-05

Correctness and context-hygiene fixes found by an A/B benchmark of
`agent_loop` on/off over eight runs of a Pac-Man task with adversarial
delta-time invariants. Every fix carries a regression test that fails on
the previous code.

### Fixed

- **A package initializer no longer runs before the module it re-exports.**
  A plan gave `src/__init__.py` and `src/pacman.py` the same `exports:` but
  only `depends:1.1`, so they shared a wave. The initializer ran with
  nothing to import and satisfied its gate — `assert all(x is not None
  ...)`, which is true of `class Game: pass` — by writing four stub
  modules. Every gate, the smoke test and 8/8 unit tests passed while
  `from src import Game` returned an empty shell. The missing edge is now
  inferred from `exports:` overlap; `fix_import_dependencies` could not
  help because it derives edges from `imports:`, and that plan declared
  `imports: none`.
- **A gate that contradicts the task no longer costs the work that
  satisfies it.** A plan gated a step on `assert p.can_move()` against a
  `can_move()` meaning "is currently moving", so it demanded a
  freshly-built player already be in motion — while the task demanded
  "2000+ frames without the player moving". Diagnosis made the player
  auto-start, the suite's idle test then failed, its fix regressed the
  gate, and rollback discarded the correct fix. When a test suite is green
  and only inline gates are red, the conflict is now reported and the
  working tree kept. The run still fails: an unresolved red gate is never
  reported as success.
- **KB docs are scoped to the language they are for.** `seeder.py` passed a
  hardcoded `"all"` as the language of every doc it emitted, so the filter
  in `GlobalKBStore` could never exclude anything — "React Component Export
  Instructions" was injected into every step of a Python/Pygame run,
  alongside Django and Vitest material, at 2.8k–3.9k tokens per step. Docs
  now declare their real language, `language:` accepts a comma-separated
  list (`"javascript, typescript"`), and a doc naming a framework the task
  never mentions is dropped — which the language filter alone cannot do,
  since the Django docs are correctly tagged `python`. Measured on the same
  task: foreign-stack docs injected per run went from 5 to 0.
- **Streaming calls survive a reasoning model's silence.** The OpenAI
  streaming POST used a 120s read timeout, which `requests` applies to the
  gap *between* bytes; a reasoning model emits nothing while it thinks. A
  planner call died at exactly 120s, was retried (re-billing the prompt)
  and then downgraded to the non-streaming path — up to 3× the tokens of
  one call. `ollama.py` already carried this lesson; this client did not.
- **No setup-guide web search for a bare language.** The blank-project
  pre-seed asks for frameworks and routinely gets the language back too
  ("Python, Pygame"), spending a web fetch plus a summarisation call
  (~2.7k tokens) to learn `pip install`. Languages are skipped; frameworks
  are still searched.

### Compatibility

`language:` in KB frontmatter now accepts a comma-separated list. Registry
**v1.5.0** uses it to scope React/Vite docs to `"javascript, typescript"`.
Older agentchanti releases compare the field by exact string and will not
match a list, so **0.6.1 or newer is required to see those docs** — pin the
registry version on older clients.

## 0.5.1 — 2026-07-21

Fixes for a shared failure theme found by running 0.5.0 on a fresh
Python/pygame task: acceptance gates that no amount of correct work
could turn green.

### Fixed

- **Subproject prefix no longer breaks root-relative verify gates.**
  A gate like `python -m unittest discover -s game` was prefixed with
  `cd game && `, making its path argument resolve to `game/game/` —
  unpassable by correct code (the escalation model "satisfied" it by
  creating a duplicate nested test package). Commands that reference
  the subproject itself by path or module (`-s {sub}`, `{sub}/tests`,
  `python -m {sub}.main`) now run from the repo root as written.
- **`pip install --yes` is sanitized.** Planners hallucinate the
  apt/conda flag onto pip, which rejects it (exit 2). The flag is
  stripped from pip-install segments before the first run; apt/conda
  segments keep their legitimate `-y`.
- **Recovery gates accept a flag-variant success.** A failed CMD step's
  recovery gate re-runs the original command verbatim; when that
  command is malformed, the gate stayed red even after the loop ran the
  corrected command successfully (observed: pygame installed twice,
  run still failed). Recovery loops now accept a success of the same
  command differing only in flag tokens. CODE/TEST verify semantics
  are unchanged.

## 0.5.0 — 2026-07-20

A token-efficiency and reliability release, hardened through ten
consecutive benchmark runs on a real scaffold-and-build task. Best-case
cost dropped ~5× (13.9k tokens sent, zero recovery loops, tests passing
first try — parity with single-shot editors while keeping the full
test + build verification pipeline). Every failure class encountered is
now covered by a deterministic guard plus a regression test.

### Added

- **Prompt-cache accounting.** OpenAI cache hits are read from
  `usage.prompt_tokens_details.cached_tokens` and reported everywhere:
  the final log line shows gross vs cached vs full-price input
  (`sent=X [cached=Y (Z%), full-price=W]`), the live panel shows the
  cached share, cost estimates bill cached input at the discounted rate
  (override per model via `pricing.cached_input`), and the library's
  `TaskResult.token_usage` gains a `"cached"` field.
- **`agentchanti --version`** — reports the actually-installed
  distribution version via `importlib.metadata`.
- **Agent-loop preload + earlier nudge.** The loop's opening message
  pre-loads the step's existing target files (capped) so models stop
  burning turns on `read_file` round-trips; the read-only "act now"
  nudge fires after 2 idle turns instead of 3.
- **Adaptive inline-code budget.** Content-mode plans cap total inline
  code (~150 lines); beyond it, steps carry descriptions + `verify:`
  and are implemented against the real project state. Truncated plans
  whose parsed steps are structurally complete are salvaged instead of
  triggering a full re-plan.
- **Deterministic vitest bootstrap.** DOM test suites about to run
  without a vitest config get a jsdom-enabled `vitest.config.js` +
  setup file written from a fixed template (no LLM), with missing
  testing deps installed. Test-infra files (vitest/jest config + setup)
  are exempt from the fix loop's source-protection guard.
- **Unsolicited-test gating.** When the raw task doesn't ask for tests,
  the pipeline no longer auto-generates per-file coverage tests
  (plan-declared TEST steps still run).
- **Silent no-op CMD guard.** A command that reduces to
  cd/mkdir/parens while the plan declares concrete `produces:` files is
  failed at that step, so recovery runs where the problem is.
- **Repeated-text test-query rules.** Planner and tester prompts now
  require landmark-scoped Testing Library queries
  (`within(getByRole('banner'/'contentinfo'))` / `getAllBy*`) — brand
  text legitimately appears in header and footer, and singular queries
  were the most frequent self-inflicted test failure.

### Fixed

- File-creation `echo`-chain CMD steps (all observed Windows variants:
  spaced, compact `>`/`>>`, caret-escaped, parenthesized) are
  reclassified into CODE steps that write the file directly — cmd.exe
  chokes on `[`/`{` in echoed content.
- Multi-target `edit:` steps: the i-th bare `edit:` block now maps to
  the i-th target file (previously all blocks landed on the first
  target, fusing two files' content); full-file promotion accepts
  exactly one REPLACE block, never a merge.
- Edits targeting files that don't exist at plan time are converted to
  full-file writes (single complete REPLACE) or routed to the grounded
  path — no more FIND-matching against content the planner never saw.
- JSON syntax gates on inline patches, promotions, and the agent-tool
  `edit_file` (tsconfig JSONC exempt) — a trailing comma minimal-diffed
  into `package.json` previously broke every later npm invocation.
- Multi-line CMD steps joined with `&&` no longer fail on repeated
  `cd <dir>` segments (each plan line assumed the project root).
- `validate_plan` matches imports against glob `produces:` entries
  (`app/src/*`), so inline code importing scaffold-created files is no
  longer cleared as dangling.

## 0.4.0 — 2026-07-18

A verification-first release: steps now prove themselves against the
real project environment, regressions roll back automatically, and
Django/web tasks are checked by actually rendering pages rather than
trusting the model's claim. Also hardens the process against silent
native crashes.

### Added

- **Per-step verification gates.** A CODE/TEST step passes only when
  its plan-declared `verify:` command exits 0 — not at end-of-run.
  Failures feed back into the fix loop with the real command output.
- **Wave snapshots + monotonic rollback.** Each green wave is
  committed to a machine-managed git snapshot repo, and a later fix
  round that breaks a previously-passing gate is rolled back to the
  last green snapshot instead of being shipped.
- **Django ground-truth verification.** Template reachability and real
  page-render checks; task-pinned URLs and `Acceptance:` lines become
  executable acceptance probes.
- **Django lint gates** for the cross-file-defaults bug family:
  URL-name vs `app_name` namespace, `{% static %}` without
  `{% load static %}`, `@login_required` without `LOGIN_URL`, the
  `tests.py`/`tests` package shadow, and `{% url %}` names that
  resolve nowhere.
- **Web-page task grounding.** Rendered pages are the source of truth;
  task-quoted lines and `Acceptance:` lines become executable probes.
- **Intent-first planning** (`plan_mode: intent`): plans carry goals
  and gates while the agent loop authors the code.
- **Model escalation.** Failed agent-loop steps and recovery loops
  retry on a stronger model, with per-agent provider routing so
  escalation can cross providers.
- **Crash diagnostics for silent process deaths.** A heartbeat file
  plus a startup scavenger that correlates a stale heartbeat with the
  Windows Application event log and writes a post-mortem to
  `.agentchanti/crash.log`; `faulthandler` is armed to capture native
  stacks for the crashes it *can* catch.

### Changed

- SQLite embedding and vector stores now use **per-thread
  connections** (thread-local) instead of a single shared connection.
  A connection shared across threads is officially unsupported and
  could corrupt the interpreter heap — a Windows fast-fail
  (`0xc0000409`) seen as a silent mid-run exit.
- The planner now **recovers from reasoning-burn** (empty/truncated
  output at the token cap → reduced-effort retry) and **detects
  truncated plans**, re-planning for a complete plan instead of
  silently running a stub.

### Fixed

- Planner-emitted path normalization across every layer — doubled
  backslashes no longer poison verification.
- All multi-file content blocks are captured; phantom-path guard for
  inline edits.
- Package self-imports (`from . import x`) are no longer flagged as
  broken imports.
- Subproject venv resolution and cwd-aware verify; Django app-context
  imports are treated as inconclusive, not load failures.
- The config `models:` section no longer silently drops
  `escalation` / `intent` / `analyser` overrides.
- A false monotonic-gate regression that could roll back working code
  (a subproject gate recorded in a form that was never executed).

## 0.1.1 — 2026-04-19

### Fixed

- PyPI project metadata now points at the correct repository. The
  `Homepage`, `Repository`, and `Issues` URLs were shipped with a
  typo (`udaykanth` missing the trailing `r`) in 0.1.0 and all
  404'd. (#19, #20)
- `SECURITY.md` advisory link is reachable again. Same typo as
  above — private vulnerability reporting was silently broken on
  0.1.0. (#19)

### Removed

- Stale "package will be on PyPI once the first tagged release is
  cut" note in the README installation section.
- Reference to the deleted `setup.py` file in `SECURITY.md`.

## 0.1.0 — 2026-04-19

Initial public release on PyPI.

### Added

- `agentchanti` CLI and Python library for multi-agent AI coding
  tasks (Planner → Coder → Reviewer → Tester pipeline).
- Built-in RAG: tree-sitter code graph across 11 languages, local
  SQLite vector store, global knowledge base, error dictionary.
- Support for local LLMs (Ollama, LM Studio) and cloud providers
  (OpenAI, Gemini, Anthropic).
- Structured `PlanStep` format, KB-first command execution, plan-
  aware context injection, step caching, checkpoint/resume.
- Plugin system (`StepPlugin`) for custom pipeline steps.
- GitHub Actions CI (test matrix on ubuntu + windows × py3.10-3.12,
  ruff lint) and release workflow (PyPI trusted publishing via
  OIDC on tag push).
