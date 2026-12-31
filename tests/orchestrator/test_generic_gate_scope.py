"""Three rules that name no framework, from one run on 2026-12-29.

A gate needed two directories at once, so the agent deformed the project to
satisfy it; every check the run made was scoped, so nothing saw the damage;
and an "unused export" that broke nothing was repaired with a model call.

The projects here are plain packages on purpose: a rule that needed the
framework it was found on would not be the rule this file is about.
"""
import os
from unittest.mock import MagicMock

import pytest

from agentchanti.agent_tools import AgentTools
from agentchanti.executor import Executor
from agentchanti.llm.chat_types import ChatResponse, ToolCall
from agentchanti.orchestrator import gate_integrity
from agentchanti.orchestrator.dependency_check import (
    DependencySnapshot, build_snapshot, run_dependency_check)
from agentchanti.orchestrator.gate_directory import (
    failures_are_foreign, gate_directory_variants, suite_beside_its_script,
    widened_suite)
from agentchanti.orchestrator.pipeline import run_bulk_test_execution_and_fix
from agentchanti.orchestrator.plan_step import PlanStep

# Outer and inner folder share a name, as in the incident: the module
# resolves only from inside `site`, the file only from the root.
GATE = ('python -c "import site_app.conf; '
        "s=open('site_app/ui/main.css').read(); assert '@media' in s\"")


def put(root, files):
    for name, body in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gate_integrity, "_repairs", {})
    gate_integrity.reset_gate_verdicts()
    put(tmp_path, {"site_app/site_app/conf.py": "X = 1\n"})
    return tmp_path


# ── The directory a gate was written for ──────────────────────────────

def test_a_gate_needing_two_directories_is_reread_not_worked_around(project):
    ex = Executor()
    css = "site_app/ui/main.css"
    put(project, {css: "body{}"})
    ok, out = ex.run_command(GATE)
    assert not ok
    [(why, variant)] = gate_directory_variants(GATE, out, [css], [css])
    assert why == "run-from-site_app"
    assert variant.startswith("cd site_app && ")
    assert "'ui/main.css'" in variant and "site_app.conf" in variant
    # Still a measurement: red over the wrong stylesheet, green over the right.
    assert not ex.run_command(variant)[0]
    put(project, {css: "@media print {}"})
    assert ex.run_command(variant)[0]


def test_the_loop_finishes_on_the_first_correct_edit(project):
    css = "site_app/ui/main.css"
    llm = MagicMock()
    llm.chat.side_effect = [ChatResponse(tool_calls=[ToolCall(
        name="write_file", id="w",
        arguments={"path": css, "content": "@media print {}"})],
        stop_reason="tool_calls")]
    from agentchanti.orchestrator.agent_loop import run_agent_loop
    ok, _ = run_agent_loop(
        llm, AgentTools(project_root=str(project), executor=Executor()),
        "style the page", "task", verify_cmd=GATE, required_files={css})
    assert ok and llm.chat.call_count == 1
    assert not (project / "site_app/__init__.py").exists()
    # Later stages re-run gates; they must get the form that works.
    assert gate_integrity.effective_gate(GATE).startswith("cd site_app && ")


def test_node_package_installed_beside_its_own_manifest(tmp_path):
    put(tmp_path, {"backend/node_modules/jsonwebtoken/index.js": "",
                   "backend/auth.js": ""})
    got = gate_directory_variants(
        "node -e \"require('jsonwebtoken'); require('./backend/auth.js')\"",
        "Error: Cannot find module 'jsonwebtoken'\nRequire stack:",
        ["backend/auth.js"], root=str(tmp_path))
    assert got == [("run-from-backend",
                    "cd backend && node -e \"require('jsonwebtoken'); "
                    "require('./auth.js')\"")]


def test_a_script_the_interpreter_could_not_open(tmp_path):
    put(tmp_path, {"web/tool.py": "", "web/a.py": ""})
    root = str(tmp_path)
    out = (f"python: can't open file {os.path.join(root, 'tool.py')!r}: "
           "[Errno 2] No such file or directory")
    assert gate_directory_variants("python tool.py check", out, ["web/a.py"],
                                   root=root) == [
        ("run-from-web", "cd web && python tool.py check")]


@pytest.mark.parametrize("cmd, out, planned", [
    # A suite passes in a subdirectory by running fewer tests.
    ("python -m pytest -q", "No module named 'conf'", ()),
    ("npm test", "Cannot find module 'conf'", ()),
    ("python tool.py test", "No module named 'conf'", ()),
    # It already chose its directory.
    ("cd web && python -c \"import conf\"", "No module named 'conf'", ()),
    # Work not done yet, whatever a neighbour happens to be called.
    ("python -c \"import conf\"", "No module named 'conf'", ("conf.py",)),
    # The code is wrong, not the directory.
    ("python -c \"import conf\"", "AssertionError", ()),
    ("python -c \"import nope\"", "No module named 'nope'", ()),
])
def test_no_other_reading_without_proof(tmp_path, cmd, out, planned):
    put(tmp_path, {"web/conf.py": "", "web/conf.js": ""})
    assert gate_directory_variants(cmd, out, ["web/conf.py"], planned,
                                   str(tmp_path)) == []


# ── The whole suite, not the part the plan named ──────────────────────

@pytest.mark.parametrize("declared, base, cwd, want", [
    ("python -m pytest tests/test_a.py -q", "python -m pytest", None,
     ("python -m pytest -q", None)),
    ("python -m pytest -q -k login", "python -m pytest", None,
     ("python -m pytest -q", None)),
    ("pytest -q test_a.py", "python -m pytest", None, ("pytest", None)),
    ("npx vitest run src/a.test.js", "npx vitest run", "web",
     ("npx vitest run", "web")),
    ("go test ./store", "go test ./...", None, ("go test ./...", None)),
    ("python app\\manage.py test core --noinput", "python manage.py test",
     None, ("python manage.py test --noinput", "app")),
    # The interpreter's path was written for the folder the command left.
    ("app/venv/bin/python app/manage.py test core", "python manage.py test",
     None, (os.path.join("venv", "bin", "python") + " manage.py test", "app")),
    ("venv/bin/python app/manage.py test core", "python manage.py test", None,
     (os.path.join("..", "venv", "bin", "python") + " manage.py test", "app")),
    ("$VENV/bin/python app/manage.py test core", "python manage.py test",
     None, ("$VENV/bin/python manage.py test", "app")),
    ("cd app && python manage.py test core", "python manage.py test", None,
     ("python manage.py test", "app")),
    # Names no tests, but looks for them in the wrong folder.
    ("python app\\manage.py test --noinput", "python manage.py test", None,
     ("python manage.py test --noinput", "app")),
    # Already the whole suite.
    ("python ./manage.py test", "python manage.py test", None, None),
    ("cd app && python manage.py test", "python manage.py test", None, None),
    ("python -m pytest -q", "python -m pytest", None, None),
    ("go test ./...", "go test ./...", None, None),
    # Another runner resolves imports differently.
    ("python -m unittest discover -s src", "python -m pytest", None, None),
    ("npm test", "npx vitest run", None, None),
    ("python -m pytest a.py && echo ok", "python -m pytest", None, None),
])
def test_widening(declared, base, cwd, want):
    got = widened_suite(declared, base, cwd)
    assert (tuple(got) if got else None) == want


CLASH = "RuntimeError: setup_test_environment() was already called and"


@pytest.mark.parametrize("cmd, out, want", [
    ("venv/bin/python app/manage.py test --noinput", CLASH,
     f"cd app && {os.path.join('..', 'venv', 'bin', 'python')} "
     "manage.py test --noinput"),
    # A test the project already had may be the one failing.
    ("python app/manage.py test", "FAILED (failures=1)", None),
    ("python manage.py test", CLASH, None),
    ("node app/run.py test", CLASH, None),
    ("python app/manage.py test && echo ok", CLASH, None),
])
def test_a_suite_moves_to_its_script_only_for_a_setup_clash(cmd, out, want):
    got = suite_beside_its_script(cmd, out)
    assert [v for _why, v in got] == ([want] if want else [])


def _bulk(project, monkeypatch, files, gate, recovered=False):
    put(project, files)
    calls = []

    def recovery(*a, **kw):
        calls.append(kw)
        return recovered, "x"
    monkeypatch.setattr(
        "agentchanti.orchestrator.agent_loop.run_recovery_loop", recovery)
    monkeypatch.setattr(
        "agentchanti.orchestrator.agent_loop.agent_loop_enabled",
        lambda *a: True)
    memory = MagicMock(_scaffolded_subproject=None)
    memory.all_files.return_value = {"pkg/test_new.py": files["pkg/test_new.py"]}
    step = PlanStep(id="1", description="t", step_type="TEST")
    step.target_files, step.verify_cmd = ["pkg/test_new.py"], gate
    ok, _ = run_bulk_test_execution_and_fix(
        memory=memory, executor=Executor(), coder=MagicMock(),
        display=MagicMock(), language="python", task="t",
        cfg=MagicMock(AGENT_LOOP_MAX_TURNS=2), all_plan_steps=[step])
    return ok, calls


SCOPED = "python -m pytest -q pkg/test_new.py::test_ok"


def test_a_scoped_pass_does_not_hide_a_broken_suite(project, monkeypatch):
    ok, calls = _bulk(project, monkeypatch, {"pkg/test_new.py": (
        "def test_ok(): pass\ndef test_bad(): assert 0\n")},
        SCOPED, recovered=True)
    assert ok and len(calls) == 1
    assert calls[0]["verify_cmd"] == "python -m pytest"
    assert "test_bad" in calls[0]["error_info"]


@pytest.mark.parametrize("extra", [
    {},                                                     # all green
    {"test_old.py": "def test_old(): assert 0\n"},          # not this run's
])
def test_the_scoped_verdict_stands(project, monkeypatch, extra):
    ok, calls = _bulk(project, monkeypatch, {
        "pkg/test_new.py": "def test_ok(): pass\n", **extra}, SCOPED)
    assert ok and calls == []


def test_a_suite_command_that_never_started_convicts_nothing(
        project, monkeypatch):
    from agentchanti.orchestrator import gate_directory
    monkeypatch.setattr(
        gate_directory, "widened_suite", lambda *a: gate_directory.WidenedSuite(
            "python no_such_runner.py", None))
    ok, calls = _bulk(project, monkeypatch, {
        "pkg/test_new.py": "def test_ok(): pass\n"}, SCOPED)
    assert ok and calls == []


def test_a_failure_of_ours_is_not_excused_by_an_older_one(tmp_path):
    put(tmp_path, {"test_old.py": "", "pkg/test_new.py": ""})
    own = [str(tmp_path / "pkg/test_new.py")]
    old = "FAILED test_old.py::test_old - assert 0\n"
    new = "FAILED pkg/test_new.py::test_bad - assert 0\n"
    assert failures_are_foreign(old, own, str(tmp_path))
    assert not failures_are_foreign(old + new, own, str(tmp_path))
    # unittest names modules, and its totals line names nothing.
    assert failures_are_foreign(
        "ERROR: test_old (test_old.T.test_old)\nFAILED (errors=1)",
        own, str(tmp_path))


# ── An unused export breaks nothing ───────────────────────────────────

def _depcheck(files, new, steps=None):
    llm = MagicMock()
    llm.generate_response.return_value = ""
    memory = MagicMock(watcher_created_files=set())
    memory.all_files.return_value = files
    ex = MagicMock()
    ex.parse_code_blocks.return_value = {}
    ex.parse_code_blocks_fuzzy.return_value = {}
    run_dependency_check(0, "step", [new], DependencySnapshot(),
                         build_snapshot(files), memory, llm, ex, MagicMock(),
                         None, all_plan_steps=steps)
    return llm.generate_response


def test_an_unused_export_costs_no_model_call():
    assert not _depcheck({"app/tests.py": "class PageTests: pass\n",
                          "app/views.py": "def home(): pass\n"},
                         "app/tests.py").called


def test_a_consumer_the_plan_named_is_still_wired():
    step = PlanStep(id="1", description="d", step_type="CODE")
    step.target_files, step.imported_by = ["src/Nav.js"], ["src/App.js"]
    step.status = "completed"
    call = _depcheck({"src/Nav.js": "export function Nav() {}\n",
                      "src/App.js": "export function App() {}\n"},
                     "src/Nav.js", [step])
    assert call.called and "src/App.js" in call.call_args[0][0]


def test_a_broken_import_is_still_repaired_without_the_orphan():
    call = _depcheck({"src/Nav.js": "import x from './gone';\n"
                                    "export function Nav() {}\n",
                      "src/App.js": "export function App() {}\n"},
                     "src/Nav.js")
    assert call.called
    assert "gone" in call.call_args[0][0]
    assert "ORPHANED" not in call.call_args[0][0]


# ── No tests then, no tests now ───────────────────────────────────────

# Copied from the run: the ticks and counts belong to the build.
EMPTY = """
> vite build

vite v8.4.6 building client environment for production...
transforming...
\u2713 20 modules transformed.
dist/index.html                   0.49 kB \u2502 gzip:  0.32 kB
dist/assets/index-BUKvEFiA.js   221.01 kB \u2502 gzip: 69.02 kB

\u2713 built in 80ms

> ab_react-todo@0.0.0 test
> vitest run src/TodoApp.test.jsx


 RUN  v5.1.2 C:/Temp/ab_react-todo

No test files found, exiting with code 1

filter: src/TodoApp.test.jsx
include: **/*.{test,spec}.?(c|m)[jt]s?(x)
exclude:  **/node_modules/**, **/.git/**"""
RAN = " Test Files  1 passed (1)\n      Tests  3 passed (3)"
BROKEN = " FAIL  src/a.test.jsx > adds\n Tests  1 failed (1)"


@pytest.mark.parametrize("passes, failure, regressed", [
    ([EMPTY], EMPTY, False),            # the incident
    ([EMPTY], "error during build", True),
    ([EMPTY], BROKEN, True),
    ([EMPTY, RAN], EMPTY, True),        # the tests were deleted
    ([RAN], EMPTY, True),
    ([], EMPTY, True),                  # nothing known about the pass
    # Go says this of every package without tests, beside a real failure.
    (["?  x/cmd [no test files]"],
     "?  x/cmd [no test files]\n--- FAIL: TestAdd\nFAIL  x/store", True),
])
def test_an_empty_suite_is_a_regression_only_if_it_once_ran(
        passes, failure, regressed):
    from agentchanti.orchestrator.wave_snapshots import GateLedger
    ledger, ex = GateLedger(), MagicMock()
    ledger.record("npm run build && npm test", "3.1")
    for out in passes:
        ex.last_exit_code, ex.run_command.return_value = 0, (True, out)
        assert ledger.recheck(ex) == []
    ex.last_exit_code, ex.run_command.return_value = 1, (False, failure)
    assert bool(ledger.recheck(ex)) is regressed
