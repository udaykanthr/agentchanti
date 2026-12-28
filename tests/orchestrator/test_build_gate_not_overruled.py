"""A style repair that breaks the build must not survive a green unit suite.

Measured 2026-12-28, benchmark react-todo on glm-5.3. The smoke test's
`npm run build` passed at 11:49:10. The style-coupling repair then edited
`src/index.css`, leaving an orphaned block after a closing brace; its own
check (`style_coupling`) passed and `vite build` died on the minifier
(`Invalid token in pseudo element`). Three things lined up:

1. `--keep-gates` held only gates naming a stylesheet or the markup, and a
   build gate names neither, so the repair exited green.
2. `_green_suites_contradicting` let `vitest` — which never builds or
   minifies — overrule the red build gates, so nothing rolled back.
3. Even rolled back, the smoke stage fails unconditionally, the rule for a
   LAUNCH fix; but this stage's only edit was the advisory style repair.

The wave-7 snapshot before the repair passed all four external probes, the
shipped contract and its own 7 tests. The run failed.
"""
import inspect
import json
import os
import types

import pytest

from agentchanti.orchestrator import cli, smoke_test
from agentchanti.orchestrator.cli import _green_suites_contradicting, _is_build_gate
from agentchanti.orchestrator.wave_snapshots import get_gate_ledger

# The run's own gates, verbatim.
BUILD_GATE = "npx vite build --config vite.config.js --outDir dist || exit /b 1"
BUILD_AND_CHECK = ("npm run build --silent && node -e \"const fs=require('fs');"
                   "const f=fs.readFileSync('dist/index.html','utf8');"
                   "if(!f.match(/assets\\/.*\\.js/))process.exit(1)\"")
SUITE = "npm test --silent"
VITEST_REAL = "Test Files  1 passed (1)\n      Tests  7 passed (7)\n"


@pytest.fixture(autouse=True)
def _clean_ledger():
    get_gate_ledger().reset()
    yield
    get_gate_ledger().reset()


def _seed(cmd, label, output):
    led = get_gate_ledger()
    led.record(cmd, label)
    led._last_output[cmd] = output


# ── 2. a suite cannot overrule a build ───────────────────────────────────

@pytest.mark.parametrize("cmd", [
    BUILD_GATE, BUILD_AND_CHECK, "npm run build", "cd web && pnpm build",
    "npm --prefix frontend run build", "next build", "npx tsc --noEmit",
    "cargo build --release", "go build ./...", "mvn -q package",
    "./gradlew assemble",
])
def test_build_gates_are_recognised(cmd):
    assert _is_build_gate(cmd)


@pytest.mark.parametrize("cmd", [
    "npm test", "npx vitest run", "python -m unittest -v",
    "node -e \"require('./src/todoStore.js')\"", "go test ./...",
    "cargo test",
])
def test_non_build_gates_are_not(cmd):
    assert not _is_build_gate(cmd)


def test_the_measured_case_is_not_a_conflict():
    _seed(SUITE, "5.1", VITEST_REAL)
    _seed(BUILD_GATE, "1.2", "ok")
    _seed(BUILD_AND_CHECK, "4.1", "ok")
    assert _green_suites_contradicting([
        (BUILD_GATE, "1.2", "Invalid token in pseudo element"),
        (BUILD_AND_CHECK, "4.1", "Build failed"),
    ]) == []


def test_one_build_among_the_red_gates_is_enough():
    """Rolling back is all-or-nothing; a red build decides it."""
    inline = "node -e \"require('./src/x.js')\""
    _seed(SUITE, "5.1", VITEST_REAL)
    _seed(BUILD_GATE, "1.2", "ok")
    _seed(inline, "2.1", "ok")
    assert _green_suites_contradicting([
        (BUILD_GATE, "1.2", "x"), (inline, "2.1", "y")]) == []


def test_a_suite_still_overrules_a_non_build_gate():
    """The authority rule itself is unchanged for what a suite can see."""
    inline = "node -e \"require('./src/x.js')\""
    _seed(SUITE, "5.1", VITEST_REAL)
    _seed(inline, "2.1", "ok")
    assert _green_suites_contradicting([(inline, "2.1", "y")]) == [(SUITE, "5.1")]


# ── 1. the style repair is held to the build that just passed ────────────

def _drive_style_repair(monkeypatch, tmp_path, build_cmd):
    monkeypatch.chdir(tmp_path)
    drift = types.SimpleNamespace(broken=True, unstyled={"x": ["src/A.jsx"]},
                                  describe=lambda: "x has no rule")
    import agentchanti.orchestrator.style_coupling as sc
    import agentchanti.orchestrator.agent_loop as al
    monkeypatch.setattr(sc, "find_style_drift", lambda _d: drift)
    monkeypatch.setattr(al, "agent_loop_enabled", lambda *_a: True)
    monkeypatch.setattr(al, "build_step_tools", lambda *a, **k: object())
    seen = {}

    def fake_loop(*_a, **kw):
        seen["verify_cmd"] = kw["verify_cmd"]
        return True, "ok"

    monkeypatch.setattr(al, "run_recovery_loop", fake_loop)
    monkeypatch.setattr(smoke_test, "_held_gates", lambda *_a: [])
    smoke_test._REPAIRS_APPLIED.clear()
    smoke_test._verify_style_coupling(
        None, None, types.SimpleNamespace(llm_client=object()), None, "t",
        "javascript", None, ".", build_cmd=build_cmd)
    return seen


def test_the_repair_must_keep_the_build_green(monkeypatch, tmp_path):
    seen = _drive_style_repair(monkeypatch, tmp_path, "npm run build")
    assert "--keep-gates" in seen["verify_cmd"]
    with open(smoke_test.HELD_GATES_PATH, encoding="utf-8") as fh:
        held = json.load(fh)
    assert {"cmd": "npm run build", "step": "smoke-test build"} in held


def test_the_js_build_check_passes_its_command_on(monkeypatch):
    """Wired: the build check must hand the command it just ran over."""
    src = inspect.getsource(smoke_test._run_js_build_verification)
    assert "build_cmd=" in src


# ── 3. an advisory-only smoke stage is checked as advisory ───────────────

def test_style_repair_alone_is_advisory(monkeypatch, tmp_path):
    _drive_style_repair(monkeypatch, tmp_path, "npm run build")
    assert smoke_test.smoke_repairs_were_advisory()


def test_a_launch_or_build_fix_is_not_advisory():
    for kinds in ({"launch"}, {"build"}, {"style", "launch"},
                  {"style", "build"}, set()):
        smoke_test._REPAIRS_APPLIED.clear()
        smoke_test._REPAIRS_APPLIED.update(kinds)
        assert not smoke_test.smoke_repairs_were_advisory(), kinds


def test_each_run_starts_with_a_clean_record():
    smoke_test._REPAIRS_APPLIED.update({"style"})
    cfg = types.SimpleNamespace(SMOKE_TEST_ENABLED=False)
    smoke_test.run_smoke_verification(None, None, None, None, "t", None, cfg)
    assert not smoke_test.smoke_repairs_were_advisory()


def test_cli_routes_an_advisory_smoke_stage_through_the_advisory_check():
    src = inspect.getsource(cli._main_impl)
    i = src.index("smoke_repairs_were_advisory()")
    branch = src[i:i + 600]
    assert "_check_advisory_stage(" in branch
    assert "_enforce_monotonic_gates(" in branch       # the other arm kept
