r"""The smoke test's style repair must keep the plan's green gates green.

Measured 2026-11-21, "make the home page aesthetic as production grade
with header, herobanner, large footer". Every step verified; step 1.2's
gate asserted text in `src/styles.css`:

    .match(s,/@media[^{]*48rem[^{]*\{[^}]*\.home-page\s+\.home-main\s*\{
             [^}]*grid-template-columns/)

The smoke test then found six rendered classes with no rule at all
(home-hero, home-cta, eyebrow, ...). Its repair added them — correctly —
and also removed the `.home-main` grid rule, which was dead: `<main
className="home-main">` wraps one `.home-layout`, the real grid. The
repair exited green against the style check alone; one stage later the
monotonic check found gate 1.2 red, reported GATE CONFLICT, and failed a
run whose ghost said `failed-but-clean` and whose contract passed.

The fixture below is the incident's markup and the structure of both
stylesheets, trimmed to the rules that decide the outcome.
"""

import json
import sys

import pytest

from agentchanti.orchestrator import smoke_test
from agentchanti.orchestrator.style_coupling import main as style_main
from agentchanti.orchestrator.wave_snapshots import get_gate_ledger

HOME_JSX = """import { Link } from 'react-router-dom';
export default function HomePage() {
  return (
    <div className="page home-page">
      <header className="home-header"><p className="home-brand">Demo</p></header>
      <main className="home-main">
        <div className="page-grid home-layout">
          <section className="home-hero home-intro">
            <p className="eyebrow">Interactive demo</p>
            <Link to="/login" className="button home-cta">Log in</Link>
          </section>
          <section className="panel demo-preview"><h2>Preview</h2></section>
        </div>
      </main>
      <footer className="home-footer">
        <p className="home-demo-note">Frontend-only demo.</p>
      </footer>
    </div>
  );
}
"""

BASE = """.page { margin: 0 auto; }
.page-grid { display: grid; gap: 1rem; }
.panel { padding: 1rem; }
.button { padding: 0.5rem 1rem; }
.home-page .home-header { display: flex; flex-wrap: wrap; }
.home-page .home-brand { font-weight: 700; }
.home-page :focus-visible { outline: 3px solid #2450d4; }
.home-page .home-footer { padding: 2rem; }
"""

# What step 1.2 wrote: the gate holds, six classes have no rule.
STEP_1_2 = BASE + """
@media (min-width: 48rem) {
  .home-page .home-main {
    grid-template-columns: minmax(0, 5fr) minmax(0, 4fr);
  }
  .home-page .home-layout {
    grid-template-columns: minmax(0, 5fr) minmax(0, 4fr);
  }
}
"""

MISSING = """
.home-page .home-hero { padding-block: 2rem; }
.home-page .home-intro > p:not(.eyebrow) { max-inline-size: 45ch; }
.home-page .eyebrow { text-transform: uppercase; }
.home-page .home-cta { border-radius: 0.625rem; }
.home-page .demo-preview dl { margin-block: 1rem 0; }
.home-page .home-demo-note { flex-basis: 100%; }
"""

# What the repair wrote: the six rules added, and `.home-main` given card
# styling at the top level in place of its dead grid rule.
REPAIR_AS_MEASURED = BASE + MISSING + """
.home-page .home-main { padding: 2rem; border-radius: 1rem; }
@media (min-width: 48rem) {
  .home-page .home-layout {
    grid-template-columns: minmax(0, 5fr) minmax(0, 4fr);
  }
}
"""

# The repair the gate allows: the same additions, nothing removed.
REPAIR_ADDITIVE = STEP_1_2 + MISSING

GATE_1_2 = (
    "node -e \"const s=require('node:fs').readFileSync('src/styles.css',"
    "'utf8');require('node:assert/strict').match(s,/\\.home-page[^{,}]*"
    ":focus-visible\\s*\\{/);require('node:assert/strict').match(s,"
    "/@media[^{]*48rem[^{]*\\{[^}]*\\.home-page\\s+\\.home-main\\s*\\{"
    "[^}]*grid-template-columns/)\"")
# A Python twin of the same assertion, so the tests do not need Node.
GATE_1_2_PY = (
    f'"{sys.executable}" -c "import re,sys; s=open(\'src/styles.css\').read(); '
    "sys.exit(0 if re.search(r'@media[^{]*48rem[^{]*\\{[^}]*\\.home-page"
    "\\s+\\.home-main\\s*\\{[^}]*grid-template-columns', s) else 1)\"")
GATE_MARKUP = (
    f'"{sys.executable}" -c "s=open(\'src/pages/HomePage.jsx\').read(); '
    "assert 'home-main' in s\"")
GATE_UNRELATED = f'"{sys.executable}" -c "import json; json.load(open(\'package.json\'))"'
GATE_ALREADY_RED = (
    f'"{sys.executable}" -c "assert \'nope\' in open(\'src/styles.css\').read()"')


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "package.json").write_text(json.dumps(
        {"dependencies": {"react": "^19", "react-router-dom": "^7"}}))
    (tmp_path / "src" / "pages").mkdir(parents=True)
    (tmp_path / "src" / "main.jsx").write_text(
        "import './styles.css';\nimport HomePage from './pages/HomePage.jsx';\n")
    (tmp_path / "src" / "pages" / "HomePage.jsx").write_text(HOME_JSX)
    (tmp_path / "src" / "styles.css").write_text(STEP_1_2)
    ledger = get_gate_ledger()
    ledger.reset()
    yield tmp_path
    ledger.reset()


def _css(root, text):
    (root / "src" / "styles.css").write_text(text)


class _Exec:
    """Executor stand-in for gate selection: runs the real command."""

    def run_command(self, cmd, timeout=120, **_kw):
        from agentchanti.executor import Executor
        return Executor().run_command(cmd, timeout=timeout)


# ── the fixture reproduces the incident ──────────────────────────────

def test_the_step_output_leaves_six_classes_unstyled(project):
    from agentchanti.orchestrator.style_coupling import find_style_drift
    drift = find_style_drift(".")
    assert drift is not None and drift.broken
    assert set(drift.unstyled) == {"home-hero", "home-intro", "eyebrow",
                                   "home-cta", "demo-preview",
                                   "home-demo-note"}


# ── which gates the repair is held to ────────────────────────────────

def test_the_stylesheet_gate_is_held(project):
    from agentchanti.orchestrator.style_coupling import find_style_drift
    ledger = get_gate_ledger()
    ledger.record(GATE_1_2_PY, "1.2")
    ledger.record(GATE_MARKUP, "1.1")
    ledger.record(GATE_UNRELATED, "0.1")
    ledger.record(GATE_ALREADY_RED, "0.2")
    ledger.record("npm test --silent", "2.2")
    held = smoke_test._held_gates(_Exec(), find_style_drift("."))
    steps = sorted(h["step"] for h in held)
    # names styles.css / the drift's markup file, and is green now
    assert steps == ["1.1", "1.2"]


def test_the_incident_gate_text_is_recognised_as_a_stylesheet_gate():
    assert smoke_test._STYLE_FILE_RE.search(GATE_1_2)


# ── the exit condition ───────────────────────────────────────────────

def _held_file(root, gates):
    path = root / "held.json"
    path.write_text(json.dumps([{"cmd": c, "step": s} for c, s in gates]))
    return str(path)


def test_the_measured_repair_no_longer_exits_green(project, capsys):
    held = _held_file(project, [(GATE_1_2_PY, "1.2")])
    _css(project, REPAIR_AS_MEASURED)
    # Without the held gates this repair passes — which is the defect.
    assert style_main(["."]) == 0
    assert style_main([".", "--keep-gates", held]) == 1
    out = capsys.readouterr().out
    assert "step 1.2" in out and "do not remove existing rules" in out


def test_an_additive_repair_exits_green(project):
    held = _held_file(project, [(GATE_1_2_PY, "1.2")])
    _css(project, REPAIR_ADDITIVE)
    assert style_main([".", "--keep-gates", held]) == 0


def test_held_gates_do_not_excuse_the_drift(project):
    held = _held_file(project, [(GATE_1_2_PY, "1.2")])
    assert style_main([".", "--keep-gates", held]) == 1   # still unstyled


def test_a_missing_or_corrupt_held_file_changes_nothing(project):
    _css(project, REPAIR_AS_MEASURED)
    assert style_main([".", "--keep-gates", str(project / "nope.json")]) == 0
    (project / "bad.json").write_text("{not json")
    assert style_main([".", "--keep-gates", str(project / "bad.json")]) == 0


# ── the wiring: the repair loop is actually handed the held gates ─────

def test_the_repair_loop_is_held_to_the_plan_gate(project, monkeypatch):
    """Goes through `_verify_style_coupling`, because the defect was in
    what the loop was given, not in any function the loop calls."""
    get_gate_ledger().record(GATE_1_2_PY, "1.2")
    seen = {}

    def fake_loop(llm, tools, *, verify_cmd=None, **kw):
        seen["verify_cmd"] = verify_cmd
        _css(project, REPAIR_AS_MEASURED)          # the model's repair
        from agentchanti.executor import Executor
        ok, out = Executor().run_command(verify_cmd)
        return ok, out

    from agentchanti.orchestrator import agent_loop
    monkeypatch.setattr(agent_loop, "run_recovery_loop", fake_loop)
    monkeypatch.setattr(agent_loop, "agent_loop_enabled", lambda *a: True)
    monkeypatch.setattr(agent_loop, "build_step_tools", lambda *a, **k: None)

    class Coder:
        llm_client = object()

    class Cfg:
        AGENT_LOOP_MAX_TURNS = 8

    smoke_test._verify_style_coupling(
        None, _Exec(), Coder(), None, "task", "javascript", Cfg(), ".")
    assert "--keep-gates" in seen["verify_cmd"]
    held = json.loads(open(smoke_test.HELD_GATES_PATH).read())
    assert [h["step"] for h in held] == ["1.2"]
    # the measured repair fails the exit condition it was given
    from agentchanti.executor import Executor
    ok, out = Executor().run_command(seen["verify_cmd"])
    assert not ok and "step 1.2" in out


def test_no_held_gates_leaves_the_command_unchanged(project, monkeypatch):
    seen = {}

    def fake_loop(llm, tools, *, verify_cmd=None, **kw):
        seen["verify_cmd"] = verify_cmd
        return True, ""

    from agentchanti.orchestrator import agent_loop
    monkeypatch.setattr(agent_loop, "run_recovery_loop", fake_loop)
    monkeypatch.setattr(agent_loop, "agent_loop_enabled", lambda *a: True)
    monkeypatch.setattr(agent_loop, "build_step_tools", lambda *a, **k: None)

    class Coder:
        llm_client = object()

    class Cfg:
        AGENT_LOOP_MAX_TURNS = 8

    smoke_test._verify_style_coupling(
        None, _Exec(), Coder(), None, "task", "javascript", Cfg(), ".")
    assert seen["verify_cmd"] == \
        "python -m agentchanti.orchestrator.style_coupling ."
