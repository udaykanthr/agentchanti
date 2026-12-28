"""A contract shipped with agentchanti is not a model-written contract.

The built-in contracts carry the seed header too, and the header was all
`_was_seeded` read — so the demotion written for contracts a model drafted
blind ("it cannot convict the code when it fails") was applied to one
written and run by people. Measured 2026-10-18, benchmark `react-todo` on
glm-5.3: the shipped JS contract correctly failed a project with no
`src/todoStore.js`, no `src/TodoApp.jsx` and no build or test script, the
banner said it "was written by a model in this run", and the run exited 0.
"""
import inspect
import os

from agentchanti.orchestrator import cli
from agentchanti.orchestrator.acceptance_seed import (
    SEED_BASENAME, SEED_BASENAME_JS, _header, _seed_js_builtin,
    is_builtin_contract,
)
from agentchanti.orchestrator.evidence import (
    BUILTIN_CONTRACT_FAILED_MARKER, _digest, run_pre_existing_tests,
    seeded_contract_was_the_only_witness,
)

# The shape a failing `node acceptance.contract.test.mjs` prints: an
# assertion thrown out of the script, ending on Node's version banner —
# which is exactly the `} |  | Node.js v22.18.0` tail the incident logged.
NODE_ASSERT_FAILURE = """\
node:internal/process/esm_loader:40
      internalBinding('errors').triggerUncaughtException(
AssertionError [ERR_ASSERTION]: package.json declares no `build` script
    at file:///w/acceptance.contract.test.mjs:41:3 {
  generatedMessage: false,
  code: 'ERR_ASSERTION'
}

Node.js v22.18.0
"""

PY_BODY = ("\nimport unittest\n\nclass T(unittest.TestCase):\n"
           "    def test_x(self):\n        self.assertEqual(1, 2)\n")


class _FailingExec:
    def __init__(self, out=NODE_ASSERT_FAILURE):
        self.out = out
        self.cmds = []

    def run_command(self, cmd, timeout=None, **kw):
        self.cmds.append(cmd)
        return False, self.out


def _install_builtin(root):
    path = os.path.join(str(root), SEED_BASENAME_JS)
    assert _seed_js_builtin("a react todo app", path) == path
    return {SEED_BASENAME_JS: _digest(path)}


def _model_seed(root):
    path = os.path.join(str(root), SEED_BASENAME)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(_header("a game", PY_BODY) + PY_BODY)
    return {SEED_BASENAME: _digest(path)}


# ── recognition ──────────────────────────────────────────────────────────

def test_the_installed_shipped_contract_is_recognised(tmp_path):
    _install_builtin(tmp_path)
    assert is_builtin_contract(os.path.join(str(tmp_path), SEED_BASENAME_JS))


def test_a_model_written_contract_is_not(tmp_path):
    _model_seed(tmp_path)
    assert not is_builtin_contract(os.path.join(str(tmp_path), SEED_BASENAME))


def test_an_edited_shipped_contract_is_not(tmp_path):
    """A repair or an edit makes it model-touched; it loses the standing."""
    _install_builtin(tmp_path)
    path = os.path.join(str(tmp_path), SEED_BASENAME_JS)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("// relaxed\n")
    assert not is_builtin_contract(path)


def test_a_headerless_copy_is_not(tmp_path):
    """The shipped bytes alone, with no seed header, are a user's file."""
    from agentchanti.orchestrator.acceptance_seed import BUILTIN_JS_CONTRACT
    path = os.path.join(str(tmp_path), "mine.mjs")
    with open(BUILTIN_JS_CONTRACT, encoding="utf-8") as src, \
            open(path, "w", encoding="utf-8") as dst:
        dst.write(src.read())
    assert not is_builtin_contract(path)


# ── the verdict ──────────────────────────────────────────────────────────

def test_the_measured_case_is_a_failure_not_a_demotion(tmp_path):
    _install_builtin(tmp_path)
    passed, detail = run_pre_existing_tests(
        _FailingExec(), str(tmp_path), [SEED_BASENAME_JS])
    assert passed is False
    assert BUILTIN_CONTRACT_FAILED_MARKER in detail
    assert "written by a model" not in detail


def test_a_model_written_contract_still_cannot_convict(tmp_path):
    _model_seed(tmp_path)
    ex = _FailingExec("FAIL: test_x\nAssertionError: 1 != 2\n\n"
                      "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n")
    passed, detail = run_pre_existing_tests(ex, str(tmp_path), [SEED_BASENAME])
    assert passed is not False
    assert BUILTIN_CONTRACT_FAILED_MARKER not in detail


def test_the_shipped_contract_is_not_excused_by_the_only_witness_rule(tmp_path):
    snap = _install_builtin(tmp_path)
    assert seeded_contract_was_the_only_witness(str(tmp_path), snap) is None


def test_the_model_written_excuse_is_unchanged(tmp_path):
    snap = _model_seed(tmp_path)
    assert seeded_contract_was_the_only_witness(str(tmp_path), snap) == \
        SEED_BASENAME


def test_cli_fails_the_run_on_the_marker_without_the_flag():
    """Wired, not just defined: the CLI must act on the marker, and not
    only inside the `require_independent_evidence` branch."""
    src = inspect.getsource(cli._main_impl)
    assert "BUILTIN_CONTRACT_FAILED_MARKER" in src
    marker_at = src.index("BUILTIN_CONTRACT_FAILED_MARKER")
    flag_at = src.rindex("nothing outside this run's own output verified it")
    assert marker_at < flag_at


# ── the pre-flight warning ───────────────────────────────────────────────
# Measured 2026-12-28 on the rerun of the same task: with the shipped JS
# contract installed, the pre-flight still said "the only thing that can
# satisfy it here is a contract this pipeline writes itself".

class _Cfg:
    ACCEPTANCE_CMDS: list = []


def test_preflight_names_a_shipped_contract_as_shipped(caplog):
    from agentchanti.orchestrator.cli import _prompt_for_acceptance_cmds
    with caplog.at_level("WARNING"):
        assert _prompt_for_acceptance_cmds(
            _Cfg(), auto=True, builtin=SEED_BASENAME_JS) == []
    assert "built-in contract shipped with agentchanti" in caplog.text
    assert SEED_BASENAME_JS in caplog.text
    assert "writes itself" not in caplog.text
    # Still honest that it is a floor: it knows nothing about the task.
    assert "nothing about the task" in caplog.text


def test_preflight_wording_for_a_model_written_contract_is_unchanged(caplog):
    from agentchanti.orchestrator.cli import _prompt_for_acceptance_cmds
    with caplog.at_level("WARNING"):
        _prompt_for_acceptance_cmds(_Cfg(), auto=True)
    assert "a contract this pipeline writes itself" in caplog.text


def test_preflight_call_site_passes_the_shipped_contract():
    """Wired, not just accepted: the one call site must ask the question."""
    src = inspect.getsource(cli._main_impl)
    call = src[src.index("_prompt_for_acceptance_cmds("):]
    assert "builtin=" in call[:200]
    assert "_is_builtin" in src
