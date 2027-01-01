"""A plan may not remove a name the project's own tests use."""
import inspect
import subprocess
import sys

import pytest

from agentchanti.orchestrator.plan_step import PlanStep
from agentchanti.orchestrator.tested_names import keep_tested_names

GATE = ('python -B -c "import inspect, main; '
        "assert main.ACCENT == (255, 92, 92); "
        "assert 'MINT' not in inspect.getsource(main); "
        "assert 'ACCENT' in inspect.getsource(main)\"")
TASK = "change the theme color to red"


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    (tmp_path / "main.py").write_text("MINT = (117, 242, 182)\n")
    (tmp_path / "tests" / "test_app.py").write_text(
        "import unittest\nfrom main import MINT\n"
        "class T(unittest.TestCase):\n"
        "    def test_it(self): self.assertEqual(len(MINT), 3)\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def step(verify=GATE, targets=("main.py",),
         text="Replace `MINT` with `ACCENT = (255, 92, 92)`."):
    return PlanStep(id="1.1", step_type="CODE", description=text,
                    target_files=list(targets), verify_cmd=verify)


def keep(s, task=TASK):
    return keep_tested_names([s], task, ["tests/test_app.py"])


def run(cmd, cwd):
    return subprocess.run(cmd.replace("python", f'"{sys.executable}"', 1),
                          shell=True, cwd=cwd, capture_output=True).returncode


def test_the_demand_goes_and_the_other_assertions_stay(project):
    s = step()
    assert keep(s)
    assert "MINT" not in s.verify_cmd and s.verify_cmd.count("assert") == 2
    assert "`MINT`" in s.description and "tests/test_app.py" in s.description
    # An alias satisfies both the test and the check; the old colour does not.
    assert run(s.verify_cmd, project) != 0
    (project / "main.py").write_text("ACCENT = (255, 92, 92)\nMINT = ACCENT\n")
    assert run(s.verify_cmd, project) == 0
    assert run(GATE, project) != 0


@pytest.mark.parametrize("task", ["rename MINT to ACCENT", "remove `mint`"])
def test_a_name_the_request_mentions_is_left_alone(project, task):
    s = step()
    assert not keep(s, task) and s.verify_cmd == GATE


def test_a_step_that_edits_the_test_is_left_alone(project):
    s = step(targets=("main.py", "tests/test_app.py"))
    assert not keep(s) and s.verify_cmd == GATE


def test_a_plan_that_updates_the_test_in_another_step_is_left_alone(project):
    s, later = step(), step("python -m pytest -q", ("tests/test_app.py",),
                            "Update the import.")
    assert not keep_tested_names([s, later], TASK, ["tests/test_app.py"])
    assert s.verify_cmd == GATE


def test_a_name_no_test_uses_is_left_alone(project):
    s = step(GATE.replace("MINT", "GREEN"), text="Drop `GREEN`.")
    before = s.verify_cmd
    assert not keep(s) and s.verify_cmd == before


def test_a_check_that_asserted_nothing_else_is_dropped(project):
    s = step("python -c \"import main; assert not hasattr(main, 'MINT')\"")
    assert keep(s) and s.verify_cmd is None


def test_other_languages_still_get_the_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.test.js").write_text("import { MINT } from './app.js'")
    s = step("npm test", targets=("app.js",))
    assert keep_tested_names([s], TASK, ["app.test.js"])
    assert s.verify_cmd == "npm test" and "Keep `MINT`" in s.description


def test_a_test_this_tool_wrote_protects_nothing(project, monkeypatch):
    monkeypatch.setattr("agentchanti.orchestrator.evidence._was_seeded",
                        lambda *_a: True)
    assert not keep(step())


def test_both_entry_points_ask():
    from agentchanti import api
    from agentchanti.orchestrator import cli
    assert "keep_tested_names(" in inspect.getsource(api._run_task_impl)
    assert "keep_tested_names(" in inspect.getsource(cli._main_impl)
