"""A failing test may quote another runner's "no tests ran"."""
import pytest

from agentchanti.agent_tools import _no_tests_collected
from agentchanti.orchestrator.evidence import empty_suite_reason

QUOTED = """\
E       AssertionError: 4 != 0 : ERROR: file or directory not found: t.py
E       collected 0 items
E       ============== no tests ran in 0.01s ==============
FAILED test_contract.py::T::test_project_tests_pass
"""


@pytest.mark.parametrize("command, output", [
    ("python -m pytest -q", QUOTED + "2 failed, 140 passed in 77.45s\n"),
    ("python -m unittest", QUOTED + "Ran 9 tests in 1.2s\n\nFAILED (failures=1)"),
    ("cargo test", "running 3 tests\ntest result: ok. 3 passed; 0 failed\n"
                   "   Doc-tests app\nrunning 0 tests\n"),
    ("go test ./...", "?   \tapp/cmd\t[no test files]\nok  \tapp/store\t0.412s\n"),
])
def test_the_runners_own_totals_win(command, output):
    assert not _no_tests_collected(command, 1, output)
    assert empty_suite_reason(output) is None


@pytest.mark.parametrize("command, code, output", [
    ("python -m pytest -q", 5, "no tests ran in 0.01s"),
    ("python -m unittest", 0, "Ran 0 tests in 0.000s\n\nNO TESTS RAN"),
    ("cargo test", 0, "running 0 tests\n\ntest result: ok. 0 passed; 0 failed"),
    ("go test ./...", 0, "?   \tapp\t[no test files]"),
])
def test_an_empty_suite_is_still_empty(command, code, output):
    assert _no_tests_collected(command, code, output)
