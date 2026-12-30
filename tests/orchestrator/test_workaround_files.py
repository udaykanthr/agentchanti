"""A check that passes only with a file nobody asked for is set aside.

Measured 2026-12-30, django-webapp: the model deleted a stray package
marker that broke the test suite, three plan checks that had only passed
because of it went red, and the rollback put the file back and failed the
run. Every other case here must keep the ordinary rollback.
"""

import os

import pytest

from agentchanti.executor import Executor
from agentchanti.orchestrator.cli import _enforce_monotonic_gates
from agentchanti.orchestrator.evidence import Evidence
from agentchanti.orchestrator.wave_snapshots import (
    ProjectSnapshots, get_gate_ledger, is_suite_gate)

STRAY = "web/marker.py"
SUITE = "python -m unittest test_app"
# Passes only while the stray file is there.
GATE = 'python -c "import sys; sys.path.insert(0, \'web\'); import marker"'
OTHER = 'python -c "import app; assert app.VALUE == 1"'
TEST = ("import os, unittest\nimport app\nclass T(unittest.TestCase):\n"
        "    def test_value(self): self.assertEqual(app.VALUE, 1)\n"
        f"    def test_layout(self): self.assertFalse(os.path.exists({STRAY!r}))\n")


def write(rel, text):
    os.makedirs(os.path.dirname(rel) or ".", exist_ok=True)
    with open(rel, "w", encoding="utf-8") as fh:
        fh.write(text)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A run whose last green snapshot holds the stray file."""
    monkeypatch.chdir(tmp_path)
    ledger = get_gate_ledger()
    ledger.reset()

    def start(declared=("app.py", "test_app.py"), before=(), gates=(GATE, OTHER),
              files=None):
        for rel in before:
            write(rel, "x = 1\n")
        snaps = ProjectSnapshots(str(tmp_path))
        assert snaps.start()
        snaps.declared_files = set(declared)
        for rel, text in {"app.py": "VALUE = 1\n", "test_app.py": TEST,
                          STRAY: "x = 1\n", **(files or {})}.items():
            write(rel, text)
        for i, gate in enumerate(gates):
            ledger.record(gate, f"{i + 1}.1")
        snaps.commit_wave("wave 1")
        snaps.mark_green()
        ledger.full_suite = (SUITE, None)
        return snaps
    yield start
    ledger.reset()


def enforce(snaps):
    return _enforce_monotonic_gates(snaps, Executor(), "bulk-test fixes")


def test_the_repair_is_kept_and_the_check_set_aside(run):
    snaps = run()
    os.remove(STRAY)
    assert enforce(snaps)
    assert not os.path.exists(STRAY)
    ledger = get_gate_ledger()
    assert ledger.set_aside_gates() == {GATE: ("1.1", [STRAY])}
    assert list(ledger.gates()) == [OTHER]
    # The repaired tree is what a later rollback returns to.
    write("app.py", "VALUE = 1000  # another size: .pyc is keyed on it\n")
    assert not enforce(snaps)
    assert not os.path.exists(STRAY)
    assert open("app.py").read() == "VALUE = 1\n"


def test_a_helper_deleted_alongside_is_not_blamed(run):
    """One gate needs a harmless helper, so the story is not proven."""
    helper = 'python -c "import helper"'
    snaps = run(gates=(GATE, helper), files={"helper.py": "x = 1\n"})
    os.remove(STRAY)
    os.remove("helper.py")
    assert not enforce(snaps)
    assert os.path.exists("helper.py")
    assert not get_gate_ledger().set_aside_gates()


def _drop_stray(extra=None):
    os.remove(STRAY)
    if extra:
        write(*extra)


@pytest.mark.parametrize("setup, repair", [
    # The plan asked for the file.
    ({"declared": ("app.py", "test_app.py", STRAY)}, None),
    # It was there before the run.
    ({"before": (STRAY,)}, None),
    # The plan's files are unknown.
    ({"declared": ()}, None),
    # The repair rewrote the tests.
    ({}, ("test_app.py", TEST + "# edited\n")),
    # The repair changed how tests are found.
    ({"files": {"setup.cfg": "[x]\n"}}, ("setup.cfg", "[y]\n")),
    # The suite is still red without it.
    ({}, ("app.py", "VALUE = 1000  # another size\n")),
    # The suite does not care about the file.
    ({"files": {"test_app.py": TEST.replace(
        "self.assertFalse(os.path.exists(", "self.assertTrue(bool(")}}, None),
    # The suite runs nothing.
    ({"files": {"test_app.py": "import app\n"}}, None),
])
def test_anything_unproven_keeps_the_rollback(run, setup, repair):
    snaps = run(**setup)
    _drop_stray(repair)
    assert not enforce(snaps)
    assert os.path.exists(STRAY)
    assert not get_gate_ledger().set_aside_gates()


def test_deleting_tests_cannot_buy_a_pass(run):
    snaps = run(files={"test_more.py": "import unittest\n"})
    _drop_stray()
    os.remove("test_more.py")
    assert not enforce(snaps)
    assert os.path.exists("test_more.py")


@pytest.mark.parametrize("red", [f"{GATE} && echo npm run build",
                                 f"{GATE} && echo npm test"])
def test_a_build_or_a_suite_is_never_set_aside(run, red):
    from agentchanti.orchestrator.workaround_files import workaround_behind
    snaps = run()
    _drop_stray()
    def proven(*gates):
        return workaround_behind([(g, "1.1", "") for g in gates], snaps,
                                 Executor(), (SUITE, None))
    assert proven(GATE) == [STRAY]
    assert proven(GATE, red) is None


def test_a_suite_that_counts_no_tests_proves_nothing(run):
    snaps = run()
    get_gate_ledger().full_suite = (
        f'python -c "import os, sys; sys.exit(os.path.exists({STRAY!r}))"',
        None)
    _drop_stray()
    assert not enforce(snaps)


def test_no_known_suite_means_no_exception(run):
    snaps = run()
    get_gate_ledger().full_suite = None
    _drop_stray()
    assert not enforce(snaps)


def test_the_run_says_what_it_set_aside():
    ev = Evidence(True, "pre-existing-tests", "1 passed",
                  set_aside=("step 4.1 (needed web/marker.py)",))
    assert "step 4.1 (needed web/marker.py)" in ev.log_line()
    assert "set aside" not in Evidence(True, "k", "d").log_line()


@pytest.mark.parametrize("cmd", [
    r"site\venv\Scripts\python.exe site\manage.py test core --noinput",
    "python manage.py test", "mvn -q test", "./gradlew test", "make test",
    "dotnet test", "node --test"])
def test_every_ecosystems_suite_is_a_suite(cmd):
    assert is_suite_gate(cmd)


@pytest.mark.parametrize("cmd", [
    "python manage.py check", "python manage.py testserver", "make test-data",
    "mvn package", 'python -c "assert 1"'])
def test_other_commands_are_not(cmd):
    assert not is_suite_gate(cmd)
