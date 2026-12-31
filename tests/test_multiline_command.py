"""cmd.exe runs the first line of a command and silently drops the rest.

Measured 2026-12-31, pacman-strict: a multi-line `python -c` exited 0 with
no output, and the model repeated the experiment instead of writing tests.
"""
import os
import sys

import pytest

from agentchanti.executor import Executor

windows_only = pytest.mark.skipif(
    os.name != "nt", reason="cmd.exe behaviour is Windows-specific")

SCRIPT = '-c "x=1\nfor d in (2,3):\n print(d, x)"'


def test_every_line_of_an_inline_script_runs():
    ok, out = Executor().run_command(f"python {SCRIPT}")
    assert ok and out.split() == ["2", "1", "3", "1"]


def test_also_after_a_cd(tmp_path):
    (tmp_path / "my site").mkdir()
    ok, out = Executor().run_command(
        'cd "my site" && python -c "import os\nprint(os.path.basename(os.getcwd()))"',
        cwd=str(tmp_path))
    assert ok and out == "my site"


def test_a_failure_on_a_later_line_is_seen():
    ok, out = Executor().run_command('python -c "x=1\nassert x == 2"')
    assert not ok and "AssertionError" in out


@windows_only
def test_an_interpreter_given_by_path_is_found(tmp_path):
    exe = os.path.relpath(sys.executable, os.path.dirname(
        os.path.dirname(sys.executable)))
    ok, out = Executor().run_command(
        f"{exe} {SCRIPT}",
        cwd=os.path.dirname(os.path.dirname(sys.executable)))
    assert ok and out.split() == ["2", "1", "3", "1"]


@windows_only
@pytest.mark.parametrize("cmd", [
    "echo first\necho second",
    'python -c "print(1)\nprint(2)" | more',
])
def test_what_cannot_run_whole_is_not_reported_as_success(cmd):
    ok, out = Executor().run_command(cmd)
    assert not ok and "not run" in out and "&&" in out


def test_a_trailing_newline_is_not_a_second_line():
    ok, out = Executor().run_command("echo one\n")
    assert ok and out == "one"
