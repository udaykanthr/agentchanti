"""Command text the platform's shell would read differently (shell_text.py)."""
import os

import pytest

from agentchanti.executor import Executor
from agentchanti.shell_text import (double_quote_arguments, for_this_shell,
                                    quote_requirements, trim_set_values)

windows_only = pytest.mark.skipif(os.name != "nt", reason="cmd.exe")


@pytest.mark.parametrize("written, expected", [
    ("python -m unittest discover -s tests -p '*test.py'",
     'python -m unittest discover -s tests -p "*test.py"'),
    ("git log --pretty='%h %s'", 'git log --pretty="%h %s"'),
    ("type 'a b.txt' && dir 'c d'", 'type "a b.txt" && dir "c d"'),
    ("""python -c 'print("x")'""", r'''python -c "print(\"x\")"'''),
    ("tool 'C:\\dir\\'", 'tool "C:\\dir\\\\"'),
])
def test_a_single_quoted_argument_is_double_quoted(written, expected):
    assert double_quote_arguments(written)[0] == expected


@pytest.mark.parametrize("cmd", [
    "git commit -m \"don't stop\"",
    "git commit -m \"it is 'quoted' here\"",
    "python -c \"assert d['a'] == 'b'\"",
    "python -c \"print(\\\"it's\\\", 'x')\"",
    "echo don't",
    "echo 'hi' > f.txt",
    "set NAME='x'",
    "tool 'it'\"'\"'s'",
    "tool 'never closed",
    "for /f %i in ('git ls-files') do @echo %i",
    "powershell -Command Get-ChildItem 'a b'",
])
def test_other_apostrophes_are_left_alone(cmd):
    assert double_quote_arguments(cmd)[0] == cmd


def test_an_operator_beside_a_quote_needs_the_shell_bypassed():
    cmd = """tool 'a "b" > c'"""
    assert double_quote_arguments(cmd)[1]
    assert for_this_shell(cmd, True, lambda c: False) == cmd
    assert for_this_shell(cmd, True, lambda c: True) != cmd


@pytest.mark.parametrize("written, expected", [
    ("set A=dummy && set B=x y && python m.py",
     'set "A=dummy" && set "B=x y" && python m.py'),
    ("cd app && set A=1 & python m.py", 'cd app && set "A=1" & python m.py'),
    ("set A=dummy&& python m.py", "set A=dummy&& python m.py"),
    ('set "A=1" && python m.py', 'set "A=1" && python m.py'),
    ('python -c "x = \'set A=1 && b\'"', 'python -c "x = \'set A=1 && b\'"'),
    ("set /a N=1 && echo", "set /a N=1 && echo"),
])
def test_set_does_not_keep_the_space(written, expected):
    assert trim_set_values(written) == expected


@pytest.mark.parametrize("written, expected", [
    ("call venv\\Scripts\\activate && pip install pygame>=2.5.0",
     'call venv\\Scripts\\activate && pip install "pygame>=2.5.0"'),
    ("pip install flask>=2,<3 uvicorn[standard]>0.2 rich",
     'pip install "flask>=2,<3" "uvicorn[standard]>0.2" rich'),
    ("python -m pip install a==1.0 b<2 && python x.py",
     'python -m pip install a==1.0 "b<2" && python x.py'),
    ('"C:\\v\\python.exe" -m pip install a>=1',
     '"C:\\v\\python.exe" -m pip install "a>=1"'),
    ('pip install "a>=1"', 'pip install "a>=1"'),
    ("pip install 'a>=1'", "pip install 'a>=1'"),
    ("pip install a > log.txt 2>&1", "pip install a > log.txt 2>&1"),
    ("pip install a>log.txt", "pip install a>log.txt"),
    ("pip install a && tool b>1", "pip install a && tool b>1"),
    ("sort names>=1", "sort names>=1"),
])
def test_a_version_limit_is_not_a_redirect(written, expected):
    assert quote_requirements(written) == expected


def test_only_the_version_limit_is_touched_off_windows():
    cmd = "set A=1 && ls 'a b'"
    assert for_this_shell(cmd, False, lambda c: False) == cmd


# ── Through the executor ─────────────────────────────────────────────────

@windows_only
def test_the_measured_check_now_finds_its_tests(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "game_test.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n"
        "    def test_a(self):\n        self.assertTrue(True)\n")
    ok, out = Executor().run_command(
        "python -m unittest discover -s tests -p '*test.py'",
        cwd=str(tmp_path))
    assert ok and "Ran 1 test" in out


@windows_only
def test_the_variable_has_no_trailing_space(tmp_path):
    (tmp_path / "show.py").write_text(
        "import os; print(repr(os.environ['SDL_VIDEODRIVER']))")
    ok, out = Executor().run_command(
        "set SDL_VIDEODRIVER=dummy && python show.py", cwd=str(tmp_path))
    assert ok and "'dummy'" in out


@windows_only
def test_a_script_with_quotes_and_an_operator_survives(tmp_path):
    ok, out = Executor().run_command(
        """python -c 'print("yes" if 2 > 1 else "no")'""", cwd=str(tmp_path))
    assert ok and "yes" in out
    assert os.listdir(tmp_path) == []          # nothing was redirected


def test_no_file_is_named_after_the_version(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(Executor, "_run_command_once",
                        lambda self, cmd, **kw: (seen.append(cmd), (True, ""))[1])
    Executor().run_command("pip install pygame>=2.5.0", cwd=str(tmp_path))
    assert seen == ['pip install "pygame>=2.5.0"']


@windows_only
def test_the_destructive_check_sees_the_quoted_command(tmp_path):
    """`rmdir 'app'` used to fail harmlessly; now it would work."""
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text("x = 1\n")
    for cmd in ("rmdir /s /q 'app'", "rm -rf 'app'"):
        ok, out = Executor().run_command(cmd, cwd=str(tmp_path))
        assert not ok and "refused" in out
    assert (tmp_path / "app" / "main.py").exists()
