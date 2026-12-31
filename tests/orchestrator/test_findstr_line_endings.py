"""findstr sees the end of a line only at CRLF."""
import os

import pytest

from agentchanti.executor import Executor
from agentchanti.orchestrator.gate_integrity import (
    findstr_line_ending_variant as variant, platform_equivalent_variants)

CALLS = ['findstr /x "Django" "{}"', 'findstr /x /c:"Django" {}',
         'findstr /r "^Django$" {} >nul', 'findstr /ix "django" {}']


@pytest.mark.skipif(os.name != "nt", reason="findstr is a Windows program")
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("body, ok", [
    (b"a\nDjango\nb\n", True), (b"a\r\nDjango\r\nb\r\n", True),
    (b"Django", True), (b"Django-x\n", False), (b"xDjango\n", False)])
def test_the_variant_judges_the_line(tmp_path, call, body, ok):
    (tmp_path / "r.txt").write_bytes(body)
    (tmp_path / "s").mkdir()
    cmd = variant("cd s && cd .. && " + call.format("r.txt")
                  + ' && findstr /c:"jango" r.txt')
    assert Executor().run_command(cmd, cwd=str(tmp_path))[0] is ok


@pytest.mark.skipif(os.name != "nt", reason="findstr is a Windows program")
def test_it_is_offered_for_the_measured_check():
    cmd = 'cd site && findstr /x "Django" requirements.txt'
    assert "findstr-line-endings" in dict(platform_equivalent_variants(cmd))


@pytest.mark.parametrize("cmd", [
    'findstr /c:"Django" r.txt', 'findstr /s /x "a" *.txt',
    'findstr /x "a" one.txt two.txt', 'type r.txt | findstr /x "a"',
    'python -c "print(1)"', "", None])
def test_other_commands_are_left_alone(cmd):
    assert variant(cmd) is None
