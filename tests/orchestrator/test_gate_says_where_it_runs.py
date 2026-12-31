"""A gate that says where it runs is judged from there.

Measured 2026-12-31 over ten archived django-webapp plans: the consistency
check assumed every gate runs from the repo root, flagged 22 correct gates,
and the repair rewrote them to import `site.core` from the root. Nothing
correct satisfies that, and models wrote a stray `__init__.py` instead.
"""

import pytest

from agentchanti.orchestrator.gate_directory import gate_directory_variants
from agentchanti.orchestrator.plan_step import (
    PlanStep, check_gate_consistency, repair_verify_commands,
)

BODY = "from core.forms import SignupForm; assert SignupForm().fields"


def _step(verify, target="site/core/forms.py"):
    return PlanStep(id="3.1", step_type="CODE", description="the form",
                    target_files=[target], verify_cmd=verify)


@pytest.mark.parametrize("verify", [
    f'cd site && python -c "{BODY}"',
    f'cd site && venv\\Scripts\\python.exe -c "{BODY}"',
    f'cd /d site && python -c "{BODY}"',
    f'cd "site" && set MODE=x&& python -c "{BODY}"',
    f"python -c \"import sys; sys.path.insert(0,'site'); {BODY}\"",
    f"python -c \"import sys; sys.path.append('./site'); {BODY}\"",
    f'set PYTHONPATH=site&& python -c "{BODY}"',
    f'PYTHONPATH=lib:site python -c "{BODY}"',
])
def test_a_gate_that_finds_its_module_is_not_flagged(verify):
    assert check_gate_consistency([_step(verify)]) == []


@pytest.mark.parametrize("verify", [
    f'python -c "{BODY}"',
    f'site\\venv\\Scripts\\python.exe -c "{BODY}"',
    f'cd other && python -c "{BODY}"',
    f"python -c \"import sys; sys.path.insert(0,'lib'); {BODY}\"",
])
def test_a_gate_that_cannot_find_it_still_is(verify):
    [(sid, why)] = check_gate_consistency([_step(verify)])
    assert sid == "3.1"
    assert "cd site && " in why            # says how to fix it


def test_nested_cd_is_followed():
    verify = f'cd apps && cd site && python -c "{BODY}"'
    assert check_gate_consistency(
        [_step(verify, "apps/site/core/forms.py")]) == []


def test_the_repair_is_not_told_to_import_from_the_root():
    seen = []

    class Client:
        def generate_response(self, prompt):
            seen.append(prompt)
            return ""

    repair_verify_commands([_step(f'python -c "{BODY}"')],
                           [("3.1", "why")], Client())
    assert "not from a subdirectory" not in seen[0]
    assert "cd <folder> &&" in seen[0]


def test_an_interpreter_found_only_in_the_steps_folder(tmp_path):
    """The shell's error names nothing, so the program path is looked at."""
    for rel in ("site/venv/bin/python", "site/core/forms.py"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    cmd = 'venv/bin/python -c "from site.core.forms import SignupForm"'
    out = "exit: failure (1)\nThe system cannot find the path specified."
    [(_, variant)] = gate_directory_variants(
        cmd, out, ["site/core/forms.py"], root=str(tmp_path))
    assert variant == ('cd site && venv/bin/python -c '
                       '"from core.forms import SignupForm"')


def test_an_interpreter_that_is_there_is_not_a_wrong_folder(tmp_path):
    for rel in ("venv/bin/python", "site/venv/bin/python",
                "site/core/forms.py"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    assert gate_directory_variants(
        'venv/bin/python -c "assert 0"', "AssertionError",
        ["site/core/forms.py"], root=str(tmp_path)) == []
