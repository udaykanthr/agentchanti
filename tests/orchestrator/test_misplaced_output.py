"""A command's folder ends up where the plan said it would be."""
import os
import sys
from unittest.mock import MagicMock

import pytest

from agentchanti.executor import Executor
from agentchanti.orchestrator.misplaced_output import relocate_misplaced_output
from agentchanti.orchestrator.plan_step import PlanStep
from agentchanti.orchestrator.step_handlers import _handle_cmd_step

PLAN = ["site\\pages\\views.py", "site\\pages\\models.py"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "site").mkdir()
    return tmp_path


def make(root, *paths):
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text("x")


def test_it_moves_to_where_the_plan_put_it(root):
    make(root, "pages/views.py", "pages/models.py", "pages/extra.py")
    assert relocate_misplaced_output(PLAN, {"site"}) == [
        ("pages", "site/pages")]
    assert not (root / "pages").exists()
    assert sorted(os.listdir("site/pages")) == [
        "extra.py", "models.py", "views.py"]


@pytest.mark.parametrize("files, before, declared", [
    (["pages/views.py", "pages/models.py"], {"site", "pages"}, []),  # not new
    (["pages/views.py"], {"site"}, []),                 # not what was promised
    (["pages/views.py", "pages/models.py", "site/pages/a.py"], {"site"}, []),
    (["pages/views.py", "pages/models.py"], {"site"}, ["pages/urls.py"]),
    (["pages/views.py", "pages/models.py", "pages/pyvenv.cfg"], {"site"}, []),
    ([], {"site"}, []),
])
def test_it_stays_put_when_anything_is_in_doubt(root, files, before, declared):
    make(root, *files)
    assert relocate_misplaced_output(PLAN, before, declared) == []
    assert all((root / f).exists() for f in files)


def test_a_folder_at_the_root_that_belongs_there_is_left_alone(root):
    make(root, "lib/a.py")
    assert relocate_misplaced_output(["lib/a.py", "lib/b.py"], {"site"}) == []


def test_a_command_step_uses_it(root):
    make(root, "make.py")
    (root / "make.py").write_text(
        "import os; os.mkdir('pages')\n"
        "for n in ('views', 'models'): open(f'pages/{n}.py', 'w').close()\n")
    step = PlanStep(id="1", description="d", step_type="CMD")
    step.command = f'"{sys.executable}" make.py'
    step.target_files = list(PLAN)
    memory = MagicMock(_scaffolded_subproject=None, _mcp_bridge=None,
                       _plan_declared_files={"site/pages/views.py"})
    memory.all_files.return_value = {}
    ok, info = _handle_cmd_step("scaffold", Executor(), MagicMock(), memory,
                                MagicMock(), 0, plan_step=step)
    assert ok, info
    assert (root / "site/pages/views.py").exists()
    assert not (root / "pages").exists()
