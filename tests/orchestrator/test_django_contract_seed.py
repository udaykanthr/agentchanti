"""A Django contract has to be accepted, and has to be able to run.

Measured 2026-12-29, benchmark task django-webapp: two of three sampled
contracts were refused for lacking the text `import unittest`, and none of
the three could run under `python -m unittest`, which loads no settings and
creates no test database. The run built a working site and exited 1.
"""
import os
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from agentchanti.orchestrator import acceptance_seed as seed

DJANGO = '''from django.contrib.auth import get_user_model
from django.test import TestCase


class SiteTests(TestCase):
    def test_home(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_users(self):
        get_user_model().objects.create_user("a", password="b")
        self.assertEqual(get_user_model().objects.count(), 1)
'''


@pytest.mark.parametrize("src", [
    DJANGO,
    "import unittest\nclass A(unittest.TestCase):\n def test_a(self): pass",
    "from unittest import TestCase\nclass A(TestCase):\n def test_a(self): 0",
    "import django.test\nclass A(django.test.SimpleTestCase):\n"
    " def test_a(self): pass",
])
def test_real_suites_are_accepted(src):
    assert seed._unusable_reason(src) is None


@pytest.mark.parametrize("src, why", [
    ("", "empty"),
    ("Sorry, I cannot write that.", "not valid Python"),
    ("import unittest\nclass A(unittest.TestCase): pass", "test method"),
    ("def test_a(): pass", "test method"),
    ("class A:\n def test_a(self): pass", "TestCase"),
])
def test_everything_else_is_refused_with_its_reason(src, why):
    assert why in seed._unusable_reason(src)


def test_the_retry_is_told_why_the_first_reply_was_unusable(tmp_path):
    llm = MagicMock()
    llm.generate_response.side_effect = ["no code here, sorry"] * 9
    assert seed.seed_acceptance_tests("Build a thing", str(tmp_path), llm,
                                     language="python") is None
    first, second = [c.args[0] for c in
                     llm.generate_response.call_args_list[:2]]
    assert "COULD NOT BE USED" not in first
    assert "COULD NOT BE USED: it is not valid Python" in second


def test_setup_is_added_once_and_only_where_needed():
    once = seed._with_django_setup(DJANGO)
    assert once.count("django.setup()") == 1 and once.endswith(
        DJANGO.rstrip("\n"))
    assert seed._with_django_setup(once) == once
    plain = "import unittest\n"
    assert seed._with_django_setup(plain) == plain
    future = seed._with_django_setup(
        "from __future__ import annotations\n" + DJANGO)
    assert future.startswith("from __future__")
    compile(future, "x", "exec")


def test_a_contract_with_its_own_full_setup_is_left_alone():
    own = DJANGO + "\n\ndef setUpModule():\n    pass\n"
    assert seed._with_django_setup(own) == own


def test_the_setup_trips_none_of_the_contract_screens():
    src = seed._with_django_setup(DJANGO)
    for screen in (seed.mocking_reason, seed.interactive_reason,
                   seed.structural_defect_reason, seed.render_race_reason):
        assert screen(src) is None, screen.__name__
    assert seed._substantive_count(src) == seed._substantive_count(DJANGO)


@pytest.mark.parametrize("error", [
    "django.template.exceptions.TemplateDoesNotExist: home.html",
    "django.urls.exceptions.NoReverseMatch: Reverse for 'x' not found",
    "django.db.utils.OperationalError: no such table: core_plan",
])
def test_an_unfinished_site_is_not_a_broken_contract(error):
    assert seed._not_ready_reason(error)
    assert seed._not_ready_reason("TypeError: bad argument") is None


def test_a_defect_the_contract_found_is_reported_not_repaired(
        tmp_path, caplog):
    path = tmp_path / seed.SEED_BASENAME
    path.write_text(seed._header("Build a site", DJANGO) + DJANGO, encoding="utf-8")
    before = path.read_bytes()
    executor, llm = MagicMock(), MagicMock()
    executor.run_command.return_value = (
        False, "ERROR: test_reset\nNoReverseMatch: Reverse for 'confirm' not "
               "found\nRan 9 tests in 4s\n\nFAILED (errors=1)")
    assert seed.verify_contract_runs(executor, str(tmp_path), llm,
                                     "Build a site", final=True) is None
    assert not llm.generate_response.called and path.read_bytes() == before
    assert "defect in the project" in caplog.text
    assert "never have judged" not in caplog.text


def _unittest(root):
    env = {k: v for k, v in os.environ.items()
           if k != "DJANGO_SETTINGS_MODULE"}
    p = subprocess.run([sys.executable, "-m", "unittest", seed.SEED_BASENAME],
                       cwd=root, env=env, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def test_before_the_project_exists_it_defers(tmp_path):
    (tmp_path / seed.SEED_BASENAME).write_text(seed._with_django_setup(DJANGO))
    code, out = _unittest(tmp_path)
    assert code and seed._not_ready_reason(out)


# Half the setup, as a model wrote it 2026-12-30: no path to the project one
# folder down, and no test database.
HALF_SETUP = """import os
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "site_x.settings")
import django
django.setup()
""" + DJANGO


def _site(tmp_path):
    pytest.importorskip("django")
    subprocess.run([sys.executable, "-m", "django", "startproject", "site1"],
                   cwd=tmp_path, check=True)
    (tmp_path / "site1" / "site1" / "urls.py").write_text(
        "from django.http import HttpResponse\n"
        "from django.urls import path\n"
        "urlpatterns = [path('', lambda r: HttpResponse('hi'))]\n")
    (tmp_path / seed.SEED_BASENAME).write_text(seed._with_django_setup(DJANGO))
    tests = tmp_path / "site1" / "site1" / "tests.py"
    return tests


def test_the_projects_own_command_can_collect_it(tmp_path):
    # Measured 2026-12-31: it raised here, and the model switched off the
    # site's test setup to get past it, breaking the site's own tests.
    _site(tmp_path)
    p = subprocess.run([sys.executable, "site1/manage.py", "test"],
                       cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0 and "Ran 2 tests" in p.stderr, p.stderr
    assert not (tmp_path / "site1" / "db.sqlite3").exists()


def test_a_leftover_copy_at_the_root_is_not_judged(tmp_path):
    # Measured 2026-12-31. The real app has no __init__.py, so an ordinary
    # package of the same name at the root wins the import.
    _site(tmp_path)
    settings = tmp_path / "site1" / "site1" / "settings.py"
    settings.write_text(settings.read_text() + "\nINSTALLED_APPS += ['pages']\n")
    (tmp_path / "site1" / "site1" / "urls.py").write_text(
        "from django.urls import path\nfrom pages import views\n"
        "urlpatterns = [path('', views.home)]\n")
    for where, body in (("site1/pages", "HttpResponse('hi')"),
                        ("pages", "1 / 0")):
        (tmp_path / where).mkdir()
        (tmp_path / where / "views.py").write_text(
            "from django.http import HttpResponse\n"
            f"def home(request): return {body}\n")
    (tmp_path / "pages" / "__init__.py").write_text("")
    code, out = _unittest(tmp_path)
    assert code == 0 and "Ran 2 tests" in out, out


def test_a_contract_with_its_own_setup_does_not_fail_the_sites_suite(
        tmp_path, monkeypatch):
    # The one shape the block above cannot fix: the model wrote the setup.
    from agentchanti.agent_tools import AgentTools
    from agentchanti.executor import Executor
    from agentchanti.llm.chat_types import ChatResponse, ToolCall
    from agentchanti.orchestrator import gate_integrity
    from agentchanti.orchestrator.agent_loop import run_agent_loop
    _site(tmp_path)
    own = DJANGO.replace("    def test_home", """    @classmethod
    def setUpClass(cls):
        from django.test.utils import setup_test_environment
        setup_test_environment()
        super().setUpClass()

    def test_home""")
    (tmp_path / seed.SEED_BASENAME).write_text(own)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gate_integrity, "_repairs", {})
    gate_integrity.reset_gate_verdicts()
    gate = "python site1/manage.py test --noinput"
    llm = MagicMock()
    llm.chat.side_effect = [ChatResponse(tool_calls=[ToolCall(
        name="write_file", id="w", arguments={
            "path": "site1/site1/tests.py",
            "content": "from django.test import SimpleTestCase\n"
                       "class T(SimpleTestCase):\n"
                       "    def test_own(self): pass\n"})],
        stop_reason="tool_calls")]
    ok, info = run_agent_loop(
        llm, AgentTools(project_root=str(tmp_path), executor=Executor()),
        "write the tests", "task", verify_cmd=gate)
    assert ok, info
    assert gate_integrity.effective_gate(gate) == (
        "cd site1 && python manage.py test --noinput")


@pytest.mark.parametrize("body, hidden", [("assert 0", True), ("pass", False)])
def test_the_sites_own_tests_are_found_from_its_folder(
        tmp_path, monkeypatch, body, hidden):
    from agentchanti.executor import Executor
    from agentchanti.orchestrator.pipeline import _failing_unscoped_suite
    tests = _site(tmp_path)
    tests.write_text("from django.test import SimpleTestCase\n"
                     "class T(SimpleTestCase):\n"
                     f"    def test_own(self): {body}\n")
    monkeypatch.chdir(tmp_path)
    gate = "python site1/manage.py test --noinput"
    ex = Executor()
    assert ex.run_command(gate)[0]      # green either way: never ran test_own
    got = _failing_unscoped_suite(gate, "python manage.py test", None,
                                  {"site1/site1/tests.py": ""}, ex)
    assert bool(got) == hidden
    if hidden:
        assert got[:2] == ("python manage.py test --noinput", "site1")
        assert "test_own" in got[2]


@pytest.mark.parametrize("source", [DJANGO, HALF_SETUP])
def test_it_runs_against_a_real_project_in_a_subfolder(tmp_path, source):
    pytest.importorskip("django")
    subprocess.run([sys.executable, "-m", "django", "startproject", "site1"],
                   cwd=tmp_path, check=True)
    urls = tmp_path / "site1" / "site1" / "urls.py"
    urls.write_text("from django.http import HttpResponse\n"
                    "from django.urls import path\n"
                    "urlpatterns = [path('', lambda r: HttpResponse('hi'))]\n")
    contract = tmp_path / seed.SEED_BASENAME
    contract.write_text(seed._with_django_setup(source))
    code, out = _unittest(tmp_path)
    assert code == 0 and "Ran 2 tests" in out, out
    assert not (tmp_path / "site1" / "db.sqlite3").exists()
    # And it can fail.
    urls.write_text("urlpatterns = []\n")
    code, out = _unittest(tmp_path)
    assert code and "FAILED (failures=1)" in out, out
