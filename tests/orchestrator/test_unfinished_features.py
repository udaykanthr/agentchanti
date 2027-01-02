"""A review that says a feature is missing is acted on (checklist.py)."""
import pytest
from test_checklist import (OK, SPEC, FakeLLM, build, project,  # noqa: F401
                            propose, write)

from agentchanti.orchestrator import checklist
from agentchanti.orchestrator.evidence import Evidence


@pytest.mark.parametrize("line,missing", [
    # Word for word from archived runs.
    ("9. full‑screen toggle & speed slider (not implemented yet); currently "
     "only resizable window exists.", True),
    ("6. sound effects (placeholder) not fully wired; sound objects would be "
     "loaded", True),
    ("**8.** **(Missing)**  ", True),
    ("8. MISSING: no settings screen", True),
    ("6. Adjustable settings presently missing – there is no menu", True),
    ("5 – `_play_eat_sound`: currently it is a no‑op", True),
    ("10. visual effect could be added (e.g., flash red on collision).", True),
    ("11. High score – the file is created if missing.", False),
    ("3. `core.py` place_food(), reached by playing.", False),
    ("Everything else is not implemented.", False),
])
def test_what_counts_as_an_admission(line, missing):
    assert bool(checklist._unfinished(line, range(1, 13))) is missing


DONE = "1. main.py\n2. main.py\n3. game.py"
LEFT = "1. main.py\n2. speed (not implemented yet)\n3. game.py"


def test_it_is_sent_back_until_built(project):
    steps = propose(FakeLLM(SPEC))[0]
    (ok, _), llm = build(project, write("check.py", OK), "done", LEFT,
                         write("speed.py", "x = 1\n"), "2. main.py", steps=steps)
    assert ok and not llm.replies
    asked = str(llm.seen[3][0][-1].content)
    assert "not implemented yet" in asked and "1. main.py" not in asked
    assert checklist.unfinished_features() == ()


def test_what_is_never_built_is_reported(project):
    steps = propose(FakeLLM(SPEC))[0]
    (ok, _), _ = build(project, write("check.py", OK), "done", LEFT,
                       "2. MISSING", "2. MISSING", steps=steps)
    assert ok
    assert checklist.unfinished_features() == ("2. The player picks a speed.",)


def test_a_complete_review_costs_nothing(project):
    steps = propose(FakeLLM(SPEC))[0]
    (ok, _), llm = build(project, write("check.py", OK), "done", DONE,
                         steps=steps)
    assert ok and len(llm.seen) == 3


@pytest.mark.parametrize("independent", [True, False])
def test_the_summary_does_not_claim_everything(capsys, independent):
    from agentchanti.cli_display import CLIDisplay
    found = Evidence(independent, "k", "d", unfinished=("2. A speed.",))
    assert "2. A speed." in found.log_line()
    CLIDisplay("x").finish(success=True, evidence=found)
    out = capsys.readouterr().out
    assert "not finished" in out and "completed successfully" not in out


def test_a_mocking_contract_is_asked_for_again(project, monkeypatch):
    from agentchanti.orchestrator import acceptance_seed as seed
    good = ("import unittest\nfrom game import Game\n\n"
            "class T(unittest.TestCase):\n    def test_a(self):\n"
            "        g = Game(5, 5)\n        g.tick()\n"
            "        self.assertEqual(g.score, 0)\n"
            "        self.assertEqual(g.head, (3, 2))\n")
    replies, extras = ["from unittest import mock\n" + good, good], []

    def generate(*a, extra="", **kw):
        extras.append(extra)
        return replies.pop(0)
    monkeypatch.setattr(seed, "_generate", generate)
    assert seed.seed_acceptance_tests("make a game", str(project), object(),
                                      "python")
    assert "may not replace" in extras[1]


@pytest.mark.parametrize("result,tried", [
    ("exit: failure\nCommand timed out after 120 seconds.", 0),
    ("exit: failure\nRan 0 tests in 0.000s\n\nNO TESTS RAN", 1)])
def test_a_hanging_suite_is_not_run_again(project, result, tried):
    from types import SimpleNamespace
    (project / "tests").mkdir()
    (project / "tests" / "test_a.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n"
        "    def test_a(self):\n        pass\n")
    ran = []
    tools = SimpleNamespace(execute_all=lambda calls: ran.append(calls) or [
        SimpleNamespace(content="exit: success\nRan 1 test in 0.0s\n\nOK")])
    step = SimpleNamespace(verify_cmd="python -m unittest -p x.py")
    checklist._run_the_tests(step, result, tools, str(project))
    assert len(ran) == tried


def test_a_build_that_only_talks_is_asked_once_more(project):
    steps = propose(FakeLLM(SPEC))[0]
    (ok, _), llm = build(project, "I will build it now.",
                         write("check.py", OK), "done", DONE, steps=steps)
    assert ok and "Nothing has been built" in str(llm.seen[1][0][-1].content)
    steps = propose(FakeLLM(SPEC))[0]
    (ok, why), _ = build(project, "I will.", "I will.", steps=steps)
    assert not ok and "wrote no files" in why


def test_writing_broken_python_says_so(project):
    from agentchanti.agent_tools import AgentTools
    from agentchanti.executor import Executor
    tools = AgentTools(str(project), executor=Executor())
    assert "not valid Python" in tools._tool_write_file("a.py", 'x = 1\n"\n')
    assert (project / "a.py").exists()
    assert "WARNING" not in tools._tool_write_file("b.py", "x = 1\n")


def test_a_review_that_names_no_item_is_asked_for_again(project):
    skip = "SKIP: request requires extensive manual analysis of the program."
    steps = propose(FakeLLM(SPEC))[0]
    (ok, _), llm = build(project, write("check.py", OK), "done", skip, DONE,
                         steps=steps)
    assert ok and not llm.replies
    assert "2. The player picks a speed." in str(llm.seen[3][0][-1].content)
    assert checklist.unfinished_features() == ()
    steps = propose(FakeLLM(SPEC))[0]
    (ok, _), _ = build(project, write("check.py", OK), "done", skip, skip,
                       steps=steps)
    assert ok and len(checklist.unfinished_features()) == 3
