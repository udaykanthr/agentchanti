"""Building from an agreed feature list (orchestrator/checklist.py)."""
import os
import sys
from types import SimpleNamespace

import pytest

from agentchanti.agent_tools import AgentTools
from agentchanti.executor import Executor
from agentchanti.llm.chat_types import ChatResponse, ToolCall
from agentchanti.orchestrator import acceptance_seed as seed
from agentchanti.orchestrator import checklist
from agentchanti.orchestrator.plan_step import PlanStep

SPEC = """LANGUAGE: Python
FEATURES:
1. A start screen offers Play and Quit.
2. The player picks a speed.
3. The high score is saved.
INTERFACE: main.py; game.py has class Game(width, height) with tick().
STAGES:
1: items 1-3
CHECK: `python -m unittest discover -s tests`
"""


class FakeLLM:
    """Replies in order; records what it was sent."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def supports_tools(self):
        return True

    def chat(self, messages, tools=None):
        self.seen.append((list(messages), tools))
        reply = self.replies.pop(0)
        if isinstance(reply, ChatResponse):
            return reply
        return ChatResponse(text=reply)


def write(path, content, id="1"):
    return ChatResponse(text="", tool_calls=[ToolCall(
        name="write_file", arguments={"path": path, "content": content},
        id=id)])


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setattr("agentchanti.snapshot.project_data_dir",
                        lambda root=".": str(tmp_path / "data"))
    checklist.reset()
    yield root
    checklist.reset()


def propose(llm, new=True, **kw):
    return checklist.propose("make a game", llm, new_project=new,
                             language="python", **kw)


# ── Reading the checklist ────────────────────────────────────────────────

def test_a_plain_checklist_becomes_one_step_with_its_check():
    steps, found = propose(FakeLLM(SPEC))
    assert [s.step_type for s in steps] == ["CODE"]
    assert steps[0].verify_cmd == "python -m unittest discover -s tests"
    assert "The player picks a speed" in steps[0].description
    assert found["language"] == "python"


@pytest.mark.parametrize("text", [
    SPEC.replace("FEATURES:", "## FEATURES").replace("CHECK:", "**CHECK:**"),
    SPEC.replace("1. A", "**1.** A").replace("INTERFACE:", "### INTERFACE:\n"),
    SPEC.replace("CHECK: `python -m unittest discover -s tests`",
                 "CHECK:\n```bash\npython -m unittest discover -s tests\n```"),
])
def test_markdown_dressing_does_not_lose_anything(text):
    found = checklist.parse(text)
    assert sorted(found["features"]) == [1, 2, 3]
    assert found["check"] == "python -m unittest discover -s tests"


@pytest.mark.parametrize("name,key", [
    ("C++", "cpp"), ("C#", "csharp"), ("Golang", "go"),
    ("TypeScript (React)", "typescript"), ("C", "c"), ("HTML", "javascript")])
def test_language_names_match_the_backends(name, key):
    found = checklist.parse(SPEC.replace("Python", name))
    assert found["language"] == key


@pytest.mark.parametrize("text,expected", [
    ("1: items 1-3\n2: items 4-6", [[1, 2, 3], [4, 5, 6]]),
    ("Stage 1: items 1, 2 and 3 - the 5 core rules\nStage 2: items 4–6",
     [[1, 2, 3], [4, 5, 6]]),
    ("1: items 1-3\n2: items 4-5", [[1, 2, 3], [4, 5, 6]]),   # 6 forgotten
    ("1: items 1-4\n2: items 3-6", [[1, 2, 3, 4], [5, 6]]),    # overlap
    ("one stage", [[1, 2, 3, 4, 5, 6]]),
    ("", [[1, 2, 3, 4, 5, 6]]),
])
def test_every_item_lands_in_exactly_one_stage(text, expected):
    assert checklist._stages(text, [1, 2, 3, 4, 5, 6]) == expected


def test_stages_become_dependent_steps():
    text = SPEC.replace("1: items 1-3", "1: items 1-2\n2: items 3")
    steps, _ = propose(FakeLLM(text))
    assert [s.id for s in steps] == ["1.1", "2.1"]
    assert steps[1].depends_on == ["1.1"]
    assert steps[1].checklist["items"] == [3]


@pytest.mark.parametrize("reply", [
    "SKIP: this is a bug fix", "**SKIP:** a question", "", "Sure! Here goes."])
def test_a_declined_or_unusable_reply_plans_as_usual(reply):
    assert propose(FakeLLM(reply, reply)) is None   # asked for once more
    assert not checklist.active()


def test_a_destructive_check_is_not_used():
    steps, _ = propose(FakeLLM(SPEC.replace(
        "`python -m unittest discover -s tests`",
        "python -m unittest & taskkill /f /im python.exe")))
    assert steps[0].verify_cmd is None


def test_the_step_survives_a_checkpoint():
    steps, _ = propose(FakeLLM(SPEC))
    assert PlanStep.from_dict(steps[0].to_dict()).checklist == \
        steps[0].checklist


# ── When it applies ──────────────────────────────────────────────────────

@pytest.mark.parametrize("task,new,expected", [
    ("implement a snake game", True, True),
    ("add a search box to the list page", False, True),
    ("fix the crash when the list is empty", False, False),
    ("refactor the parser", False, False),
])
def test_only_new_projects_and_features(task, new, expected):
    cfg = SimpleNamespace(AGENT_LOOP=True)
    assert checklist.eligible(task, new, cfg, FakeLLM()) is expected


def test_not_without_the_agent_loop():
    cfg = SimpleNamespace(AGENT_LOOP=False)
    assert not checklist.eligible("build a game", True, cfg, FakeLLM())


def test_an_existing_project_is_read_with_read_only_tools(project):
    (project / "app.py").write_text("X = 1\n")
    read = ChatResponse(text="", tool_calls=[ToolCall(
        name="read_file", arguments={"path": "app.py"}, id="1")])
    llm = FakeLLM(read, SPEC)
    tools = AgentTools(str(project), executor=Executor())
    assert propose(llm, new=False, tools=tools) is not None
    offered = {d.name for d in llm.seen[0][1]}
    assert offered == {"read_file", "list_files", "search_code"}
    assert "X = 1" in llm.seen[1][0][-1].content


# ── Building ─────────────────────────────────────────────────────────────

CHECK = f'"{sys.executable}" check.py'
OK, BAD = "print('Ran 1 test')\n", "raise SystemExit('score is wrong')\n"


def build(project, *replies, steps=None, check=CHECK):
    steps = steps or propose(FakeLLM(SPEC))[0]
    steps[0].verify_cmd = check
    # Short stand-ins for a review, which has to name an item.
    llm = FakeLLM(*("1. main.py" if r in ("r", "reviewed", "all reachable")
                    else r for r in replies))
    executor = Executor()
    tools = AgentTools(str(project), executor=executor)
    return checklist.run_build_step(
        llm, tools, steps[0], steps[0].description, "make a game",
        executor), llm


def test_it_builds_reviews_and_passes_in_one_conversation(project):
    (ok, _), llm = build(project, write("check.py", OK), "built",
                         "1. main.py ...")
    assert ok
    last = [m.content or "" for m in llm.seen[-1][0]]
    assert any("INTERFACE" in t and "LANGUAGE: Python" in t for t in last)
    assert "go through FEATURES items 1, 2, 3" in last[-1]


def test_a_failing_check_goes_back_to_the_same_conversation(project):
    (ok, _), llm = build(project, write("check.py", BAD), "built", "reviewed",
                         write("check.py", OK), "fixed")
    assert ok
    assert "score is wrong" in llm.seen[3][0][-1].content


def test_an_unchanged_failure_is_not_sent_twice(project):
    timed = ("import time\nraise SystemExit("
             "f'Ran 1 test in {time.time() % 9:.3f}s')\n")
    (ok, _), llm = build(project, write("check.py", timed), "built",
                         "reviewed", "nothing I can change", "never asked")
    assert not ok and llm.replies == ["never asked"]


def test_a_check_that_never_passes_fails_the_step(project):
    (ok, error), _ = build(project, write("check.py", BAD), "built",
                           "reviewed", "I cannot fix this")
    assert not ok and "score is wrong" in error


def test_a_build_that_does_nothing_fails(project):
    (ok, error), _ = build(project, "All done!", "All done!")
    assert not ok and "no files" in error


def test_a_reply_cut_off_at_the_limit_is_not_a_finished_build(project):
    cut = ChatResponse(text="x" * 5000, stop_reason="length")
    (ok, _), llm = build(project, cut, write("check.py", OK), "b", "r")
    assert ok
    assert all(len(m.content or "") < 4000 for m in llm.seen[1][0][3:])


def test_tests_that_were_here_before_cannot_be_edited(project):
    (project / "test_old.py").write_text("original")
    steps = propose(FakeLLM(SPEC), new=False)[0]
    checklist.protect_tests(["test_old.py"])
    build(project, write("test_old.py", "weaker"), write("check.py", OK),
          "b", "r", steps=steps)
    assert (project / "test_old.py").read_text() == "original"


def test_a_later_stage_starts_a_fresh_conversation_with_the_checklist(project):
    text = SPEC.replace("1: items 1-3", "1: items 1-2\n2: items 3")
    steps = propose(FakeLLM(text))[0][1:]
    (ok, _), llm = build(project, write("check.py", OK), "b", "3. x", steps=steps)
    first = llm.seen[0][0]
    assert ok and len(first) == 2
    assert "INTERFACE" in first[1].content and "items 3" in first[1].content


# ── The independent test ─────────────────────────────────────────────────

def _contract(body):
    return ("import unittest\nclass T(unittest.TestCase):\n"
            f"    def test_it(self):\n        {body}\n")


def _seed_with(monkeypatch, body):
    def fake(task, root, client, language=None, identity_task=None):
        src = _contract(body)
        with open(os.path.join(root, seed.SEED_BASENAME), "w",
                  newline="\n") as fh:
            fh.write(seed._stamp(src, identity_task)
                     if hasattr(seed, "_stamp") else src)
    monkeypatch.setattr(seed, "seed_acceptance_tests", fake)
    monkeypatch.setattr(seed, "seed_state", lambda p: ("t", "b", "x")
                        if os.path.isfile(p) else None)


def test_the_build_cannot_see_the_test_until_it_is_done(project, monkeypatch):
    _seed_with(monkeypatch, "self.assertTrue(True)")
    steps = propose(FakeLLM(SPEC))[0]
    assert checklist.start_contract("t", str(project), FakeLLM(), "python", "t")
    checklist._run.contract.join()
    assert not (project / seed.SEED_BASENAME).exists()
    (ok, _), _ = build(project, write("check.py", OK), "b", "3. x", steps=steps)
    assert ok and (project / seed.SEED_BASENAME).exists()
    recorded = {}
    checklist.record_contract(recorded, str(project), last=True)
    from agentchanti.orchestrator.evidence import surviving_pre_existing_tests
    assert surviving_pre_existing_tests(str(project), recorded) == [
        seed.SEED_BASENAME]


def test_a_failing_generated_test_is_shown_but_does_not_convict(
        project, monkeypatch):
    _seed_with(monkeypatch, "self.assertEqual(1, 2)")
    steps = propose(FakeLLM(SPEC))[0]
    checklist.start_contract("t", str(project), FakeLLM(), "python", "t")
    (ok, _), llm = build(project, write("check.py", OK), "b", "r",
                         "The test is wrong.", steps=steps)
    assert ok
    assert "1 != 2" in llm.seen[-1][0][-1].content


def test_an_earlier_stage_does_not_reveal_it(project, monkeypatch):
    _seed_with(monkeypatch, "self.assertTrue(True)")
    propose(FakeLLM(SPEC))
    checklist.start_contract("t", str(project), FakeLLM(), "python", "t")
    checklist.record_contract({}, str(project), last=False)
    assert not (project / seed.SEED_BASENAME).exists()


def test_other_languages_use_the_shipped_contract(project):
    propose(FakeLLM(SPEC))
    assert not checklist.start_contract("t", str(project), FakeLLM(), "go", "t")


# ── Starting again ───────────────────────────────────────────────────────

def test_a_failed_new_project_is_moved_aside_not_deleted(project, tmp_path):
    (project / "prompt.txt").write_text("mine")
    from agentchanti.snapshot import take_snapshot
    propose(FakeLLM(SPEC), snapshot=take_snapshot(str(project)))
    (project / "src").mkdir()
    (project / "src" / "game.py").write_text("half built")
    (project / "prompt.txt").write_text("changed")
    assert checklist.should_fall_back()
    assert checklist.set_aside(str(project))
    assert (project / "prompt.txt").read_text() == "mine"
    assert not (project / "src" / "game.py").exists()
    kept = list((tmp_path / "data" / "set-aside").rglob("game.py"))
    assert [k.read_text() for k in kept] == ["half built"]
    # The second run must plan as usual.
    cfg = SimpleNamespace(AGENT_LOOP=True)
    assert not checklist.eligible("build a game", True, cfg, FakeLLM())
    assert not checklist.should_fall_back()


def test_no_fallback_without_a_way_to_undo(project):
    (project / "app.py").write_text("x")
    propose(FakeLLM(SPEC), new=False, snapshot=None)
    assert not checklist.should_fall_back()


def test_no_fallback_when_the_account_cannot_pay(monkeypatch):
    propose(FakeLLM(SPEC))
    monkeypatch.setattr("agentchanti.llm.base._out_of_credit", "no credit")
    assert not checklist.should_fall_back()


def test_main_runs_again_once_with_the_planner(monkeypatch):
    from agentchanti.orchestrator import cli
    results = [checklist.FALLBACK, 0]
    monkeypatch.setattr(cli, "_main_impl", lambda: results.pop(0))
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert done.value.code == 0 and results == []


def test_later_repairs_cannot_edit_the_users_tests_either(tmp_path):
    from agentchanti.orchestrator.agent_loop import build_step_tools
    from agentchanti.orchestrator.memory import FileMemory
    from agentchanti.executor import Executor
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").write_text("x = 1\n")
    edit = ToolCall(id="1", name="edit_file", arguments={
        "path": "tests/test_a.py", "old_text": "x = 1", "new_text": "x = 2"})
    checklist._run = checklist._Run()
    checklist.protect_tests(["tests/test_a.py"])
    tools = build_step_tools(Executor(), FileMemory(),
                             project_root=str(tmp_path))
    assert "ERROR" in tools.execute(edit)
    checklist.reset()                    # today's planner decides for itself
    assert checklist.protected_tests() == set()


def test_an_empty_account_stops_the_run_with_the_plain_message(project):
    """It reached the user as a traceback, from a call made before planning."""
    import inspect

    from agentchanti.llm.base import OutOfCreditError
    from agentchanti.orchestrator import cli

    class Broke:
        def chat(self, *a, **k):
            raise OutOfCreditError("no credit")
        generate_response = chat
    with pytest.raises(OutOfCreditError):
        checklist.propose("a game", Broke(), new_project=True, language=None)
    source = inspect.getsource(cli._main_impl)
    after = source[source.index("_checklist.propose("):]
    assert after.index("except OutOfCreditError") < after.index(
        "if _built_from is not None")


# ── A check written for the folder the build made ────────────────────────

@pytest.mark.parametrize("files,cmd,expected", [
    (["site/manage.py"], "python manage.py test",
     "cd site && python manage.py test"),
    (["web/package.json"], "npm test", "cd web && npm test"),
    (["manage.py", "site/manage.py"], "python manage.py test", None),
    (["a/package.json", "b/package.json"], "npm test", None),
    (["web/package.json"], "npm --prefix web test", None),
    (["web/package.json"], "cd web && npm test", None),
    (["web/node_modules/x/package.json"], "npm test", None),
    (["tests/test_a.py"], "python -m unittest discover -s tests", None),
])
def test_the_folder_is_added_only_when_the_file_is_in_one(
        project, files, cmd, expected):
    from agentchanti.orchestrator.gate_directory import in_project_folder
    for f in files:
        (project / f).parent.mkdir(parents=True, exist_ok=True)
        (project / f).write_text("")
    assert in_project_folder(cmd) == (expected or cmd)


def test_the_build_is_checked_from_the_folder_it_made(project):
    """It was told a correct build failed, and added files to please it."""
    (ok, _), llm = build(project, write("shop/check.py", OK), "built",
                         "reviewed", "never asked")
    assert ok and llm.replies == ["never asked"]
