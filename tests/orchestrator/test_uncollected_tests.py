"""A check that finds none of the tests there are (uncollected_tests.py)."""
import pytest

from agentchanti.agent_tools import NO_TESTS_MARKER, AgentTools
from agentchanti.executor import Executor
from agentchanti.llm.chat_types import ChatResponse, ToolCall
from agentchanti.orchestrator import checklist
from agentchanti.orchestrator import gate_integrity as gi
from agentchanti.orchestrator.agent_loop import (gate_proven_not_measuring,
                                                 run_agent_loop)
from agentchanti.orchestrator.plan_step import PlanStep, shallow_gate_reason
from agentchanti.orchestrator.uncollected_tests import (collecting_commands,
                                                        written_tests)

UNIT = ("import unittest\nclass T(unittest.TestCase):\n"
        "    def test_a(self):\n        self.assertEqual({}, 1)\n")
MISSES = 'python -m unittest discover -s tests -p "*nothing.py"'


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "tests").mkdir(parents=True)
    monkeypatch.chdir(root)
    monkeypatch.setattr("agentchanti.snapshot.project_data_dir",
                        lambda root=".": str(tmp_path / "data"))
    checklist.reset()
    gi.reset_gate_verdicts()
    gi.reset_repairs()
    yield root
    checklist.reset()
    gi.reset_gate_verdicts()
    gi.reset_repairs()


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def supports_tools(self):
        return True

    def chat(self, messages, tools=None):
        self.seen.append(list(messages))
        reply = self.replies.pop(0) if self.replies else "done"
        return (reply if isinstance(reply, ChatResponse)
                else ChatResponse(text=reply))


def write(path, content):
    return ChatResponse(text="", tool_calls=[ToolCall(
        name="write_file", arguments={"path": path, "content": content},
        id=path)])


def build(llm, verify):
    step = PlanStep(id="1.1", step_type="CODE", index=0, verify_cmd=verify)
    step.checklist = {"stage": 1, "stages": 1, "items": [1], "spec": "x"}
    executor = Executor()
    checklist._run = checklist._Run()
    result = checklist.run_build_step(
        llm, AgentTools(project_root=".", executor=executor), step, "Build",
        "a game", executor)
    return step, result


# ── Finding them ─────────────────────────────────────────────────────────

def test_only_files_with_a_test_count(project):
    (project / "tests" / "__init__.py").write_text("")
    (project / "tests" / "test_empty.py").write_text("x = 1\n")
    (project / "tests" / "test_game.py").write_text(UNIT.format(1))
    (project / "game.test.js").write_text("test('a', () => {})")
    assert written_tests(".") == ["tests/test_game.py"]


@pytest.mark.parametrize("cmd, tests, expected", [
    (MISSES, ["tests/test_a.py"],
     'python -m unittest discover -s "tests"'),
    (MISSES, ["tests/a_test.py"],
     'python -m unittest discover -s "tests" -p "*test*.py"'),
    # The root also holds the generated contract, so files are named.
    ("python -m unittest discover -p x.py", ["test_a.py"],
     'python -m unittest "test_a.py"'),
    ("cd app && python -m unittest", ["app/tests/test_a.py"],
     'cd app && python -m unittest discover -s "tests"'),
])
def test_the_command_that_finds_them(cmd, tests, expected):
    assert collecting_commands(cmd, tests)[0][1] == expected


@pytest.mark.parametrize("cmd, tests", [
    ("npm test", ["tests/test_a.py"]),
    ("python -m unittest && npm run build", ["tests/test_a.py"]),
    ("cd app && python -m unittest", ["tests/test_a.py"]),
    (MISSES, []),
    (None, ["tests/test_a.py"]),
])
def test_no_command_is_invented(cmd, tests):
    assert collecting_commands(cmd, tests) == []


# ── The checklist build ──────────────────────────────────────────────────

def test_a_check_that_misses_passing_tests_is_replaced(project):
    llm = FakeLLM(write("tests/test_game.py", UNIT.format(1)), "built", "ok")
    step, (ok, _) = build(llm, MISSES)
    assert ok
    assert step.verify_cmd == 'python -m unittest discover -s "tests"'
    assert not any("check fails" in str(m.content) for m in llm.seen[-1])


def test_bare_functions_are_run_with_pytest(project):
    llm = FakeLLM(write("tests/test_game.py", "def test_a():\n    pass\n"),
                  "built", "ok")
    step, (ok, _) = build(llm, MISSES)
    assert ok and "pytest" in step.verify_cmd


def test_failing_tests_still_fail_the_build(project):
    llm = FakeLLM(write("tests/test_game.py", UNIT.format(2)), "built", "ok")
    step, (ok, info) = build(llm, MISSES)
    assert not ok and "2 != 1" in info
    assert not gate_proven_not_measuring(info)
    assert checklist.should_fall_back()


def test_tests_nothing_can_collect_do_not_convict(project):
    (project / "check.py").write_text(
        "print('Ran 0 tests in 0.0s')\nprint('NO TESTS RAN')\nraise SystemExit(5)")
    llm = FakeLLM(write("tests/test_game.py", UNIT.format(1)), "built", "ok")
    _, (ok, info) = build(llm, "python check.py unittest")
    assert not ok and gate_proven_not_measuring(info)


def test_a_build_without_tests_gets_recovery_but_is_kept(project):
    llm = FakeLLM(write("game.py", "x = 1\n"), "built", "ok")
    _, (ok, info) = build(llm, MISSES)
    assert not ok and not gate_proven_not_measuring(info)
    assert not checklist.should_fall_back()
    assert (project / "game.py").exists()
    # Recovery then added a test that fails: a real verdict.
    (project / "tests" / "nothing.py").write_text(UNIT.format(2))
    assert checklist.should_fall_back()


def test_the_end_of_the_run_says_where_the_first_build_went(project):
    (project / "game.py").write_text("x = 1\n")
    assert checklist.set_aside_notice() == ""
    checklist._run = checklist._Run()
    assert checklist.set_aside(".")
    assert "set-aside" in checklist.set_aside_notice()
    checklist.reset()
    assert checklist.set_aside_notice() == ""


# ── The ordinary loop ────────────────────────────────────────────────────

def test_the_loop_adopts_a_check_that_finds_its_tests(project):
    llm = FakeLLM(write("tests/test_game.py", UNIT.format(1)))
    ok, _ = run_agent_loop(
        llm, AgentTools(project_root=".", executor=Executor()),
        "write tests", "a game", verify_cmd=MISSES, max_turns=3)
    assert ok and len(llm.seen) == 1


def test_the_loop_shows_the_failure_the_check_was_hiding(project):
    llm = FakeLLM(write("tests/test_game.py", UNIT.format(2)))
    ok, _ = run_agent_loop(
        llm, AgentTools(project_root=".", executor=Executor()),
        "write tests", "a game", verify_cmd=MISSES, max_turns=3)
    assert not ok
    assert any("2 != 1" in str(m.content) for m in llm.seen[1])


def test_another_steps_tests_do_not_satisfy_this_one(project):
    (project / "tests" / "test_old.py").write_text(UNIT.format(1))
    llm = FakeLLM(write("game.py", "x = 1\n"))
    ok, _ = run_agent_loop(
        llm, AgentTools(project_root=".", executor=Executor()),
        "write the game", "a game", verify_cmd=MISSES, max_turns=3)
    assert not ok


def test_an_empty_run_is_a_stall_only_when_there_were_tests():
    empty = f"exit: FAILED\nRan 0 tests in 0.0s\n{NO_TESTS_MARKER}"
    for misses, stalled in ((False, False), (True, True)):
        gi.reset_gate_verdicts()
        seen = [gi.observe_gate_verdict("t", empty, d, misses_tests=misses)
                for d in "abc"]
        assert bool(seen[-1]) is stalled


# ── Checks that only prove the import ────────────────────────────────────

@pytest.mark.parametrize("cmd", [
    """python -c "import main; assert hasattr(main, '__name__')" """,
    'python -c "from g import start, run; '
    'assert callable(start) and callable(run)"',
])
def test_a_check_that_only_proves_the_import_is_weak(cmd):
    assert shallow_gate_reason(cmd)


@pytest.mark.parametrize("cmd", [
    'python -c "import main; assert callable(main.run)"',
    """python -c "import main; assert hasattr(main, 'Game')" """,
    'python -c "from g import f; assert callable(f); assert f(2) == 4"',
    'python -c "from g import f; assert callable(f) and f(2) == 4"',
])
def test_a_check_that_can_fail_is_not(cmd):
    assert shallow_gate_reason(cmd) is None


# ── Evidence that went missing ───────────────────────────────────────────

def test_a_moved_contract_is_put_back(project, tmp_path):
    """`move test_acceptance_contract.py tests\\` lost a run its evidence."""
    import os
    from types import SimpleNamespace

    from agentchanti.orchestrator import acceptance_seed as seed
    written = tmp_path / "contract"
    written.mkdir()
    (written / seed.SEED_BASENAME).write_text(UNIT.format(1))
    checklist._run = checklist._Run()
    checklist._run.contract = SimpleNamespace(join=lambda: None)
    checklist._run.contract_dir = str(written)
    try:
        assert checklist._install_contract(".") == seed.SEED_BASENAME
        contract = project / seed.SEED_BASENAME
        before = contract.read_bytes()
        contract.rename(project / "tests" / seed.SEED_BASENAME)
        seed.restore_seeded_contract(os.getcwd())
        assert contract.read_bytes() == before
    finally:
        seed.reset_contract_repairs()


def test_a_build_that_only_lacks_evidence_is_kept():
    checklist._run = checklist._Run()
    assert checklist.should_fall_back()
    checklist.only_unverified()
    assert not checklist.should_fall_back()


@pytest.mark.parametrize("module", ["orchestrator/cli.py", "api.py"])
def test_both_entry_points_say_so(module):
    """A missing call is the defect, which only the source can show."""
    import agentchanti
    from pathlib import Path
    src = (Path(agentchanti.__file__).parent / module).read_text("utf-8")
    after = src.split("nothing outside this run's own output verified it")[-1]
    assert "only_unverified()" in after[:400]


def test_a_build_without_tests_is_told_to_write_them(project):
    llm = FakeLLM(write("game.py", "x = 1\n"), "built", "ok")
    _, (_, info) = build(llm, MISSES)
    assert "has no tests yet" in info
    assert any("has no tests yet" in str(m.content) for m in llm.seen[-1])


# ── Checks that hold more than a check ───────────────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("`pytest` in repository root (no additional frameworks needed).", "pytest"),
    ("Run `npm test`", "npm test"),
    ("```bash\ncargo test\n```", "cargo test"),
    ("python -m unittest", "python -m unittest"),
])
def test_a_remark_is_not_part_of_the_command(text, expected):
    assert checklist._command(text) == expected


@pytest.mark.parametrize("cmd, expected", [
    ('pytest -q && if [ "$?" -eq 0 ]; then echo "All tests passed"; fi',
     "pytest -q"),
    ('python -m unittest discover -s tests -p "*.py" && python main.py',
     'python -m unittest discover -s tests -p "*.py"'),
    ("cd app && npm run build && npm test && echo ok",
     "cd app && npm run build && npm test"),
    ("cd site && python manage.py test", None),
    ("python run_tests.py && python -m unittest", None),
    ("python main.py", None),
    ("cd app && python main.py", None),
    ("python main.py --self-test && python -m unittest", None),
    ('python -c "print(1 && 2)" && npm test', None),
])
def test_only_the_parts_that_check_something_are_kept(cmd, expected):
    assert checklist._only_checks(cmd, "a game") == (expected or cmd)


def test_a_command_the_user_wrote_is_left_alone():
    cmd = "python -m unittest && python main.py"
    assert checklist._only_checks(cmd, f"Build x. Test with {cmd}") == cmd


def test_bare_pytest_runs_from_the_project_folder():
    """It does not put the folder on the path, so imports failed."""
    assert all(c.startswith("python -m ") for _, c in
               collecting_commands("pytest -q", ["tests/test_a.py"]))


@pytest.mark.parametrize("check", ["python -m unittest", "pytest"])
def test_the_contract_cannot_fail_the_check(project, check):
    from agentchanti.orchestrator import acceptance_seed as seed
    (project / "tests" / "__init__.py").write_text("")
    (project / seed.SEED_BASENAME).write_text(
        "# agentchanti:acceptance-seed task=a body=b\n" + UNIT.format(2))
    llm = FakeLLM(write("tests/test_game.py", UNIT.format(1)), "built", "ok")
    step, (ok, info) = build(llm, check)
    assert ok, info
    assert "tests" in step.verify_cmd


@pytest.mark.parametrize("expected, discard", [(1, False), (2, True)])
def test_a_broken_check_is_settled_by_the_tests(project, expected, discard):
    checklist._run = checklist._Run()
    checklist._run.silent_check = "no_such_tool_xyz --all"
    (project / "tests" / "test_game.py").write_text(UNIT.format(expected))
    assert checklist.should_fall_back() is discard


# ── The stages after the build, and the restart ──────────────────────────

def test_a_whole_folder_run_leaves_the_contract_out(project):
    from agentchanti.orchestrator import acceptance_seed as seed
    from agentchanti.orchestrator.agent_loop import verify_cmd_for_language
    assert seed.without_contract("python -m pytest") == "python -m pytest"
    (project / seed.SEED_BASENAME).write_text(
        "# agentchanti:acceptance-seed task=a body=b\n" + UNIT.format(2))
    (project / "tests" / "test_game.py").write_text(UNIT.format(1))
    for cmd in (seed.without_contract("python -m pytest"),
                verify_cmd_for_language("python", ".")):
        ok, out = Executor().run_command(cmd)
        assert ok and "1 passed" in out
    assert seed.without_contract("npm test") == "npm test"
    # A test the user wrote under that name is theirs, and is run.
    (project / seed.SEED_BASENAME).write_text(UNIT.format(2))
    assert seed.without_contract("python -m pytest") == "python -m pytest"


def test_bulk_tests_use_it():
    import inspect

    from agentchanti.orchestrator import pipeline
    src = inspect.getsource(pipeline.run_bulk_test_execution_and_fix)
    assert src.index("without_contract(base_cmd") < src.index(
        "executor.run_command(base_cmd")


@pytest.mark.parametrize("before", [None, b'{"old": 1}'])
def test_notes_about_a_removed_build_go_with_it(project, before):
    notes = project / ".agentchanti" / "knowledge.json"
    notes.parent.mkdir()
    if before:
        notes.write_bytes(before)
    checklist._run = checklist._Run()
    checklist.remember(str(notes))
    notes.write_text('{"fact": "snake/ already exists"}')
    (project / "game.py").write_text("x = 1\n")
    assert checklist.set_aside(".")
    assert (notes.read_bytes() if notes.exists() else None) == before


def test_the_place_is_named_even_if_the_second_run_crashes(monkeypatch, capsys):
    from agentchanti.orchestrator import cli

    def runs():
        yield checklist.FALLBACK
        raise RuntimeError("boom")
    it = runs()
    monkeypatch.setattr(cli, "_main_impl", lambda: next(it))
    monkeypatch.setattr(checklist, "reset", lambda: None)
    monkeypatch.setattr(checklist, "_set_aside_at", "C:/kept/here")
    with pytest.raises(RuntimeError):
        cli.main()
    assert "C:/kept/here" in capsys.readouterr().out


def test_done_is_refused_after_a_restart():
    import inspect

    from agentchanti.orchestrator import cli
    src = inspect.getsource(cli._main_impl)
    done = src[src.index('if "==DONE==" in plan:'):]
    done = done[:done.index("Planner signalled ==DONE==")]
    assert done.count("set_aside_notice()") == 2 and "return 1" in done
    assert "memory" not in done.split("_contradiction = ")[1][:200]
