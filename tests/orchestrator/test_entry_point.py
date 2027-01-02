"""A run must not succeed without a program to start (entry_point.py)."""
from types import SimpleNamespace

import pytest
from test_checklist import (OK, SPEC, FakeLLM, build, project,  # noqa: F401
                            propose, write)

from agentchanti.executor import Executor
from agentchanti.orchestrator import acceptance_seed as seed
from agentchanti.orchestrator import checklist, smoke_test
from agentchanti.orchestrator import entry_point as ep
from agentchanti.orchestrator.memory import FileMemory

# The measured interface, shortened.
CLASH = ("- **Entry file**: `snake_game.py` – when run, launches the game.\n"
         "- **Core logic module**:\n  `snake_game/core.py` with SnakeGame")
GAME = "def main():\n    print('hi')\n\nif __name__ == '__main__':\n    main()\n"
NAMED = SPEC.replace("INTERFACE: main.py;", "INTERFACE: Entry file: `main.py`;")
TEST = "import unittest\nclass T(unittest.TestCase):\n    def test_a(self): pass\n"


@pytest.mark.parametrize("text,entry,clash", [
    (CLASH, "snake_game.py", "snake_game.py"),
    ("Entry point:\n`src/main.py` runs it. Logic: src/core.py", "src/main.py", ""),
    ("game.py has class Game", "", ""),
    ("Entry file: main.py; snake_game/core.py", "main.py", ""),
])
def test_what_the_interface_names(text, entry, clash):
    assert (ep.declared_entry(text), ep.name_clash(text)) == (entry, clash)


@pytest.mark.parametrize("source,nothing", [
    ('"""Main module."""\nfrom . import main\n', True),
    ('""\n', True), ("", True),
    ("WIDTH = 5\ndef run():\n    pass\n", True),
    (GAME, False),
    ("from game import run\nrun()\n", False),
    ("app = Flask(__name__)\n", False),
    ("@app.command()\ndef go():\n    pass\n", False),
    ("while True:\n    pass\n", False),
    ("def broken(:\n", False),
])
def test_a_file_that_starts_nothing(source, nothing):
    assert ep.does_nothing(source) is nothing


@pytest.mark.parametrize("files,entry", [
    ({"src/main.py": '""\n', "src/__init__.py": ""}, "src/main.py"),
    ({"src/main.py": "class G: pass\ndef run():\n    G()\n"}, "src/main.py"),
    ({"main.py": "def add(a, b):\n    return a + b\n"}, ""),
    ({"main.py": "def run(path):\n    pass\n"}, ""),
    ({"main.py": "def main(): pass\n",
      "pyproject.toml": '[project.scripts]\nx = "main:main"\n'}, ""),
    ({"game.py": "def run(): pass\n"}, ""),
    ({"main.py": GAME}, ""),
])
def test_without_a_promise_only_a_plain_case_counts(files, entry):
    assert ep.unfinished_entry(files) == entry


# ── The checklist ────────────────────────────────────────────────────────

def test_items_numbered_with_a_colon_are_read():
    text = SPEC
    for n in "123":
        text = text.replace(f"\n{n}. ", f"\n{n}: ")
    assert sorted(checklist.parse(text)["features"]) == [1, 2, 3]


@pytest.mark.parametrize("mark", ["- ", "* ", "• ", "", "**1** "])
def test_items_without_numbers_are_read(mark):
    text = SPEC
    for n in "123":
        text = text.replace(f"\n{n}. ", "\n" + mark)
    found = checklist.parse(text)["features"]
    assert sorted(found) == [1, 2, 3] and "picks a speed" in found[2]


@pytest.mark.parametrize("first", [
    "I can't tell what is in the project. Could you tell me?",
    SPEC.replace("INTERFACE: main.py; game.py",
                 "INTERFACE: Entry file: game.py; game/core.py"),
])
def test_a_reply_that_cannot_be_built_is_asked_for_again(first):
    llm = FakeLLM(first, NAMED)
    steps, _ = propose(llm)
    assert steps and len(llm.seen) == 2
    assert checklist.promised_entry() == "main.py"
    # The correction stays in the conversation the build continues.
    assert checklist._run.messages[-1].content == NAMED.strip() or NAMED in str(
        checklist._run.messages[-1].content)


def test_a_clash_repeated_is_still_built_from():
    bad = SPEC.replace("main.py; game.py", "Entry file: game.py; game/core.py")
    assert propose(FakeLLM(bad, "no")) is not None


def test_a_pytest_check_never_collects_the_contract(project):
    spec = SPEC.replace("python -m unittest discover -s tests", "pytest -q")
    steps, _ = propose(FakeLLM(spec))
    assert steps[0].verify_cmd == f"pytest -q --ignore={seed.SEED_BASENAME}"
    (project / seed.SEED_BASENAME).write_text(TEST)      # the user's own
    steps, _ = propose(FakeLLM(spec))
    assert steps[0].verify_cmd == "pytest -q"


def test_a_build_without_its_entry_file_is_sent_back(project):
    steps = propose(FakeLLM(NAMED))[0]
    (ok, _), llm, *_ = build(
        project, write("check.py", OK), "done", "all reachable",
        write("main.py", GAME), "done", steps=steps)
    assert ok and (project / "main.py").is_file()
    assert "`main.py` does not exist" in str(llm.seen[3][0][-1].content)


def test_another_name_that_starts_it_is_accepted(project):
    steps = propose(FakeLLM(NAMED))[0]
    (ok, _), *_ = build(
        project, write("check.py", OK), write("play.py", GAME, "2"),
        "done", "all reachable", steps=steps)
    assert ok and checklist.promised_entry() == "play.py"


def test_an_entry_file_that_only_imports_is_sent_back(project):
    steps = propose(FakeLLM(NAMED))[0]
    (ok, _), llm, *_ = build(
        project, write("check.py", OK), write("main.py", "import play\n", "2"),
        write("play.py", GAME, "3"), "done", "all reachable",
        write("main.py", GAME, "4"), "done", steps=steps)
    assert ok and checklist.promised_entry() == "main.py"
    asked = str(llm.seen[5][0][-1].content)
    assert "`play.py` does start the program" in asked and not llm.replies


def test_the_launch_check_repairs_the_promised_file(project, monkeypatch):
    files = {"main.py": "import play\n", "play.py": GAME}
    propose(FakeLLM(NAMED))
    ok, _, calls = smoke(files, monkeypatch, GAME)
    assert ok and len(calls) == 1
    ok, _, calls = smoke(files, monkeypatch)        # still does nothing
    assert ok and len(calls) == 1


# ── The launch check ─────────────────────────────────────────────────────

def smoke(files, monkeypatch, repair=None, before=frozenset()):
    memory = FileMemory()
    memory._files_at_start = before
    memory.update(files)
    for name, content in files.items():
        with open(name, "w") as fh:
            fh.write(content)
    calls = []

    def recover(*a, **kw):
        calls.append(kw)
        if repair:
            with open("main.py", "w") as fh:
                fh.write(repair)
        return True, "VERDICT: done"                # not believed
    monkeypatch.setattr(
        "agentchanti.orchestrator.agent_loop.run_recovery_loop", recover)
    monkeypatch.setattr(
        "agentchanti.orchestrator.agent_loop.agent_loop_enabled",
        lambda *a: True)
    monkeypatch.setattr(smoke_test, "_launch", lambda ex, cmd: (True, cmd))
    ok, why = smoke_test.run_smoke_verification(
        memory, Executor(), SimpleNamespace(llm_client=object()), None,
        "make a game", "python")
    return ok, why, calls


def test_a_promised_entry_is_repaired_or_the_run_fails(project, monkeypatch):
    propose(FakeLLM(NAMED))
    ok, why, calls = smoke({"game.py": "class Game: pass\n"}, monkeypatch)
    assert not ok and "does not exist" in why and len(calls) == 1
    ok, _, calls = smoke({"game.py": "class Game: pass\n"}, monkeypatch, GAME)
    assert ok and len(calls) == 1


def test_a_planned_run_with_an_empty_main_fails(project, monkeypatch):
    assert not smoke({"main.py": '""\n'}, monkeypatch)[0]
    assert smoke({"main.py": '""\n'}, monkeypatch, GAME)[0]
    # Functions nothing calls are repaired, but may be meant as a library.
    ok, _, calls = smoke({"main.py": "def run(): pass\n"}, monkeypatch)
    assert ok and calls


@pytest.mark.parametrize("before", [None, frozenset({"main.py"})])
def test_a_file_of_the_users_is_left_alone(project, monkeypatch, before):
    ok, _, calls = smoke({"main.py": "def run(): pass\n"}, monkeypatch,
                         before=before)
    assert ok and not calls


def test_the_refusal_says_where_an_entry_file_can_go(project):
    from agentchanti.agent_tools import AgentTools
    from agentchanti.llm.chat_types import ToolCall
    (project / "snake_game").mkdir()
    (project / "snake_game" / "core.py").write_text("x = 1\n")
    said = AgentTools(str(project), executor=Executor()).execute(ToolCall(
        name="write_file", id="1",
        arguments={"path": "snake_game.py", "content": "x = 1\n"}))
    assert "snake_game/__main__.py" in said and "test_<name>" not in said


def test_a_contract_that_hung_gets_less_time(project):
    limits = []
    hangs = SimpleNamespace(run_command=lambda cmd, timeout, cwd=None: (
        limits.append(timeout), (False, "Command timed out after 180 seconds."))[1])
    seed.reset_contract_repairs()
    seed._run_contract(hangs, ".")
    seed._run_contract(hangs, str(project))          # the same file
    seed.reset_contract_repairs()
    seed._run_contract(hangs, ".")
    seed.reset_contract_repairs()
    assert limits == [180, 60, 180]


# ── Starting it ──────────────────────────────────────────────────────────

# A stand-in toolkit, so the tests need no display.
CLOSES = "import arcade\n\ndef start():\n    pass\n\nif __name__ == '__main__':\n    start()\n"
STAYS = CLOSES.replace("    pass", "    import time; time.sleep(30)")


@pytest.mark.parametrize("source,toolkit,said", [
    (CLOSES, True, "closes by itself"),
    (STAYS, True, ""),
    (GAME, False, ""),                                  # a tool may finish
    ("from nowhere_game import G\nG()\n", False, "No module named"),
])
def test_what_starting_it_shows(project, source, toolkit, said):
    if toolkit:
        (project / "arcade.py").write_text("")
    (project / "main.py").write_text(source)
    found = smoke_test.launch_problem(Executor(), ".", "main.py")
    assert (said in found) if said else found == ""


def test_a_crash_goes_back_to_the_model_that_built_it(project):
    steps = propose(FakeLLM(NAMED))[0]
    (ok, _), llm = build(
        project, write("check.py", OK),
        write("main.py", "from snake_game import G\nG()\n", "2"), "done",
        "1. main.py\n2. main.py\n3. main.py",
        write("snake_game.py", "def G(): print('hi')\n", "3"), "done",
        steps=steps)
    assert ok and not llm.replies
    assert "No module named 'snake_game'" in str(llm.seen[4][0][-1].content)


def test_a_class_nothing_starts_is_unfinished():
    source = "class Game:\n    def run(self):\n        pass\n"
    assert ep.unfinished_entry({"src/main.py": source}) == "src/main.py"
    assert ep.unfinished_entry({"src/main.py": source.replace(
        "run(self)", "run(self, screen)")}) == ""


def test_a_launch_no_edit_can_fix_gets_one_repair_with_tools(
        project, monkeypatch):
    launches = iter([(False, "Traceback\nModuleNotFoundError: No module "
                             "named 'game'"), (True, smoke_test._RUNNING)])
    monkeypatch.setattr(smoke_test, "_attempt_fix", lambda *a, **kw: [])
    monkeypatch.setattr(smoke_test, "_dependency_named_by", lambda *a: None)
    memory = FileMemory()
    memory.update({"main.py": GAME})
    calls = []
    monkeypatch.setattr(
        "agentchanti.orchestrator.agent_loop.run_recovery_loop",
        lambda *a, **kw: calls.append(kw) or (True, ""))
    monkeypatch.setattr(
        "agentchanti.orchestrator.agent_loop.agent_loop_enabled",
        lambda *a: True)
    monkeypatch.setattr(smoke_test, "_launch", lambda ex, cmd: next(launches))
    ok, _ = smoke_test.run_smoke_verification(
        memory, Executor(), SimpleNamespace(llm_client=object()), None,
        "make a game", "python")
    assert ok and len(calls) == 1


@pytest.mark.parametrize("path", [
    "tests/__init__.py", "game/__init__.py", "tests/helpers.py"])
def test_a_test_package_is_never_the_program(path):
    guarded = "if __name__ == '__main__':\n    print(1)\n"
    assert smoke_test.find_python_entrypoint({path: guarded}) is None
    assert smoke_test.find_python_entrypoint(
        {path: guarded, "app.py": guarded}) == "app.py"


def test_an_edit_that_changed_nothing_is_not_repeated(project, monkeypatch):
    crash = (False, "Traceback\nAttributeError: 'Game' has no loop")
    launches = iter([crash, crash, (True, smoke_test._RUNNING)])
    edits, repairs = [], []
    monkeypatch.setattr(smoke_test, "_attempt_fix",
                        lambda *a, **kw: edits.append(1) or ["main.py"])
    monkeypatch.setattr(smoke_test, "_repair_launch",
                        lambda *a, **kw: repairs.append(1) or True)
    monkeypatch.setattr(smoke_test, "_dependency_named_by", lambda *a: None)
    monkeypatch.setattr(smoke_test, "_launch", lambda ex, cmd: next(launches))
    memory = FileMemory()
    memory.update({"main.py": GAME})
    ok, _ = smoke_test.run_smoke_verification(
        memory, Executor(), SimpleNamespace(llm_client=object()), None,
        "make a game", "python")
    assert ok and (len(edits), len(repairs)) == (1, 1)
