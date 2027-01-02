"""Using a finished pygame program for a few seconds (play_check.py)."""
from types import SimpleNamespace

import pytest

from agentchanti.executor import Executor
from agentchanti.orchestrator import checklist, play_check, smoke_test
from agentchanti.orchestrator.entry_point import python_files
from agentchanti.orchestrator.memory import FileMemory

# Enough of pygame for the driver, so that the tests need no install.
FAKE = '''
import queue
error = type("error", (Exception,), {})
for i, n in enumerate("UP DOWN LEFT RIGHT w a s d RETURN SPACE r p 1 2 3".split()):
    globals()["K_" + n] = 200 + i
KEYDOWN, KEYUP, MOUSEBUTTONDOWN, MOUSEBUTTONUP = 1, 2, 3, 4
OPENGL = 2
picture = [b"0"]
class _B:
    raw = property(lambda self: picture[0])
class _S:
    get_width = get_height = lambda self: 100
    get_flags = lambda self: 0
    get_buffer = lambda self: _B()
class display:
    get_surface = staticmethod(lambda: _S())
    flip = update = staticmethod(lambda: None)
_q = queue.Queue()
class event:
    Event = staticmethod(lambda kind, values: (kind, values))
    post = staticmethod(_q.put)
'''
HEAD = "import pygame, time\nopen('highscore.txt', 'w').write('9')\n"
KEYS = HEAD + "while True:\n    kind, _ = pygame._q.get()\n    if kind == 1:\n"


@pytest.fixture
def game(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(play_check, "SECONDS", 2)
    monkeypatch.setattr(play_check, "SESSIONS", 2)
    fake = tmp_path.parent / (tmp_path.name + "-lib")
    fake.mkdir()
    (fake / "pygame.py").write_text(FAKE)
    monkeypatch.setenv("PYTHONPATH", str(fake))
    return tmp_path


def play(game, source, entry="main.py"):
    path = game / entry
    path.parent.mkdir(exist_ok=True)
    path.write_text(source)
    return play_check.play_problem(Executor(), ".", entry, python_files("."))


def test_a_crash_after_a_key_is_found(game):
    found = play(game, KEYS + "        None.play()\n")
    assert "has no attribute 'play'" in found and "main.py" in found
    assert "agentchanti-play" not in found and "play_driver" not in found
    assert "\r" not in found


def test_a_crash_inside_a_package_is_found(game):
    (game / "snake").mkdir()
    (game / "snake" / "__init__.py").write_text("")
    (game / "snake" / "rules.py").write_text("def die():\n    return 1 / 0\n")
    found = play(game, KEYS + "        from .rules import die; die()\n",
                 "snake/main.py")
    assert "ZeroDivisionError" in found


@pytest.mark.parametrize("source", [
    KEYS + "        pass\n",                            # plays on
    KEYS + "        raise SystemExit(1)\n",             # closed by a key
    HEAD + "import nothing_like_this\n",                # not the code
    HEAD + "raise pygame.error('mixer not initialized')\n",
    "print(1 / 0)\n",                                   # not a pygame program
])
def test_what_says_nothing(game, source):
    assert play(game, source) == ""


def test_the_project_is_not_touched(game):
    play(game, KEYS + "        pass\n")
    assert not (game / "highscore.txt").exists()


LOOP = (HEAD + "n = 0\nwhile True:\n    n += 1\n"
        "    pygame.picture[0] = str({shows}).encode()\n"
        "    pygame.display.flip(); time.sleep(0.01)  # pygame.{key}\n")


@pytest.mark.parametrize("shows,key,said", [
    ("min(n, 2)", "K_UP", "cannot be played"),          # a menu, then frozen
    ("n", "K_UP", ""),                                  # it moves
    ("1", "K_h", ""),                                   # a picture viewer
])
def test_a_game_in_which_nothing_moves(game, shows, key, said):
    found = play(game, LOOP.format(shows=shows, key=key))
    assert (said in found) if said else found == ""


@pytest.mark.parametrize("crashes,ok,repairs", [
    ([], True, 0), (["boom"], True, 1), (["boom", "boom"], False, 1)])
def test_a_crash_gets_one_repair_and_keeps_the_build(
        game, monkeypatch, crashes, ok, repairs):
    left, calls = list(crashes), []
    monkeypatch.setattr(play_check, "play_problem",
                        lambda *a: left.pop(0) if left else "")
    monkeypatch.setattr(smoke_test, "_launch",
                        lambda *a: (True, smoke_test._RUNNING))
    monkeypatch.setattr(smoke_test, "_repair_launch",
                        lambda *a, **kw: calls.append(1) or True)
    run = checklist._Run()
    monkeypatch.setattr(checklist, "_run", run)
    memory = FileMemory()
    memory.update({"main.py": "import pygame\nif __name__ == '__main__':\n"
                              "    print(1)\n"})
    memory._files_at_start = {"README.md"}
    done, _ = smoke_test.run_smoke_verification(
        memory, Executor(), SimpleNamespace(llm_client=object()), None,
        "make a game", "python")
    assert done is ok and len(calls) == repairs
    assert bool(checklist.kept_because()) is not ok
    assert ok or not checklist.should_fall_back()


def test_an_existing_project_is_not_played(game, monkeypatch):
    monkeypatch.setattr(play_check, "play_problem",
                        lambda *a: pytest.fail("played"))
    monkeypatch.setattr(smoke_test, "_launch",
                        lambda *a: (True, smoke_test._RUNNING))
    monkeypatch.setattr(checklist, "_run", None)
    memory = FileMemory()
    memory.update({"main.py": "if __name__ == '__main__':\n    print(1)\n"})
    memory._files_at_start = {"main.py"}
    assert smoke_test.run_smoke_verification(
        memory, Executor(), None, None, "x", "python") == (True, "")
