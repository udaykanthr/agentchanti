"""Use a finished pygame program for a few seconds and see if it crashes.

Measured 2027-01-02, one round on the latest code. A snake game started, passed
its tests, and crashed at its first game over, because `game_over_sound` was
None. A Pac-Man passed its own 30 tests and crashed in the middle of a long
game. Both runs reported success: starting a program shows its first screen and
nothing after it.

Random keys and clicks, in copies of the project, so that a high score written
while playing never reaches it. Only a crash inside the project's own code is a
finding, or a screen that hardly changes in any session although the program
reads movement keys: in the next round a snake waited for a `start()` that
nothing called, and never moved. A program that closes, hangs or cannot be played here says nothing,
and nothing is claimed about whether a game is fun or its speed is right.
Pygame only: pressing keys needs the toolkit.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile

log = logging.getLogger(__name__)

SECONDS = 12
SESSIONS = 3
_PYGAME_RE = re.compile(r"^\s*(?:import|from)\s+pygame\b", re.MULTILINE)
_MOVES_RE = re.compile(r"\bK_(?:UP|DOWN|LEFT|RIGHT|[wasd])\b")
# Missing from the copy, or from this machine, rather than wrong in the code.
_NOT_THE_CODE_RE = re.compile(
    r"^(?:ModuleNotFoundError|ImportError|MemoryError|"
    r"pygame\.error: .*(?:audio|mixer|video|display|driver|renderer|opengl))",
    re.MULTILINE | re.IGNORECASE)


def play_problem(executor, root: str, entry: str, files: dict) -> str:
    """The crash that using the program causes, or "". Never raises."""
    from ..snapshot import MAX_BYTES, MAX_FILES, _candidates
    from .pipeline import _is_test_file
    if not any(_PYGAME_RE.search(str(source)) for path, source in files.items()
               if path.endswith(".py") and not _is_test_file(path)):
        return ""
    top = os.path.realpath(tempfile.mkdtemp(prefix="agentchanti-play-"))
    try:
        names, size = _candidates(root)
        if len(names) > MAX_FILES or size > MAX_BYTES:
            return ""
        copies = [os.path.join(top, str(i)) for i in range(SESSIONS)]
        for copy in copies:
            for name in names:
                target = os.path.join(copy, name)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(os.path.join(root, name), target)
        driver = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "play_driver.py")
        quoted = " ".join(f'"{copy}"' for copy in copies)
        ok, out = executor.run_command(
            f'python "{driver}" {SECONDS} "{entry}" {quoted}',
            timeout=SECONDS + 45)
        out = (out or "").replace("\r", "")
        if not ok and "SCREEN HARDLY CHANGED" in out and any(
                _MOVES_RE.search(str(source)) for path, source in files.items()
                if path.endswith(".py") and not _is_test_file(path)):
            return (f"`{entry}` starts, but cannot be played. In {SESSIONS} "
                    f"sessions of {SECONDS} seconds each, movement keys, Enter, "
                    "Space and clicks at random places almost never changed "
                    "the screen. Find out why nothing moves: for example a "
                    "state that is never set to running, a method nobody "
                    "calls, a key that is not read, or a time in milliseconds "
                    "used as seconds.")
        # The driver is in every traceback; a file of the project must be too.
        if (ok or "Traceback" not in out or top not in out
                or _NOT_THE_CODE_RE.search(out)):
            return ""
        # From the project's first frame on: the driver is not theirs to fix.
        out = "Traceback" + "".join(
            out.rsplit("Traceback", 1)[-1].partition("\n")[:2]) + "  File \"" + (
            out[out.index(top):])
        for copy in copies:
            out = out.replace(copy + os.sep, "").replace(copy + "/", "")
        return (f"`{entry}` starts, but crashes while it is being used. Random "
                f"keys and clicks caused this:\n{out[-2500:]}")
    except Exception as exc:                 # a check must not stop a run
        log.debug("[PlayCheck] could not run (%s: %s)", type(exc).__name__, exc)
        return ""
    finally:
        shutil.rmtree(top, ignore_errors=True)
