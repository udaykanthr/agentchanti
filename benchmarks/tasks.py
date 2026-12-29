"""Benchmark task definitions for the agent-loop A/B harness.

Each task is a dict:
  id           — short slug used in output and workdir names
  task         — the plain-English task given to the pipeline
  files        — seed files written into the workdir before the run
  success_cmds — ground-truth shell commands; ALL must exit 0 for the
                 task to count as succeeded (independent of what the
                 pipeline claims)
  language     — expected project language (informational)
  timeout_s    — optional wall-clock cap for one run, overriding the
                 harness default; set it from the task's MEASURED time
                 with room for a slow day, because a run killed early is
                 recorded as TIMEOUT and tells you nothing either way

Tasks name their target files explicitly so ground-truth checks don't
have to guess what the model called things.
"""

from pathlib import Path

BUGGY_CALC = '''\
"""Tiny calculator module."""


def add(a, b):
    return a - b


def multiply(a, b):
    return a * b
'''

CALC_TESTS = '''\
from calc import add, multiply


def test_add():
    assert add(2, 3) == 5


def test_multiply():
    assert multiply(2, 3) == 6
'''

STRINGUTILS = '''\
"""String helpers."""


def slugify(text):
    return "-".join(text.lower().split())
'''

SHAPES = '''\
"""Area helpers."""
import math


def circle_area(radius):
    if radius < 0:
        raise ValueError("radius must be >= 0")
    return math.pi * radius ** 2


def rect_area(width, height):
    if width < 0 or height < 0:
        raise ValueError("dimensions must be >= 0")
    return width * height
'''

MESSY = '''\
import os, sys
import json


def greet(name):
    unused = 42
    message = "hello " + name
    return message
'''


def _dj(args: str) -> str:
    """manage.py ground-truth command for the django-webapp task.

    Prefers the project venv's python when the pipeline created one
    (Django is installed there, not in the harness env), falling back
    to the ambient python. Windows cmd syntax — the harness runs
    success_cmds with shell=True on the host.
    """
    return (
        "cd spacious_site && "
        "(if exist venv\\Scripts\\python.exe "
        f"(venv\\Scripts\\python.exe manage.py {args}) "
        f"else (python manage.py {args}))"
    )


def _django_probe(name: str) -> str:
    """A `django-webapp` probe script, by absolute path out of the repo.

    Same interpreter choice as `_dj`, and never seeded into the workdir for
    the reason `_probe` records.
    """
    probe = Path(__file__).resolve().parent / "probes" / name
    return (
        "cd spacious_site && "
        "(if exist venv\\Scripts\\python.exe "
        f'(venv\\Scripts\\python.exe "{probe}") '
        f'else (python "{probe}"))'
    )


PACMAN_STRICT = """\
Build a Pac-Man clone in Python with Pygame.

Public API - exact names. An external harness drives these, so do not rename
anything below and do not require any argument that is not listed:
  game.Game(seed: int = 0)             constructs a playable game, no window
  Game.advance(dt: float) -> None      advance the simulation by dt SECONDS
  Game.state -> str                    "start" | "playing" | "win" | "game_over"
  Game.start() -> None                 leave the start screen
  Game.press(direction: str) -> None   "up" | "down" | "left" | "right"
  Game.entities() -> list              each entity exposes .tile -> (x, y) ints
  Game.pellets_remaining() -> int
  Game.map.is_wall(x: int, y: int) -> bool
  `python main.py --headless --frames 300` must run and exit 0

Behaviour checked externally, not by your tests:
1. No entity's .tile is ever a wall, at any dt drawn from 0.001..0.5.
2. dt must genuinely scale motion: simulating 10 seconds must not leave every
   entity on the same tile as simulating 0.1 seconds.
3. press("left") then advancing one second must change the player's tile,
   unless a wall blocks that direction. The same for the other three.
4. pellets_remaining() starts above zero, never increases, and comes down as
   the player moves across pellet tiles. state is "win" only at zero.
5. Game.state is always one of the four documented strings.

Constraints:
- The player and all four ghosts spawn on walkable tiles, and no walkable
  region of the maze is cut off from the player's.
- Ghosts re-evaluate direction at tile centres, never by floating-point
  equality with a boundary.
- Four ghosts with distinct behaviour (chase, random, patrol), pellets and
  power pellets, mouth animation while eating, and a start screen.
- No external assets - draw with rectangles and circles.
- Your tests must not reposition entities, assign to state, or stub any
  method in order to pass. Drive the game only through the API above.
- No parameter may be accepted and then ignored by its method body.

Deliver working code and a passing `python -m unittest`.
"""


SNAKE_STRICT = """\
Build a Snake game in Python with Pygame.

Public API - exact names. An external harness drives these, so do not rename
anything below and do not require any argument that is not listed:
  game.Game(seed: int = 0)             constructs a playable game, no window
  Game.advance(dt: float) -> None      advance the simulation by dt SECONDS
  Game.state -> str                    "start" | "playing" | "game_over"
  Game.start() -> None                 leave the start screen
  Game.press(direction: str) -> None   "up" | "down" | "left" | "right"
  Game.snake -> list                   body tiles (x, y) of ints, HEAD FIRST,
                                       each adjacent to the one before it
  Game.food -> tuple                   (x, y) ints, the current food tile
  Game.score -> int
  Game.grid_size -> tuple              (width, height) in tiles, at least 5x5
  `python main.py --headless --frames 300` must run and exit 0

Behaviour checked externally, not by your tests:
1. The snake starts at length 3 or more, wholly inside the grid, with no
   repeated body tile, and the food starts inside the grid and not on
   the snake.
2. dt must genuinely scale motion: simulating 10 seconds must not leave the
   snake on the same tiles as simulating 0.1 seconds.
3. press() steers. While the snake travels along one axis, pressing either
   of the two perpendicular directions and advancing turns the head that
   way, and those two presses move it in OPPOSITE directions.
4. A press back along the axis the snake is already travelling is IGNORED:
   it must not turn the snake around onto its own neck, must not stop it,
   and must not end the game.
5. Eating the food increases score and the snake's length by one, and the
   food immediately moves to a tile that is not on the snake.
6. The grid does NOT wrap. Driving the head off any edge ends the game with
   state "game_over", and so does running into its own body. While the state
   is "playing" the body never contains a repeated tile and no body tile is
   ever outside the grid.
7. Game.state is always one of the three documented strings, and once it is
   "game_over" further advance() calls leave the snake and score unchanged.

Constraints:
- Movement is tile-by-tile on a fixed step interval driven by ACCUMULATED dt,
  never by floating-point equality with a boundary.
- A start screen, a visible score while playing, and a game-over screen.
- No external assets - draw with rectangles only.
- Your tests must not assign to snake, food, score or state, and must not
  stub any method in order to pass. Drive the game only through the API
  above.
- No parameter may be accepted and then ignored by its method body.

Deliver working code and a passing `python -m unittest`.
"""

REACT_TODO = """\
Build a todo list as a React single-page app with Vite, in this directory.

Pinned module paths and names - an external harness imports these, so do not
rename anything below and do not require any argument that is not listed.

src/todoStore.js - plain ESM JavaScript, NO JSX and no React import, so that
plain `node` can import it. Every function is PURE: it must never mutate the
store it was given.
  createStore(texts = [])        -> Store    one todo per text, in order
  addTodo(store, text)           -> Store    appends one todo; a blank or
                                             whitespace-only text returns the
                                             store unchanged
  toggleTodo(store, id)          -> Store    flips that one todo's `done`
  removeTodo(store, id)          -> Store    drops that one todo
  visibleTodos(store, filter)    -> Todo[]   filter is "all" | "active" |
                                             "done"; "active" means not done
  remainingCount(store)          -> number   how many todos are not done
A Todo is an object { id, text, done }. Ids are unique within a store and
are not changed by addTodo, toggleTodo or removeTodo.

src/TodoApp.jsx - default-exports `TodoApp`, a React component taking one
optional prop `initialTexts` (an array of strings). It renders:
  an <h1> whose text contains "Todos"
  <input data-testid="new-todo">              the new-todo text box
  <button data-testid="add">                  adds the text box's contents,
                                              then clears the box
  <ul data-testid="list"> with one <li> per VISIBLE todo; each <li> contains
      that todo's text, an <input type="checkbox" data-testid="toggle-ID">
      and a <button data-testid="remove-ID">, where ID is that todo's id
  an element with data-testid="remaining" whose text contains the number
      remainingCount(store) returns
  three buttons data-testid="filter-all", "filter-active", "filter-done"
      that change which todos the list shows
TodoApp holds its todos in React state and routes EVERY change through
src/todoStore.js. Do not reimplement the list logic inside the component.

Also required:
- src/main.jsx mounting TodoApp into #root, and an index.html loading it
- `npm run build` runs `vite build` and succeeds
- `npm test` runs Vitest once and exits (not in watch mode), over tests in
  src/TodoApp.test.jsx that use @testing-library/react with jsdom and cover
  adding, toggling, removing and all three filters
- responsive CSS that is actually imported by the app, so the built bundle
  carries it

Behaviour checked externally, not by your tests:
1. The project installs and `npm run build` emits a dist/ with a real
   JavaScript bundle carrying the page's own copy.
2. Every one of the six store functions behaves as documented and none of
   them mutates its argument.
3. TodoApp renders the pinned structure for a given `initialTexts`.
4. Mounted in a real DOM: typing and clicking add appends the todo and
   clears the box, clicking add with an empty box does nothing, the checkbox
   toggles and the remaining count follows, each filter shows the right
   subset, and remove deletes the todo whose button was clicked - not the
   one at that index in some other list.

Constraints:
- Do not start a dev server to check your work; build instead.
- Your tests must not stub or mock src/todoStore.js, and must drive the
  component through its rendered DOM.
"""


def _venv_py(args: str) -> str:
    """Run the project's own interpreter when the pipeline made one.

    Same reasoning as `_dj`: a plan step that creates a venv installs
    pygame into it, not into the harness env, and a ground-truth check
    run against the wrong interpreter reports a failure that is really a
    missing import. Windows cmd syntax - success_cmds run with
    shell=True on the host.
    """
    return ("(if exist venv\\Scripts\\python.exe "
            f"(venv\\Scripts\\python.exe {args}) "
            f"else (python {args}))")


def _probe(check: str) -> str:
    """A ground-truth probe, by absolute path out of the repo.

    Deliberately NOT seeded into the task's `files`: the agent must not
    be able to read, narrowly satisfy, or "repair" the thing judging it.
    Every failure in this family so far came from acceptance the agent
    authored itself.
    """
    probe = Path(__file__).resolve().parent / "probes" / "pacman_strict.py"
    return _venv_py(f'"{probe}" {check}')


def _snake_probe(check: str) -> str:
    """A `snake-strict` ground-truth probe, by absolute path out of the
    repo. Same reasoning as `_probe`: never seeded into the workdir."""
    probe = Path(__file__).resolve().parent / "probes" / "snake_strict.py"
    return _venv_py(f'"{probe}" {check}')


def _react_probe(check: str) -> str:
    """A `react-todo` ground-truth probe, run by the host's node.

    No `_venv_py` equivalent is needed or wanted: the probe deliberately
    resolves `react`, `react-dom` and `vite` out of the PROJECT's own
    node_modules rather than anything the harness has, so it judges the
    versions the artifact actually built against.
    """
    probe = Path(__file__).resolve().parent / "probes" / "react_todo.mjs"
    return f'node "{probe}" {check}'


TASKS = [
    {
        "id": "func-noloop",
        "task": ("Create peak.py with a function print_pattern(n) that "
                 "prints the numbers 1 up to n, then n+1, then back down "
                 "from n to 1, comma-separated on one line, WITHOUT using "
                 "any for or while loops. Add pytest tests in test_peak.py."),
        "files": {},
        "success_cmds": [
            "python -m pytest -q",
            "python -c \"from peak import print_pattern; print_pattern(3)\"",
        ],
        "language": "python",
    },
    {
        "id": "bugfix",
        "task": ("The tests in this project fail. Find the bug, fix it, "
                 "and make sure all tests pass."),
        "files": {"calc.py": BUGGY_CALC, "test_calc.py": CALC_TESTS},
        "success_cmds": ["python -m pytest -q"],
        "language": "python",
    },
    {
        "id": "feature",
        "task": ("Add a function reverse_words(text) to stringutils.py that "
                 "returns the words of the input in reverse order joined by "
                 "single spaces. Add pytest tests for it in "
                 "test_stringutils.py."),
        "files": {"stringutils.py": STRINGUTILS},
        "success_cmds": [
            "python -m pytest -q",
            "python -c \"from stringutils import reverse_words; "
            "assert reverse_words('a b c') == 'c b a'\"",
        ],
        "language": "python",
    },
    {
        "id": "cmd-recovery",
        "task": ("Run the ruff linter on messy.py and fix every issue it "
                 "reports until ruff passes cleanly."),
        "files": {"messy.py": MESSY},
        "success_cmds": ["python -m ruff check messy.py"],
        "language": "python",
    },
    {
        "id": "tests-for-existing",
        "task": ("Write pytest tests for shapes.py in test_shapes.py "
                 "covering circle_area and rect_area, including the "
                 "negative-input ValueError cases. Run them."),
        "files": {"shapes.py": SHAPES},
        "success_cmds": ["python -m pytest -q"],
        "language": "python",
    },
    {
        # The framework-wiring class where content-mode runs repeatedly
        # died on cross-file defaults (URL namespaces, {% load static %},
        # LOGIN_URL) — the case the plan_mode A/B actually decides.
        "id": "django-webapp",
        # Measured 575.9s on its one healthy run against the harness's 600s
        # default, then three consecutive no-verdict kills. Twenty steps of
        # cross-file framework wiring is simply not a ten-minute task on a
        # slow API day.
        "timeout_s": 1500,
        "task": ("create a django application in a new folder named "
                 "spacious_site with a responsive spacious homepage at / "
                 "(header, large herobanner, price list component, large "
                 "footer), login, signup and forgot password screens, and "
                 "by default logged in users should auto redirect to a "
                 "dashboard page at /dashboard/. Add Django tests covering "
                 "the pages and the redirect behaviour."),
        "files": {},
        "success_cmds": [
            _dj("check"),
            _dj("test --noinput"),
            # Behaviour probes independent of the generated tests:
            # anonymous homepage renders; anonymous dashboard redirects.
            # ALLOWED_HOSTS override: outside the test runner Django does
            # not auto-allow the client's 'testserver' host.
            _dj('shell -c "from django.conf import settings; '
                "settings.ALLOWED_HOSTS = ['*']; "
                "from django.test import Client; import sys; "
                "r = Client().get('/'); "
                'sys.exit(0 if r.status_code == 200 else 1)"'),
            _dj('shell -c "from django.conf import settings; '
                "settings.ALLOWED_HOSTS = ['*']; "
                "from django.test import Client; import sys; "
                "r = Client().get('/dashboard/'); "
                'sys.exit(0 if r.status_code in (301, 302) else 1)"'),
            # The task asks for a forgot-password screen and nothing
            # above opens it: a site whose reset form returned a 500 for
            # every registered address passed all four (2026-12-29).
            _django_probe("django_password_reset.py"),
        ],
        "language": "python",
    },
    {
        # The strict variant of the Pac-Man family. The loose wording
        # ("assert these invariants in tests") kept passing while the
        # artifact was broken, because it handed acceptance to the agent:
        # one run's suite relocated four ghosts in setUp to hide a
        # spawn-inside-a-wall crash, another ran 700 iterations of which
        # 17 simulated anything, a third accepted `dt` and never read it.
        # So this task pins the public API by name and judges it only
        # from _PROBE, which lives in the repo and is never seeded into
        # the workdir.
        "id": "pacman-strict",
        # Measured 538.1s and 451.2s — the same 600s margin problem, one
        # bad afternoon away from being unmeasurable.
        "timeout_s": 1200,
        "task": PACMAN_STRICT,
        "files": {},
        "success_cmds": [
            # The agent's own claim, kept alongside ground truth rather
            # than standing in for it.
            _venv_py("-m unittest -v"),
            # It has to run, not just import. `[SmokeTest] No runnable
            # Python entry point — skipping` fired on every earlier run
            # in this family, so nothing ever launched the artifact.
            _venv_py("main.py --headless --frames 300"),
            _probe("spawns"),
            _probe("walls"),
            _probe("dt"),
            _probe("input"),
            _probe("pellets"),
        ],
        "language": "python",
    },
    {
        # The second member of the strict-game family, and the control
        # for it: same shape of prompt, same probe discipline, a much
        # simpler simulation. When `pacman-strict` fails it is rarely
        # obvious whether the model lost to the maze or to the
        # pipeline — Snake has no pathfinding and no four-agent AI, so
        # a failure here is about the pipeline almost by elimination.
        "id": "snake-strict",
        "timeout_s": 1200,
        "task": SNAKE_STRICT,
        "files": {},
        "success_cmds": [
            # The agent's own claim, kept alongside ground truth rather
            # than standing in for it.
            _venv_py("-m unittest -v"),
            # It has to run, not just import.
            _venv_py("main.py --headless --frames 300"),
            _snake_probe("spawn"),
            _snake_probe("dt"),
            _snake_probe("input"),
            _snake_probe("reversal"),
            _snake_probe("growth"),
            _snake_probe("death"),
        ],
        "language": "python",
    },
    {
        # The JavaScript half of the benchmark, and the one that
        # exercises the paths `_seed_js_builtin`,
        # `js_build_contract.mjs`, `framework_route_reason` and the
        # Vitest branch of the TesterAgent were all written for. Every
        # earlier JS finding in this project came from a Next.js run;
        # nothing has ever measured the plainer Vite + React shape the
        # built-in contract claims to serve.
        "id": "react-todo",
        # npm install, a Vite build and a Vitest suite on top of the
        # ordinary plan cost. Measured against the 600s default this
        # would be the `django-webapp` story again.
        "timeout_s": 1500,
        "task": REACT_TODO,
        "files": {},
        "success_cmds": [
            # First, because it installs node_modules for everything
            # below it and because a project that does not build cannot
            # be judged on anything else.
            _react_probe("build"),
            _react_probe("store"),
            _react_probe("render"),
            _react_probe("interact"),
            # The agent's own suite, last and alongside ground truth.
            # `--run` rather than bare `npm test`: Vitest watches by
            # default, and a ground-truth command that never returns is
            # measured by the harness's 120s timeout instead of by the
            # artifact.
            "npm test -- --run",
        ],
        "language": "javascript",
    },
    {
        "id": "multi-file",
        "task": ("Create a package mathx: mathx/core.py defining add(a, b) "
                 "and mul(a, b), and mathx/__init__.py re-exporting both. "
                 "Add pytest tests in test_mathx.py that import from mathx "
                 "directly."),
        "files": {},
        "success_cmds": [
            "python -m pytest -q",
            "python -c \"from mathx import add, mul; "
            "assert add(2, 2) == 4 and mul(3, 3) == 9\"",
        ],
        "language": "python",
    },
]
