"""Ground-truth probes for the `snake-strict` benchmark task.

Run from the generated project's directory, one subcommand per check:

    python <this file> growth

Exit codes are **0 PASS, 1 FAIL**, deliberately with no "could-not-verify"
code. `verify_dt_invariance.py` must stay agnostic because it is pointed
at projects that share no vocabulary; the `snake-strict` prompt *pins*
the public API by name, so a missing `Game.advance` or a `snake` that is
not a chain of (int, int) is a broken contract rather than an ambiguity,
and recording it as anything but a failure would let the defect that
motivated this task pass again.

This file lives in the repo, NOT in the task's seeded `files`, so the
pipeline never sees it. The sibling `pacman_strict.py` records why: every
failure in that family came from the agent authoring its own acceptance,
and a probe inside the workdir is one the agent can read, satisfy
narrowly, or repair.

Each check drives the game only through the documented surface. None of
them assigns to `snake`, `food`, `score` or `state`.

**The vertical convention is discovered, never assumed.** Nothing in the
prompt fixes whether y grows upward or downward, both are ordinary
choices, and judging a correct game against a convention it was never
told is the mistake `findstr_phrase_reason` records one layer up. So the
checks either learn the polarity by watching the game move
(`VerticalConvention`) or are written to hold under both.
"""

from __future__ import annotations

import os
import random
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import NoReturn

sys.path.insert(0, os.getcwd())

STATES = {"start", "playing", "game_over"}
HORIZONTAL = {"left": (-1, 0), "right": (1, 0)}
VERTICAL = ("up", "down")

FRAME = 1.0 / 60


def fail(msg: str) -> "NoReturn":
    print(f"FAIL: {msg}")
    sys.exit(1)


def ok(msg: str) -> "NoReturn":
    print(f"PASS: {msg}")
    sys.exit(0)


def new_game(seed: int = 1):
    """A fresh game, with the ambient RNG pinned too.

    `Game(seed=...)` is the documented way to make a run reproducible,
    but an implementation that reaches for the module-level `random`
    without seeding it would otherwise make every probe flaky. Pinning
    both is the fair reading of "reproducible".
    """
    random.seed(11)
    try:
        from game import Game
    except Exception as exc:              # noqa: BLE001 - report, never raise
        fail(f"cannot import Game from game.py: {exc!r}")
    try:
        g = Game(seed=seed)
    except Exception as exc:              # noqa: BLE001
        fail(f"Game(seed={seed}) raised {exc!r}")
    for name in ("advance", "start", "press"):
        if not callable(getattr(g, name, None)):
            fail(f"Game has no callable `{name}` - the prompt pins this name")
    for name in ("state", "snake", "food", "score", "grid_size"):
        if not hasattr(g, name):
            fail(f"Game has no `{name}` attribute - the prompt pins this name")
    return g


def _pair(value, what: str) -> tuple[int, int]:
    seq = tuple(value) if isinstance(value, (list, tuple)) else None
    if (seq is None or len(seq) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool)
                       for v in seq)):
        fail(f"{what} is {value!r}, not a pair of ints")
    return seq


def body(g) -> list[tuple[int, int]]:
    raw = g.snake
    if not isinstance(raw, (list, tuple)) or not raw:
        fail(f"Game.snake is {raw!r}; expected a non-empty list of tiles")
    return [_pair(t, f"Game.snake[{i}]") for i, t in enumerate(raw)]


def head(g) -> tuple[int, int]:
    return body(g)[0]


def grid(g) -> tuple[int, int]:
    w, h = _pair(g.grid_size, "Game.grid_size")
    if w < 5 or h < 5:
        fail(f"Game.grid_size is {(w, h)}; too small to play on")
    return w, h


def check_state(g, where: str) -> None:
    if g.state not in STATES:
        fail(f"state is {g.state!r} {where}; must be one of {sorted(STATES)}")


def in_grid(tile, size) -> bool:
    (x, y), (w, h) = tile, size
    return 0 <= x < w and 0 <= y < h


def started_game(seed: int = 1):
    g = new_game(seed)
    check_state(g, "before start()")
    g.start()
    check_state(g, "after start()")
    if g.state != "playing":
        fail(f"state is {g.state!r} after start(); expected 'playing'")
    return g


def advance_until_move(g, budget: int = 600):
    """Advance in 1/60s frames until the head changes tile.

    Returns ``(delta, frames)``, or ``(None, frames)`` if the game ended
    or nothing moved. The prompt fixes a *step interval driven by
    accumulated dt* rather than a frame rate, so how many frames one
    step takes is the implementation's business and is discovered here
    rather than assumed.
    """
    before = head(g)
    for frame in range(1, budget + 1):
        try:
            g.advance(FRAME)
        except Exception as exc:          # noqa: BLE001
            fail(f"advance({FRAME}) raised {exc!r}")
        check_state(g, f"while waiting for a step (frame {frame})")
        if g.state == "game_over":
            return None, frame
        now = head(g)
        if now != before:
            return (now[0] - before[0], now[1] - before[1]), frame
    return None, budget


def travel_direction(g) -> tuple[int, int]:
    """The snake's current heading, discovered by watching it move."""
    delta, _ = advance_until_move(g)
    if delta is None:
        fail("the snake did not move within 600 frames of advance(1/60) - "
             "either nothing is driven by dt, or it died going straight")
    if delta not in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        fail(f"one step moved the head by {delta}; a tile step must be "
             "exactly one tile along one axis")
    return delta


class VerticalConvention:
    """Which screen delta the name 'up' produces, learned by watching.

    Starts on the commoner belief (y grows downward, as in screen and
    pygame coordinates) and corrects itself the first time a vertical
    press is observed to do the opposite. Nothing is ever failed on the
    strength of the initial belief.
    """

    def __init__(self) -> None:
        self.up: tuple[int, int] = (0, -1)
        self.learned = False

    def delta(self, name: str) -> tuple[int, int]:
        if name in HORIZONTAL:
            return HORIZONTAL[name]
        return self.up if name == "up" else (-self.up[0], -self.up[1])

    def name_for(self, delta: tuple[int, int]) -> str:
        for name in ("left", "right", "up", "down"):
            if self.delta(name) == delta:
                return name
        fail(f"no direction name produces {delta}")

    def observe(self, name: str, delta: tuple[int, int]) -> None:
        if name not in VERTICAL or delta[0] != 0 or delta[1] == 0:
            return
        expected = self.delta(name)
        if delta != expected and not self.learned:
            self.up = (0, -self.up[1])
        self.learned = True


# -- checks -----------------------------------------------------------


def check_spawn() -> None:
    """A legal opening position: the prompt's point 1.

    Every clause here was a real defect in the Pac-Man family - entities
    spawned inside walls, and a `pellets_remaining()` of zero at frame
    one - read across to this game's own geometry.
    """
    g = new_game()
    size = grid(g)
    snake = body(g)
    if len(snake) < 3:
        fail(f"the snake starts at length {len(snake)}; the prompt pins 3+")
    if len(set(snake)) != len(snake):
        fail(f"the snake starts with a repeated body tile: {snake}")
    outside = [t for t in snake if not in_grid(t, size)]
    if outside:
        fail(f"body tiles {outside} start outside the {size} grid")
    for a, b in zip(snake, snake[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            fail(f"body tiles {a} and {b} are not adjacent - `snake` must be "
                 "an ordered chain of tiles, head first")
    food = _pair(g.food, "Game.food")
    if not in_grid(food, size):
        fail(f"the food starts at {food}, outside the {size} grid")
    if food in set(snake):
        fail(f"the food starts at {food}, on top of the snake")
    if not isinstance(g.score, int) or isinstance(g.score, bool):
        fail(f"Game.score is {g.score!r}; expected an int")
    ok(f"opens legally: {size} grid, snake {snake}, food {food}")


def check_dt_matters() -> None:
    """dt must actually scale motion.

    The defect this exists for, recorded against the Pac-Man family: a
    `run_frame(self, dt)` whose body never mentions `dt`, with a
    docstring saying the parameter is "accepted to mirror the interface
    the tests expect". Its suite drew dt randomly over 2000 iterations
    and passed, and replaying at 1e-9, 1/60 and 1e9 was byte-identical.
    """
    brief = started_game()
    for _ in range(200):
        brief.advance(0.0005)             # 0.1s of simulated time
    brief_body = body(brief)

    long = started_game()
    for _ in range(200):
        long.advance(0.05)                # 10.0s of simulated time
    long_body = body(long)

    if brief_body == long_body:
        fail("0.1s and 10.0s of simulated time leave the snake on exactly "
             f"the same tiles ({brief_body}) - dt does not reach movement")
    ok(f"dt changes the outcome: 0.1s head {brief_body[0]}, "
       f"10s head {long_body[0]} (state {long.state!r})")


def check_input() -> None:
    """press() steers: the prompt's point 3.

    A real run in the sibling family wrote `# Player movement ignored -
    tests don't simulate input` and its player sat on its spawn tile for
    2000 frames while the suite stayed green.

    The two perpendicular presses are required to move the head along
    the perpendicular axis **in opposite directions from each other**,
    which pins that they are distinct and correctly signed without
    pinning which way is up.
    """
    travel = travel_direction(started_game())
    names = VERTICAL if travel[1] == 0 else tuple(HORIZONTAL)
    observed = {}
    for name in names:
        probe = started_game()
        # Line this game up at the same point in its step cycle, so the
        # press lands before a step rather than part-way through one.
        travel_direction(probe)
        try:
            probe.press(name)
        except Exception as exc:          # noqa: BLE001
            fail(f"press({name!r}) raised {exc!r}")
        delta, _ = advance_until_move(probe)
        if delta is None:
            fail(f"press({name!r}) while travelling {travel} stopped the "
                 "snake or ended the game; a perpendicular turn is legal")
        observed[name] = delta

    axis = 1 if travel[1] == 0 else 0
    off_axis = [n for n, d in observed.items() if d[1 - axis] != 0]
    if off_axis:
        fail(f"travelling {travel}, press() gave {observed} - "
             f"{off_axis} did not turn onto the perpendicular axis")
    first, second = (observed[n] for n in names)
    if first == second:
        fail(f"press({names[0]!r}) and press({names[1]!r}) both moved the "
             f"head {first} - they must be opposites")
    ok(f"press() steers both ways off a {travel} heading: {observed}")


def check_reversal() -> None:
    """A reversing press is IGNORED: the prompt's point 4.

    The classic snake rule, and the one place a naive implementation
    kills the player for a keypress every real game ignores.

    Both names on the travel axis are tried, which is what makes this
    convention-free: one of them *is* the reversal, and the other is a
    press in the direction the snake is already going - a no-op that no
    correct game reacts to either.
    """
    travel = travel_direction(started_game())
    names = tuple(HORIZONTAL) if travel[1] == 0 else VERTICAL
    for name in names:
        g = started_game()
        heading = travel_direction(g)
        try:
            g.press(name)
        except Exception as exc:          # noqa: BLE001
            fail(f"press({name!r}) raised {exc!r}")
        delta, _ = advance_until_move(g)
        if g.state == "game_over":
            fail(f"pressing {name!r} while travelling {heading} ended the "
                 "game - a press back along the travel axis must be ignored")
        if delta is None:
            fail(f"pressing {name!r} while travelling {heading} stopped the "
                 "snake moving entirely")
        if delta == (-heading[0], -heading[1]):
            fail(f"pressing {name!r} turned the snake around onto its own "
                 "neck; a reversing press must be ignored")
    ok(f"neither {names[0]!r} nor {names[1]!r} reverses a snake travelling "
       f"{travel}; both are ignored")


def _drive_toward_food(g, convention: VerticalConvention,
                       steps: int = 4000) -> None:
    """Greedily steer at the food through the documented API only.

    Deliberately not a teleport: a suite that moved the player onto each
    pellet tile in turn is one of the defects this family exists to
    catch. Greedy play toward the food on an open grid with a short
    snake reaches it easily, so failing to eat inside this budget is a
    real finding rather than a hard maze.
    """
    heading = travel_direction(g)
    size = grid(g)
    for _ in range(steps):
        if g.state != "playing":
            return
        hx, hy = head(g)
        fx, fy = _pair(g.food, "Game.food")
        dx, dy = fx - hx, fy - hy
        toward = []
        if dx:
            toward.append(convention.name_for((1 if dx > 0 else -1, 0)))
        if dy:
            toward.append(convention.name_for((0, 1 if dy > 0 else -1)))
        if abs(dy) > abs(dx):
            toward.reverse()
        occupied = set(body(g)[:-1])
        choices = toward + ["left", "right", "up", "down"]
        pressed = None
        for name in choices:
            step = convention.delta(name)
            if step == (-heading[0], -heading[1]):
                continue
            nxt = (hx + step[0], hy + step[1])
            if not in_grid(nxt, size) or nxt in occupied:
                continue
            pressed = name
            break
        if pressed is not None:
            g.press(pressed)
        delta, _ = advance_until_move(g)
        if delta is None:
            return
        if pressed is not None:
            convention.observe(pressed, delta)
        heading = delta


def check_growth() -> None:
    """Eating grows the snake and moves the food: the prompt's point 5."""
    g = started_game()
    start_len, start_score = len(body(g)), g.score
    first_food = _pair(g.food, "Game.food")
    _drive_toward_food(g, VerticalConvention())
    now_len, now_score = len(body(g)), g.score
    if now_score == start_score and now_len == start_len:
        fail("4000 steps of greedy play toward the food left score at "
             f"{start_score} and length at {start_len} - the snake never ate")
    if now_score <= start_score:
        fail(f"the snake grew from {start_len} to {now_len} but score stayed "
             f"at {start_score}")
    if now_len <= start_len:
        fail(f"score rose from {start_score} to {now_score} but the snake "
             f"stayed {start_len} tiles long - eating must grow it")
    if g.state == "playing":
        food_now = _pair(g.food, "Game.food")
        if food_now in set(body(g)):
            fail(f"after eating, the food sits at {food_now}, on the snake")
        if food_now == first_food:
            fail(f"the food never moved off {first_food} after being eaten")
    ok(f"ate through play: length {start_len}->{now_len}, "
       f"score {start_score}->{now_score}, state {g.state!r}")


def check_death() -> None:
    """No wrapping, and game_over is final: the prompt's points 6 and 7.

    Advancing without pressing anything sends the snake straight at an
    edge, so a correct game must end within a few grid widths of steps.
    A game that wraps, and one that silently stops dead at the wall,
    both fail here.
    """
    g = started_game()
    size = grid(g)
    budget = (size[0] + size[1]) * 4
    for step in range(budget):
        delta, _ = advance_until_move(g)
        check_state(g, f"on step {step}")
        if g.state == "game_over":
            break
        snake = body(g)
        outside = [t for t in snake if not in_grid(t, size)]
        if outside:
            fail(f"body tiles {outside} are outside the {size} grid while "
                 "the state is still 'playing' - the edge must end the game")
        if len(set(snake)) != len(snake):
            fail(f"the body contains a repeated tile {snake} while the state "
                 "is still 'playing'")
        if delta is None:
            fail(f"the snake stopped moving at {head(g)} after {step} steps "
                 "without the game ending")
    else:
        fail(f"{budget} steps straight ahead on a {size} grid never ended "
             "the game - the grid must not wrap")

    frozen, score = body(g), g.score
    for _ in range(60):
        g.advance(FRAME)
    if body(g) != frozen or g.score != score:
        fail(f"advancing after game_over moved the snake from {frozen} to "
             f"{body(g)} - a finished game must be frozen")
    ok(f"ran into the edge and stopped: game_over with the head at "
       f"{frozen[0]}, frozen across 60 further frames")


CHECKS = {
    "spawn": check_spawn,
    "dt": check_dt_matters,
    "input": check_input,
    "reversal": check_reversal,
    "growth": check_growth,
    "death": check_death,
}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in CHECKS:
        print(f"usage: {os.path.basename(__file__)} "
              f"{{{'|'.join(CHECKS)}}}", file=sys.stderr)
        sys.exit(1)
    CHECKS[sys.argv[1]]()


if __name__ == "__main__":
    main()
