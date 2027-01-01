"""A test command that runs none of the tests that are there.

`empty_suite_reason` says an empty collection proves nothing either way. This
asks the next question: are there tests it should have found? If so the
command is the defect, and a command that does find them is the better check.

Measured 2027-01-01: a check whose pattern matched no file stayed red through
two fix rounds, ten recovery turns and ten escalated ones, and then a build
with nine passing tests was thrown away. Python only: elsewhere a runner that
finds nothing is often misconfigured, which recovery can fix.
"""
from __future__ import annotations

import os
import posixpath
import re
from typing import Iterable

from ..paths import norm_rel_path

_RUNNER_RE = re.compile(
    r"^(?P<cd>\s*cd\s+(?:/d\s+)?(?P<dir>\"[^\"]+\"|[^\s&\"]+)\s*&&\s*)?"
    r"(?:(?P<py>(?:\"[^\"]+\"|[^\s&|;\"]+)\s+-m\s+)(?:unittest|pytest)|pytest)\b"
    r"[^&|;<>]*$", re.IGNORECASE)


def ran_no_tests(result: str) -> bool:
    """Whether a `run_command` result says no test was collected."""
    from ..agent_tools import NO_TESTS_MARKER
    return NO_TESTS_MARKER in (result or "")


def _has_tests(root: str, rel: str) -> bool:
    if not rel.endswith(".py"):
        return False                 # its runner's config may be at fault
    from .ghost import _python_test_counts
    try:
        with open(os.path.join(root, rel), encoding="utf-8") as fh:
            visible, pytest_only = _python_test_counts(fh.read())
    except (OSError, UnicodeDecodeError):
        return False
    return visible > 0 or pytest_only > 0


def written_tests(root: str, among: "Iterable[str] | None" = None) -> list:
    """Test files in the project that hold a test, except seeded contracts.

    *among* limits it to files a step wrote, since another step's tests say
    nothing about this one.
    """
    from ..snapshot import _candidates
    from .acceptance_seed import seed_state
    from .pipeline import _is_test_file
    names = _candidates(root)[0] if among is None else among
    found = []
    for name in sorted({norm_rel_path(str(n).replace("\\", "/"))
                        for n in names}):
        path = os.path.join(root, name)
        if (_is_test_file(name) and os.path.isfile(path)
                and seed_state(path) is None and _has_tests(root, name)):
            found.append(name)
    return found


def collecting_commands(cmd: "str | None", tests: list,
                        root: str = ".") -> list:
    """`(reason, command)` pairs that should collect *tests*, best first."""
    match = _RUNNER_RE.match(cmd or "")
    tests = [t for t in tests if t.endswith(".py")]
    if not match or not tests:
        return []
    base = (match["dir"] or "").strip('"').replace("\\", "/")
    base = norm_rel_path(base).rstrip("/")
    if base:
        if not all(t.startswith(base + "/") for t in tests):
            return []
        tests = [t[len(base) + 1:] for t in tests]
    prefix = (match["cd"] or "") + (match["py"] or "python -m ")
    tops = {posixpath.dirname(t) for t in tests}
    folder = posixpath.commonpath(tests) if len(tests) > 1 else tops.pop()
    if folder in tests:
        folder = posixpath.dirname(folder)
    files = " ".join(f'"{t}"' for t in tests)
    if folder:
        pattern = ("" if all(posixpath.basename(t).startswith("test")
                             for t in tests) else ' -p "*test*.py"')
        unit = f'unittest discover -s "{folder}"{pattern}'
    else:
        unit = f"unittest {files}"       # the root also holds the contract
    from .ghost import needs_pytest_runner
    bare = False
    for test in tests:
        try:
            with open(os.path.join(root, base, test), encoding="utf-8") as fh:
                bare = bare or needs_pytest_runner(fh.read())
        except (OSError, UnicodeDecodeError):
            pass
    runs = [unit, f"pytest -q {files}"]
    if bare:                             # unittest would skip some of them
        runs.reverse()
    return [("collects-the-tests", prefix + run) for run in runs
            if prefix + run != cmd]
