"""Whether the program a run built can be started at all.

Measured 2027-01-02, snake on gpt-oss:20b. The checklist named `snake_game.py`
as the entry file and `snake_game/core.py` for the logic, two claims to one
module name, so the entry file was refused. The model wrote `from . import
main` into `snake_game/main.py`, the tests of the logic passed, the launch
check found nothing to launch and skipped, and the run reported success with
no game in the folder. In the same batch a planned run shipped an empty
`src/main.py`, and another a game whose `run()` nothing calls.

Python only, and read from the source: nothing is executed here.
"""
from __future__ import annotations

import ast
import os
import re

from ..paths import norm_rel_path

_FILE_RE = re.compile(r"(?<![\w./\\-])((?:[\w-]+[/\\])*[\w-]+\.py)\b")
_ENTRY_NAMES = ("main.py", "__main__.py")
_STARTER_RE = re.compile(r"^(main|run|start|play|launch)(_\w+)?$")


def declared_entry(interface: str) -> str:
    """The entry file a checklist's INTERFACE names, or ""."""
    lines = (interface or "").splitlines()
    for i, line in enumerate(lines):
        if re.search(r"\bentry\b", line, re.I):
            # The name may be on the line below its heading.
            found = _FILE_RE.search("\n".join(lines[i:i + 2]))
            if found:
                return norm_rel_path(found.group(1).replace("\\", "/"))
    return ""


def name_clash(interface: str) -> str:
    """A `x.py` named beside files in a folder `x/`, or ""."""
    files = {f.replace("\\", "/") for f in _FILE_RE.findall(interface or "")}
    for name in sorted(files):
        if any(other.startswith(name[:-3] + "/") for other in files):
            return name
    return ""


def _is_inert(node: ast.stmt) -> bool:
    """Whether a top-level statement only defines or imports something."""
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
        return True
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return not node.decorator_list       # `@app.route` registers it
    if isinstance(node, ast.Expr):
        return isinstance(node.value, ast.Constant)
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        return not any(isinstance(n, ast.Call) for n in ast.walk(node))
    return False


def does_nothing(source: str) -> bool:
    """Whether running this file starts nothing. False when unreadable."""
    try:
        return all(_is_inert(n) for n in ast.parse(source).body)
    except (SyntaxError, ValueError):
        return False                         # launching it reports that


def entry_problem(root: str, entry: str) -> str:
    """Why the promised entry file does not start the program, or ""."""
    try:
        with open(os.path.join(root, entry), encoding="utf-8-sig") as fh:
            source = fh.read()
    except OSError:
        return (f"The program cannot be started: its entry file `{entry}` "
                "does not exist.")
    except UnicodeDecodeError:
        return ""
    if does_nothing(source):
        return (f"The program cannot be started: running `{entry}` does "
                "nothing. It only imports or defines things and never calls "
                "them.")
    return ""


def python_files(root: str) -> dict:
    """{path: source} of the project's Python files, from disk."""
    from ..snapshot import _candidates
    files = {}
    for name in _candidates(root)[0]:
        if name.endswith(".py"):
            try:
                with open(os.path.join(root, name), encoding="utf-8") as fh:
                    files[name.replace("\\", "/")] = fh.read()
            except (OSError, UnicodeDecodeError):
                continue
    return files


def find_started(root: str) -> str:
    """A file with a `__main__` guard, when the promised one is not used."""
    from .smoke_test import find_python_entrypoint
    return find_python_entrypoint(python_files(root)) or ""


_WINDOW_RE = re.compile(
    r"^\s*(?:import|from)\s+(?:pygame|tkinter|PyQt\d|PySide\d|arcade|pyglet"
    r"|kivy|wx|ursina|panda3d|direct)\b", re.MULTILINE)


def opens_a_window(files: dict) -> bool:
    """Whether the program, not only its tests, uses a window toolkit."""
    from .pipeline import _is_test_file
    return any(_WINDOW_RE.search(str(source)) for path, source in files.items()
               if path.endswith(".py") and not _is_test_file(path))


def unfinished_entry(files: dict) -> str:
    """An entry file this run wrote that starts nothing, or "".

    For a run that promised no entry file. A `main.py` holding functions may
    be a library, so it counts only when it has no definitions at all, or one
    that takes no arguments and is clearly meant to be called.
    """
    project = "\n".join(str(c) for p, c in files.items() if norm_rel_path(
        p.replace("\\", "/")) in ("pyproject.toml", "setup.py", "setup.cfg"))
    for path in sorted(files, key=lambda p: (p.count("/"), p)):
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        source = files[path]
        if (name not in _ENTRY_NAMES or not isinstance(source, str)
                or not does_nothing(source)):
            continue
        defs = [n for n in ast.parse(source).body if isinstance(
            n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        starts = [n.name for n in defs if not isinstance(n, ast.ClassDef)
                  and _STARTER_RE.match(n.name)
                  and len(n.args.args) <= len(n.args.defaults)]
        # Or a `Game` with a `run()` that nothing calls.
        starts += [m.name for n in defs if isinstance(n, ast.ClassDef)
                   for m in n.body if isinstance(m, ast.FunctionDef)
                   and _STARTER_RE.match(m.name)
                   and len(m.args.args) <= len(m.args.defaults) + 1]
        if any(re.search(rf"\bmain:{s}\b", project) for s in starts):
            continue                         # started by a console script
        if not defs or starts:
            return norm_rel_path(path.replace("\\", "/"))
    return ""
