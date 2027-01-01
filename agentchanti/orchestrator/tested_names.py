"""Names the project's own tests use, which a plan may not quietly remove.

Measured 2027-01-01, "change the theme color to red" on a working game. The
plan renamed the constant `MINT` to `ACCENT` and gated the step on `'MINT'
not in inspect.getsource(main)`, while an existing test imports `MINT`. The
step obeyed, the suite failed, the next step put the name back and passed
every test, and that turned the gate red: the wave was rolled back to the
version that breaks the user's tests, and the run failed.

Nobody asked for the name to go. So before the first step, a demand that
such a name be absent is taken out of the gate, and the step is told to keep
it. Everything else the gate asserts stays. A name the request mentions is
left alone, since removing it may be the request, and so is one whose test
some step of the plan updates.
"""

from __future__ import annotations

import ast
import logging
import os
import re
from typing import Iterable, List, Optional

_logger = logging.getLogger("agentchanti")

_WORD_RE = re.compile(r"[A-Za-z_$][\w$]{2,}")
# "Rename `MINT`", "replace every `MINT`", "remove the existing `MINT`".
_REMOVAL_RE = re.compile(
    r"\b(?:renam|replac|remov|delet|drop)\w*\s+(?:[a-z]+\s+){0,3}"
    r"`([A-Za-z_$][\w$]*)", re.IGNORECASE)


def _names_used(path: str) -> set:
    """Names a test takes from the project: imported, or read off an object."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return set()
    if not path.endswith(".py"):
        return set(_WORD_RE.findall(text))
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set(_WORD_RE.findall(text))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            used |= {a.name for a in node.names}
    return used


def _demanded_absent(node: ast.stmt) -> Optional[str]:
    """NAME in `assert 'NAME' not in ...` or `assert not hasattr(x, 'NAME')`."""
    if not isinstance(node, ast.Assert):
        return None
    test, found = node.test, None
    if (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], ast.NotIn)):
        found = test.left
    elif (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)):
        inner = test.operand
        if (isinstance(inner, ast.Call) and len(inner.args) == 2
                and getattr(inner.func, "id", "") == "hasattr"):
            found = inner.args[1]
        elif (isinstance(inner, ast.Compare) and len(inner.ops) == 1
                and isinstance(inner.ops[0], ast.In)):
            found = inner.left
    value = getattr(found, "value", None)
    return value if isinstance(value, str) else None


def _without_demands(cmd: str, kept: dict) -> "tuple[Optional[str], set]":
    """*cmd* minus its demands that a name in *kept* be gone.

    The command is None when nothing else was being asserted.
    """
    from .gate_rewrite import _split
    parts = _split(cmd)
    if parts is None:
        return cmd, set()
    head, script = parts
    try:
        body = ast.parse(script).body
    except (SyntaxError, ValueError):
        return cmd, set()
    drop = [n for n in body if _demanded_absent(n) in kept]
    if not drop:
        return cmd, set()
    names = {_demanded_absent(n) for n in drop}
    if not any(isinstance(n, ast.Assert) for n in body if n not in drop):
        return None, names
    lines = script.encode("utf-8").split(b"\n")
    for node in reversed(drop):
        if node.lineno != node.end_lineno:
            return cmd, set()
        line = lines[node.lineno - 1]
        lines[node.lineno - 1] = (
            line[:node.col_offset] + b"pass" + line[node.end_col_offset:])
    text = b"\n".join(lines).decode("utf-8").replace('"', '\\"')
    return f'{head}"{text}"', names


def keep_tested_names(steps: Iterable, task: str, tests: Iterable[str],
                      root: str = ".") -> List[tuple]:
    """Protect names the user's tests use. ``(step, names)`` per change."""
    from .evidence import _norm, _was_seeded
    used: dict = {}
    for rel in tests or ():
        if not _was_seeded(root, rel):
            for name in _names_used(os.path.join(root, rel)):
                used.setdefault(name, set()).add(_norm(rel))
    asked = {w.lower() for w in _WORD_RE.findall(task or "")}
    steps = list(steps or ())
    planned = {_norm(t) for s in steps for t in s.target_files or ()}
    used = {n: f for n, f in used.items()
            if n.lower() not in asked and not f & planned}
    if not used:
        return []
    changed = []
    for step in steps:
        if getattr(step, "checklist", None):
            continue
        names = {n for n in _REMOVAL_RE.findall(step.description or "")
                 if n in used}
        if step.verify_cmd:
            step.verify_cmd, demanded = _without_demands(
                step.verify_cmd, used)
            names |= demanded
        if not names:
            continue
        where = sorted(set().union(*(used[n] for n in names)))
        listed = ", ".join(f"`{n}`" for n in sorted(names))
        step.description = (
            f"{(step.description or '').rstrip()}\nKeep {listed} working, for "
            f"example as an alias: {', '.join(where)} already uses it and "
            "must still pass unchanged.")
        changed.append((step, sorted(names)))
        _logger.info(
            "[Plan] step %s: keeping %s, which %s uses and the request never "
            "mentions", step.id, listed, ", ".join(where))
    return changed
