"""A plan check that crashes in its own setup, with that setup rewritten.

Measured twice in django-webapp runs. One check handed Django a list where a
URL module belongs, one called `form.is_valid()` before any table existed.
Both raised over every possible site, the model spent 16 turns on each, and
the run stopped with the site unfinished. `observe_gate_verdict` cannot see
these: a traceback means the command reached the code.

Asking for a new check invites a weaker one, so only the setup may change.
Every assertion, every project import and every statement that uses either
must come back word for word, and nothing may be mocked, swallowed or
skipped that was not before. The result is believed only if it passes, so
code that is wrong still fails the step.
"""

from __future__ import annotations

import ast
import logging
import os
import re
from typing import Callable, List, Optional

_logger = logging.getLogger("agentchanti")

_INLINE_RE = re.compile(
    r'(?P<head>[^"]*\bpython[^"]*\s-c\s+)"(?P<body>(?:[^"\\]|\\.)*)"\s*',
    re.IGNORECASE | re.DOTALL)
_EXCEPTION_RE = re.compile(r"^([A-Za-z_][\w.]*)(?::|$)")
# Not a crash of the setup: the check judged, or the code is not there yet.
_VERDICTS = ("AssertionError", "ImportError", "ModuleNotFoundError")
_STAND_INS = re.compile(r"\b(?:patch|Mock|MagicMock|setattr|modules)\b")
_EXITS = re.compile(r"\b(?:_?exit|quit|SystemExit)\b")


def _split(cmd: str):
    """(launcher, script) of a lone inline Python check, else None."""
    m = _INLINE_RE.fullmatch(cmd or "")
    if not m or re.search(r"[|;<>]", m["head"]):
        return None
    return m["head"], m["body"].replace('\\"', '"')


def crashed(output: str) -> bool:
    """Did the check die on something other than its own verdict?"""
    _, found, tail = (output or "").rpartition("Traceback (most recent")
    if not found:
        return False
    names = [m[1] for m in map(_EXCEPTION_RE.match, tail.splitlines()) if m]
    return bool(names) and names[-1].split(".")[-1] not in _VERDICTS


def _statements(body: List[ast.stmt]) -> Optional[List[ast.AST]]:
    """Statements in order, looking inside `with` and `try/finally`.

    None for any other block: an assertion under an `if` or an `except` may
    never be made.
    """
    out: List[ast.AST] = []
    for node in body:
        if isinstance(node, ast.With):
            out.extend(node.items)
            inner = _statements(node.body)
        elif isinstance(node, ast.Try) and not node.handlers:
            inner = _statements(node.body + node.finalbody)
        elif isinstance(node, (ast.Assert, ast.Assign, ast.AugAssign,
                               ast.AnnAssign, ast.Expr, ast.Import,
                               ast.ImportFrom, ast.Pass)):
            out.append(node)
            continue
        else:
            return None
        if inner is None:
            return None
        out.extend(inner)
    return out


def _names(node: ast.AST) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _claims(source: str, is_project: Callable[[str], bool]
            ) -> Optional[List[str]]:
    """Everything in *source* that says something about the project."""
    try:
        nodes = _statements(ast.parse(source).body)
    except SyntaxError:
        return None
    if nodes is None:
        return None
    ours: set = set()
    claims: List[str] = []
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                       else [a.name for a in node.names])
            if any(is_project(m) for m in modules):
                ours |= {(a.asname or a.name).split(".")[0]
                         for a in node.names}
                claims.append(ast.dump(node))
            elif ours & {(a.asname or a.name).split(".")[0]
                         for a in node.names}:
                return None                     # shadows the project's name
            continue
        if isinstance(node, ast.Assert) or _names(node) & ours:
            claims.append(ast.dump(node))
            for target in getattr(node, "targets", ()):
                ours |= {n.id for n in ast.walk(target)
                         if isinstance(n, ast.Name)
                         and isinstance(n.ctx, ast.Store)}
    return claims


def same_claims(old: str, new: str, is_project: Callable[[str], bool]) -> bool:
    """True when *new* says exactly what *old* says about the project."""
    before, after = _claims(old, is_project), _claims(new, is_project)
    if not before or before != after or "Assert(" not in "".join(before):
        return False
    return all(len(rx.findall(new)) <= len(rx.findall(old))
               for rx in (_STAND_INS, _EXITS))


def _project_module(cmd: str, script: str, root: str) -> Callable[[str], bool]:
    from .plan_step import _gate_import_roots
    bases = ["", *_gate_import_roots(cmd, script, cmd.find('"'))]

    def check(module: str) -> bool:
        path = module.replace(".", "/")
        return bool(path) and any(
            os.path.isdir(os.path.join(root, b, path))
            or os.path.isfile(os.path.join(root, b, path + ".py"))
            for b in bases)
    return check


def rewrite_crashed_gate(cmd: str, output: str, step_text: str, llm_client,
                         root: str = ".") -> Optional[str]:
    """*cmd* with a new setup and the same claims, or None."""
    parts = _split(cmd)
    if parts is None or llm_client is None or not crashed(output):
        return None
    head, script = parts
    is_project = _project_module(cmd, script, root)
    if not _claims(script, is_project):
        return None
    from .agent_loop import truncate_middle
    prompt = (
        "A check in a build plan crashes instead of giving a verdict. The "
        "crash may be a mistake in the check's own SETUP: an API used "
        "wrongly, or something it needs that was never prepared (a test "
        "database, for example).\n\n"
        f"The step it checks: {step_text.strip()[:600]}\n\n"
        f"The Python script:\n{script}\n\n"
        f"It is run as: {head.strip()} \"<script>\"\n\n"
        f"The crash:\n{truncate_middle(output, 2500)}\n\n"
        "Rewrite the setup so that the check can reach its assertions.\n"
        "- Keep every `assert`, every import of the project's own modules, "
        "and every statement that uses them EXACTLY as written, in the same "
        "order. Only the other statements may change.\n"
        "- No mocks or stand-ins, no try/except, no early exit.\n"
        "- Leave nothing behind: no files, and no rows in the project's own "
        "database.\n"
        "- Simple statements only, on one line, separated by `; `.\n"
        "If the crash is a fault in the project's code, reply KEEP.\n"
        "Reply with the script and nothing else.")
    try:
        reply = (llm_client.generate_response(prompt) or "").strip()
    except Exception as exc:                    # provider or network
        _logger.debug("[GateRewrite] no reply (%s)", type(exc).__name__)
        return None
    reply = re.sub(r"^```\w*\s*|\s*```$", "", reply).strip()
    if not same_claims(script, reply, is_project):
        _logger.info("[GateRewrite] the crashing check was kept: %s",
                     "the model blames the code" if reply == "KEEP"
                     else "the rewrite changed what it claims")
        return None
    nodes = ast.parse(reply).body
    if all(not hasattr(n, "body") for n in nodes):
        reply = "; ".join(ast.unparse(n) for n in nodes)
    if "\n" in reply:
        return None
    return head + '"' + reply.replace('"', '\\"') + '"'


# Rewritten checks the run relied on, for the summary.
_rewritten: List[str] = []


def rewritten_gates() -> List[str]:
    return list(_rewritten)


def reset_rewritten() -> None:
    _rewritten.clear()


def run_gate(tools, cmd: str) -> str:
    from ..llm.chat_types import ToolCall
    return tools.execute(ToolCall(name="run_command",
                                  arguments={"command": cmd}, id="gate"))


def adopt_if_it_passes(cmd: str, candidate: Optional[str], tools) -> bool:
    """Run *candidate*; on a pass, use it wherever *cmd* is asked for."""
    from .agent_loop import verify_passed
    from .gate_integrity import record_gate_repair
    from .gate_safety import destructive_reason
    if not candidate or destructive_reason(candidate) or not verify_passed(
            run_gate(tools, candidate)):
        return False
    record_gate_repair(cmd, candidate, "setup-rewritten")
    _rewritten.append(candidate)
    return True
