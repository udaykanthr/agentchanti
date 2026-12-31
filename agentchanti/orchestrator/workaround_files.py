"""Checks that only pass because of a file the plan never asked for.

A plan can declare a check no correct project passes. Faced with one, a
model may add a file whose only purpose is to satisfy it. Measured
2026-12-30, django-webapp: three of the plan's checks imported from two
folders at once, the model wrote a stray `spacious_site/__init__.py` to
make that work, and the file broke `manage.py test`. The suite stage
noticed, the model deleted the file, every test passed, and the three
checks went red. The rollback then put the file back and failed the run.

The checks are set aside only when that story is **measured**, by putting
the file back and running both sides:

* the whole suite runs tests and passes without the file, fails with it;
* every red check fails without the file and passes with it;
* this run created the file and no step declared it;
* the repair touched no test and no test configuration.

Anything unproven returns None and the ordinary rollback decides. A build
or a suite among the red checks is never set aside, and `acceptance_cmds`
never reach here because they are not in the ledger.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
from typing import Iterable, List, Optional

from ..paths import strip_dot_slash

_logger = logging.getLogger(__name__)

# More deleted files than this is a refactor, not one workaround undone.
_MAX_CANDIDATES = 5

_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|specs?|e2e)/"
    r"|(?:^|/)(?:tests?|conftest)\.\w+$"
    r"|(?:^|/)test_[^/]*$|(?:_test|_spec|Tests?)\.\w+$|[.-](?:test|spec)\.\w+$")
_TEST_CONFIG_RE = re.compile(
    r"(?:^|/)(?:package\.json|pyproject\.toml|setup\.cfg|tox\.ini|pytest\.ini"
    r"|\.?(?:vitest|vite|jest|karma|mocharc|rspec|phpunit)[^/]*"
    r"|Makefile|pom\.xml|build\.gradle(?:\.kts)?)$", re.IGNORECASE)


def _key(path: str) -> str:
    return strip_dot_slash(path.replace("\\", "/")).lower()


def _git_bytes(root: str, *args: str) -> Optional[bytes]:
    try:
        done = subprocess.run(
            ["git", "-c", "core.quotepath=off", *args], cwd=root,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def project_files(root: str) -> Optional[set]:
    """Every file git would track here, or None if git cannot say."""
    out = _git_bytes(root, "ls-files", "-z", "-c", "-o", "--exclude-standard")
    if out is None:
        return None
    return {_key(p) for p in out.decode("utf-8", "replace").split("\0") if p}


def _changes(root: str, sha: str) -> Optional[List[tuple]]:
    """``(status, path)`` for each tracked file differing from *sha*."""
    out = _git_bytes(root, "diff", "--name-status", "--no-renames", "-z", sha)
    if out is None:
        return None
    parts = out.decode("utf-8", "replace").split("\0")
    return list(zip(parts[0::2], parts[1::2]))


class _PutBack:
    """Restore files for the length of a `with`, then remove them again."""

    def __init__(self, root: str, contents: dict) -> None:
        self.root, self.contents = root, contents
        self._files: List[str] = []
        self._dirs: List[str] = []

    def __enter__(self):
        try:
            for rel, body in self.contents.items():
                path = os.path.join(self.root, rel)
                parent, new = os.path.dirname(path), []
                while parent and not os.path.isdir(parent):
                    new.append(parent)
                    parent = os.path.dirname(parent)
                for d in reversed(new):
                    os.mkdir(d)
                    self._dirs.append(d)
                with open(path, "xb") as fh:    # never over an existing file
                    self._files.append(path)
                    fh.write(body)
        except OSError:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_exc) -> None:
        for path in self._files:
            os.remove(path)
        for d in reversed(self._dirs):
            try:
                os.rmdir(d)
            except OSError:
                pass            # a check left something there; not ours


def workaround_behind(regressions: Iterable[tuple], snapshots, executor,
                      suite: Optional[tuple]) -> Optional[List[str]]:
    """The undeclared files *regressions* depended on, or None if unproven."""
    from .cli import _is_build_gate
    from .wave_snapshots import (_TEST_COUNT_RE, _is_harness_error,
                                 is_abnormal_exit, is_suite_gate)

    red = [cmd for cmd, _label, _out in regressions]
    if not (red and suite):
        return None
    sha = snapshots.last_green_sha()
    declared, before = snapshots.declared_files, snapshots.files_at_start
    if not (sha and declared and before is not None):
        return None
    if any(is_suite_gate(c) or _is_build_gate(c) for c in red):
        return None

    root = snapshots.root
    changes = _changes(root, sha)
    if not changes:
        return None
    planned = {_key(p) for p in declared}
    candidates = [p for status, p in changes if status == "D"
                  and _key(p) not in planned and _key(p) not in before]
    if not candidates or len(candidates) > _MAX_CANDIDATES:
        return None
    touched = [p for _s, p in changes
               if _TEST_PATH_RE.search(p) or _TEST_CONFIG_RE.search(p)]
    if touched:
        _logger.info("[Workaround] the repair also changed %s — not setting "
                     "any check aside", ", ".join(touched))
        return None

    contents = {}
    for p in candidates:
        body = _git_bytes(root, "show", f"{sha}:{p}")
        if body is None:
            return None
        contents[p] = body

    suite_cmd, suite_cwd = suite

    def _run(cmd, cwd=None):
        """True / False, or None when the command gave no verdict."""
        ok, out = executor.run_command(cmd, cwd=cwd, timeout=300)
        if not ok and (is_abnormal_exit(
                getattr(executor, "last_exit_code", None))
                or (_is_harness_error(out) and "Traceback" not in out)):
            return None, out or ""
        return ok, out or ""

    ok, out = _run(suite_cmd, suite_cwd)
    if ok is not True or not _TEST_COUNT_RE.search(out):
        return None

    try:
        # One at a time, so a useful file deleted alongside is not blamed.
        harmful = {}
        for p, body in contents.items():
            with _PutBack(root, {p: body}):
                if _run(suite_cmd, suite_cwd)[0] is False:
                    harmful[p] = body
        if not harmful:
            return None
        with _PutBack(root, harmful):
            if not all(_run(cmd)[0] is True for cmd in red):
                return None
        # The tree is back as the repair left it; make sure it still works.
        if _run(suite_cmd, suite_cwd)[0] is not True:
            return None
    except OSError as exc:
        _logger.warning("[Workaround] could not run the comparison: %s", exc)
        return None
    return sorted(harmful)
