"""Project scaffolders run in a directory that already holds files.

`create-vite`, `create-next-app` and `create-vue` refuse a target directory
holding anything they do not recognise. A run's own root always does: the
index and logs in `.agentchanti/`, and the acceptance contract seeded before
step 1. So `npm create vite@latest .`, a plan's ordinary first step, was
cancelled by this tool's own files. Measured 2026-12-29 (react-todo): exit 0,
`Operation cancelled`, then an 8-turn recovery costing ~35k tokens, 18% of
the run.

The way out those tools offer is worse than the refusal. `--overwrite`
(vite) and `--force` (vue, documented as "create the project even if the
directory is not empty") DELETE everything in the target except `.git`:
the user's files, the acceptance contract, and `.agentchanti/snapshots`,
which is the undo. The recovery loop reached for exactly that flag.

So a scaffold aimed at `.` runs unchanged in an empty staging directory of
the same name (the package name is taken from it), and the result is moved
up. Nothing that already exists is ever replaced: if the template needs a
path that is taken, nothing is moved and the conflict is reported.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass
from typing import Optional

from .orchestrator.gate_safety import _DISPOSABLE_DIRS, split_shell_segments

log = logging.getLogger(__name__)

_SCAFFOLD_RE = re.compile(
    r"^\s*(?:"
    r"(?:npx|bunx|pnpm\s+dlx|yarn\s+dlx)\s+(?:-\S+\s+)*create-"
    r"|(?:npm|pnpm|yarn|bun)\s+(?:create|init)\s+(?:-\S+\s+)*(?:create-)?"
    r")(?P<tool>vite|next-app|vue)(?:@\S+)?(?=\s|$)", re.I)

# The flag that empties the target directory, per tool.
_OVERWRITE_FLAG = {"vite": "--overwrite", "vue": "--force"}

# Options whose value is a separate token, so it is not read as the target.
_VALUE_OPTIONS = frozenset({
    "-t", "--template", "-e", "--example", "--example-path",
    "--import-alias",
})

_CD_RE = re.compile(r"^cd\s+(?:/d\s+)?(?P<dir>\"[^\"]+\"|'[^']+'|\S+)\s*$",
                    re.I)

# Prose a template also ships. The existing copy is kept.
_KEEP_EXISTING = frozenset({
    "readme.md", "license", "license.md", "agents.md", "claude.md",
})

STAGING_ROOT = os.path.join(".agentchanti", "scaffold")


@dataclass
class _Scaffold:
    index: int           # which segment of the command
    tool: str
    target: str          # "." when the current directory is meant
    overwrite: bool
    base: str            # directory the segment runs in


def _find_scaffolds(cmd: str, cwd: str) -> list[_Scaffold]:
    """Every scaffolder call in *cmd*, following `cd` segments."""
    found: list[_Scaffold] = []
    base = cwd
    for i, (segment, _sep) in enumerate(split_shell_segments(cmd)):
        cd = _CD_RE.match(segment)
        if cd:
            base = os.path.join(base, cd.group("dir").strip("\"'"))
            continue
        m = _SCAFFOLD_RE.match(segment)
        if not m:
            continue
        tool = m.group("tool").lower()
        target = ""
        skip_value = False
        flags: set[str] = set()
        for tok in segment[m.end():].split():
            tok = tok.strip("\"'")
            if skip_value:
                skip_value = False
            elif tok.startswith("-"):
                flags.add(tok.split("=", 1)[0].lower())
                skip_value = tok in _VALUE_OPTIONS
            elif not target:
                target = tok
        if target.replace("\\", "/").rstrip("/") in ("", "."):
            # No target at all is also judged as the current directory,
            # but only an explicit "." is ever staged.
            target = "." if target else ""
        found.append(_Scaffold(i, tool, target,
                               _OVERWRITE_FLAG.get(tool) in flags, base))
    return found


def _holds_files(path: str) -> bool:
    """True when *path* holds a file that is not build output or `.git`."""
    for _dir, dirnames, filenames in os.walk(path):
        dirnames[:] = [d for d in dirnames
                       if d != ".git" and d not in _DISPOSABLE_DIRS]
        if filenames:
            return True
    return False


def overwrite_reason(cmd: str, cwd: str) -> Optional[str]:
    """Why this scaffold would delete existing files, or None."""
    for sc in _find_scaffolds(cmd or "", cwd):
        if sc.overwrite and _holds_files(
                os.path.join(sc.base, sc.target or ".")):
            return (f"`{_OVERWRITE_FLAG[sc.tool]}` makes create-{sc.tool} "
                    f"delete everything already in "
                    f"'{sc.target or '.'}' before it writes the template")
    return None


def run_staged(executor, cmd: str, cwd: str, env: dict | None = None,
               timeout: int = 120) -> Optional[tuple[bool, str]]:
    """Run a scaffold of a non-empty `.` in staging and move it up.

    None when this is not that case and *cmd* should run as written.
    """
    # Output is captured either way, and the `&` would split the command.
    plain = re.sub(r"\s*2>&1", "", cmd or "")
    scaffolds = _find_scaffolds(plain, cwd)
    if not scaffolds or scaffolds[0].index != 0 or scaffolds[0].target != ".":
        return None
    sc = scaffolds[0]
    segments = split_shell_segments(plain)
    if segments[0][1] not in ("", "&&"):
        return None
    if not os.path.isdir(cwd) or all(n == ".git" for n in os.listdir(cwd)):
        return None                     # the tool accepts this as it is
    first = segments[0][0]
    if sc.tool == "next-app" and re.search(r"\bpnpm\b|--use-pnpm\b", first):
        # It installs too, and pnpm's node_modules links are absolute on
        # Windows, so they would not survive the move.
        return None

    if os.path.lexists(os.path.join(cwd, "package.json")):
        return False, (
            "ERROR: did not run this scaffold. The directory already has a "
            "package.json, so a project is already here and a template would "
            "have to replace its files. Edit the existing project instead.")

    if sc.overwrite:
        # Staging starts empty, so the flag has nothing left to do.
        first = re.sub(rf"\s{_OVERWRITE_FLAG[sc.tool]}(?:=\S+)?(?=\s|$)", "",
                       first)

    made_state_dir = not os.path.isdir(os.path.join(cwd, ".agentchanti"))
    root = os.path.join(cwd, STAGING_ROOT)
    os.makedirs(root, exist_ok=True)
    holder = tempfile.mkdtemp(dir=root)
    name = os.path.basename(os.path.abspath(cwd)) or "app"
    staging = os.path.join(holder, name)
    os.mkdir(staging)
    log.info("[Scaffold] the directory is not empty, which create-%s refuses "
             "— scaffolding in %s and moving the result up", sc.tool,
             os.path.relpath(staging, cwd))
    try:
        ok, out = executor.run_command(first, env=env, timeout=timeout,
                                       cwd=staging, retry_on_crash=False)
        out = (out or "").replace(os.path.abspath(staging),
                                  os.path.abspath(cwd))
        if not ok:
            return False, out
        if not os.path.isfile(os.path.join(staging, "package.json")):
            return False, (f"{out}\nERROR: the scaffold reported success but "
                           f"created no package.json.")
        moved, note = _merge_up(staging, cwd)
        out = f"{out}\n{note}"
        if not moved:
            log.warning("[Scaffold] %s", note)
            return False, out
        log.info("[Scaffold] %s", note)
    finally:
        _remove_tree(holder)
        for path in (root, os.path.join(cwd, ".agentchanti")
                     if made_state_dir else ""):
            try:
                if path:
                    os.rmdir(path)
            except OSError:
                pass                    # in use by something else: leave it

    if len(segments) == 1:
        return True, out
    rest = "".join(f"{seg} {sep} " if sep else seg
                   for seg, sep in segments[1:]).strip()
    ok, rest_out = executor.run_command(rest, env=env, timeout=timeout,
                                        cwd=cwd)
    return ok, f"{out}\n{rest_out}"


def _merge_up(src: str, dst: str) -> tuple[bool, str]:
    """Move everything in *src* into *dst* without replacing anything.

    Conflicts are collected before the first move, so a refusal leaves
    *dst* exactly as it was; a move that fails partway is undone.
    """
    moves: list[tuple[str, str]] = []
    kept: list[str] = []
    ignores: list[tuple[str, str]] = []
    conflicts: list[str] = []

    def plan(s_dir: str, d_dir: str) -> None:
        for name in sorted(os.listdir(s_dir)):
            s, d = os.path.join(s_dir, name), os.path.join(d_dir, name)
            rel = os.path.relpath(d, dst).replace("\\", "/")
            if not os.path.lexists(d):
                moves.append((s, d))
            elif rel == ".git":
                pass                    # the project's own repository wins
            elif (os.path.isdir(s) and os.path.isdir(d)
                    and not os.path.islink(s) and not os.path.islink(d)):
                plan(s, d)
            elif rel == ".gitignore" and os.path.isfile(d):
                ignores.append((s, d))
            elif name.lower() in _KEEP_EXISTING:
                kept.append(rel)
            else:
                conflicts.append(rel)

    plan(src, dst)
    if conflicts:
        shown = ", ".join(conflicts[:10])
        more = f" and {len(conflicts) - 10} more" if len(conflicts) > 10 else ""
        return False, (
            f"ERROR: the scaffold was not applied, because the template "
            f"would replace files that already exist: {shown}{more}. Nothing "
            f"was changed. Edit the existing files, or scaffold into a new "
            f"named directory.")

    done: list[tuple[str, str]] = []
    try:
        for s, d in moves:
            _rename(s, d)
            done.append((s, d))
        for s, d in ignores:
            _append_missing_lines(s, d)
    except OSError as exc:
        for s, d in reversed(done):
            try:
                _rename(d, s)
            except OSError:
                log.warning("[Scaffold] could not undo the move of %s", d)
        return False, (f"ERROR: could not move the scaffolded files into "
                       f"place: {exc}")
    note = "Scaffolded into the current directory; no existing file replaced."
    if kept:
        note += f" Kept the existing {', '.join(kept)}."
    return True, note


def _rename(src: str, dst: str) -> None:
    """`os.rename`, waiting out a scanner briefly holding a new file."""
    for attempt in range(5):
        try:
            os.rename(src, dst)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


def _append_missing_lines(src: str, dst: str) -> None:
    """Add the template's ignore rules to the existing .gitignore."""
    with open(src, encoding="utf-8", errors="replace") as f:
        wanted = f.read().splitlines()
    with open(dst, encoding="utf-8", errors="replace") as f:
        current = f.read()
    have = {line.strip() for line in current.splitlines()}
    missing = [ln for ln in wanted
               if ln.strip() and not ln.lstrip().startswith("#")
               and ln.strip() not in have]
    if missing:
        with open(dst, "a", encoding="utf-8") as f:
            if current and not current.endswith("\n"):
                f.write("\n")
            f.write("\n".join(missing) + "\n")


def _remove_tree(path: str) -> None:
    """Delete our own staging directory, read-only git objects included."""
    def retry_writable(func, target, _exc):
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            log.debug("[Scaffold] could not remove %s", target)
    shutil.rmtree(path, onerror=retry_writable)
