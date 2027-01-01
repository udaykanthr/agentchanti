r"""Two questions about WHERE and HOW WIDELY a command looks.

Neither names a framework. Both exist because of one run, 2026-12-29:

A plan gated a stylesheet with a command that needed two directories at
once: `spacious_site.settings` imports only from inside `spacious_site/`,
while `spacious_site/core/static/.../styles.css` opens only from the repo
root. No code could satisfy it. The agent proved that by running the
corrected command itself, had nowhere to put the finding, and wrote a
`spacious_site/__init__.py` that made the broken gate pass and
`manage.py test` crash. :func:`gate_directory_variants` is the corrected
command, derived instead of discovered.

The run then reported success, because every check it made was scoped:
`manage.py test core` passed over a project whose `manage.py test` could
not import anything. :func:`widened_suite` is the unscoped form.
"""

from __future__ import annotations

import os
import posixpath
import re
from typing import Iterable, List, NamedTuple, Optional, Tuple

_SKIP_DIRS = frozenset({
    "node_modules", "venv", ".venv", "env", "__pycache__", ".git",
    ".agentchanti", "dist", "build", "target", ".next", "site-packages",
})

# ── Which directory a gate was written for ────────────────────────────

_MANIFESTS = {"npm": "package.json", "pnpm": "package.json",
              "yarn": "package.json", "npx": "package.json",
              "cargo": "Cargo.toml", "go": "go.mod", "mvn": "pom.xml",
              "make": "Makefile"}
_SCRIPT_RE = re.compile(r"[\w./\\-]+\.(?:py|[cm]?js|ts|rb|php)$")


def in_project_folder(cmd: str, root: str = ".") -> str:
    """*cmd* prefixed with `cd <folder> &&` when it only works from there.

    Measured 2027-01-01: a checklist built a site in `spacious_site/` and
    gave `python manage.py test` as its check, which the run starts one
    folder up. The model answered with a second manage.py and a settings
    file at the top, and the site's real test command broke.

    Decided by the file the command opens: absent here, and present in
    exactly one folder below. Otherwise *cmd* comes back unchanged.
    """
    words = (cmd or "").split()
    if len(words) < 2 or words[0] == "cd" or re.search(
            r"\s(?:--prefix|--cwd|--dir|-C)\b", cmd):
        return cmd
    need = _MANIFESTS.get(words[0].lower())
    if need is None:
        script = next((w for w in words[1:]
                       if not re.fullmatch(r"-[BEIOSsuvx]+", w)), "")
        if not _SCRIPT_RE.match(script):
            return cmd
        need = script.replace("\\", "/")
    if os.path.exists(os.path.join(root, need)):
        return cmd
    found = []
    for here, dirs, _files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        rel = os.path.relpath(here, root)
        if rel != "." and os.path.isfile(os.path.join(here, need)):
            found.append(rel.replace("\\", "/"))
        if rel.count(os.sep) >= 2:
            dirs[:] = []
    if len(found) != 1:
        return cmd
    folder = f'"{found[0]}"' if " " in found[0] else found[0]
    return f"cd {folder} && {cmd}"


_PY_MODULE_RE = re.compile(r"No module named ['\"]?([\w.]+)")
_QUOTED_MISSING_RE = re.compile(
    r"(?:Cannot find (?:module|package)"
    r"|No such file or directory(?::|, \w+)"
    r"|can't open file"
    r"|cannot open file"
    r"|Could not (?:find|read|open)(?: file)?)"
    r"\s*['\"]([^'\"\n]+)['\"]", re.IGNORECASE)
_TEST_WORD_RE = re.compile(r"(?:^|[\s:])test(?:[\s:]|$)")
_JS_EXTS = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".json")


def _norm(path: str) -> str:
    return posixpath.normpath(
        re.sub(r"[\\/]+", "/", str(path).strip())).lstrip("/")


def _relative(name: str, root: str) -> Optional[str]:
    """*name* relative to *root*, or None when it lies outside it."""
    name = re.sub(r"[\\/]+", "/", name)
    if os.path.isabs(name) or re.match(r"^[A-Za-z]:", name):
        try:
            name = os.path.relpath(name, root)
        except ValueError:                      # another drive
            return None
    name = _norm(name)
    return None if name.startswith("..") or name == "." else name


def _missing_candidates(output: str, root: str) -> List[Tuple[str, ...]]:
    """For each thing *output* says is missing, the paths it could be."""
    found: List[Tuple[str, ...]] = []
    for m in _PY_MODULE_RE.finditer(output or ""):
        base = m.group(1).strip(".").replace(".", "/")
        if base:
            found.append((base + ".py", base))
    for m in _QUOTED_MISSING_RE.finditer(output or ""):
        raw = m.group(1)
        rel = _relative(raw, root)
        if rel is None:
            continue
        paths = [rel] + [rel + ext for ext in _JS_EXTS]
        if not re.match(r"^(?:[./\\]|[A-Za-z]:)", raw):
            paths.append("node_modules/" + rel)
        found.append(tuple(paths))
    return found


def _parents(files: Iterable[str], root: str) -> List[str]:
    """Directories holding *files*, shallowest first, the root excluded."""
    seen: List[str] = []
    for f in files or ():
        rel = _relative(str(f), root)
        if rel is None:
            continue
        parent = posixpath.dirname(rel)
        while parent:
            if parent not in seen and os.path.isdir(os.path.join(root, parent)):
                seen.append(parent)
            parent = posixpath.dirname(parent)
    return sorted(seen, key=lambda d: (d.count("/"), d))


def _written_for(cmd: str, d: str, root: str) -> str:
    """*cmd*, written from *root*, with its references to *d* made relative.

    Three spellings. Measured 2026-12-31 over five runs that ended with a
    stray `__init__.py`: shortening only the first left three corrected
    checks importing `site.core` from inside `site/`, and one opening
    `Path('site')`. They failed, and the model wrote the file instead.
    """
    prefix = r"[\\/]+".join(re.escape(p) for p in d.split("/"))
    cmd = re.sub(rf"(?<![\w.\\/-])(\.[\\/]+)?{prefix}[\\/]+",
                 lambda m: m.group(1) or "", cmd)
    cmd = re.sub(rf"(?<=\bPath\()(['\"]){prefix}\1", r"\1.\1", cmd)

    def _module(base: str, name: str) -> bool:
        path = os.path.join(root, d, base, name)
        return os.path.isdir(path) or os.path.isfile(path + ".py")

    # `site.core` is `core` from in there, but `site.settings` is still
    # itself when a package of the same name sits inside. Only the disk
    # tells them apart.
    return re.sub(
        rf"(?<![\w.\\/-]){re.escape(d.replace('/', '.'))}\.(\w+)",
        lambda m: (m.group(1) if _module("", m.group(1))
                   and not _module(d, m.group(1)) else m.group(0)), cmd)


def names_something_missing(output: str) -> bool:
    return bool(_PY_MODULE_RE.search(output or "")
                or _QUOTED_MISSING_RE.search(output or ""))


def gate_directory_variants(cmd: str, output: str, files: Iterable[str],
                            planned: Iterable[str] = (),
                            root: str = ".") -> List[Tuple[str, str]]:
    """*cmd* re-read as written for a directory the step works in.

    Offered only on proof that the directory is the problem: the failure
    names something absent from the root and present under a directory
    holding one of the step's own *files*. "It passes over there" is not
    enough on its own, because a narrower place to look is an easy way to
    pass.

    Never offered for:
      * a test suite, which passes in a subdirectory by running fewer tests;
      * a command that already chooses its directory;
      * a missing file the plan promised at the root, which is work not
        done yet, however similar a file next door looks.

    Paths written from the root are shortened to match, since the gate that
    motivated this mixed both viewpoints and failed from either. The caller
    must believe a variant only if it passes.
    """
    from .wave_snapshots import is_suite_gate
    if not cmd or not output or cmd.lstrip().lower().startswith("cd "):
        return []
    if is_suite_gate(cmd) or _TEST_WORD_RE.search(cmd):
        return []
    root = os.path.abspath(root)
    promised = {r.lower() for r in (_relative(str(p), root)
                                    for p in (planned or ())) if r}

    def _exists(paths, base=""):
        return any(os.path.exists(os.path.join(root, base, p)) for p in paths)

    candidates = _missing_candidates(output, root)
    # `venv\Scripts\python.exe ...` started from outside the folder holding
    # the venv. The shell only says "cannot find the path", naming nothing.
    program = re.match(r'"([^"]+)"|(\S+)', cmd.strip())
    program = (program.group(1) or program.group(2)) if program else ""
    if re.search(r"[\\/]", program) and program[0] not in "$%~":
        rel = _relative(program, root)
        if rel:
            candidates.append((rel,))
    missing = [paths for paths in candidates
               if not _exists(paths)
               and not any(p.lower() in promised for p in paths)]
    if not missing:
        return []

    variants: List[Tuple[str, str]] = []
    for d in _parents(files, root):
        if not any(_exists(paths, d) for paths in missing):
            continue
        shortened = _written_for(cmd, d, root)
        where = f'"{d}"' if " " in d else d
        variants.append((f"run-from-{d}", f"cd {where} && {shortened}"))
    return variants


# ── A suite command without its scope ─────────────────────────────────

class WidenedSuite(NamedTuple):
    cmd: str
    cwd: Optional[str]


def _program(token: str) -> str:
    name = re.split(r"[\\/]", token.strip("\"'"))[-1].lower()
    name = re.sub(r"\.(?:exe|cmd|bat)$", "", name)
    return "python" if re.fullmatch(r"python[\d.]*|py", name) else name


def _seen_from(token: str, folder: str) -> str:
    """A relative path in a command, rewritten for running in *folder*.

    Bare names are looked up on PATH, and absolute or variable paths do not
    depend on the folder, so all of those are returned unchanged.
    """
    path = token.strip("\"'")
    if (not re.search(r"[\\/]", path) or path[0] in "$%~"
            or os.path.isabs(path) or re.match(r"[A-Za-z]:|[\\/]", path)):
        return token
    moved = os.path.relpath(path, folder)
    return f'"{moved}"' if " " in moved else moved


def widened_suite(declared: str, base: str,
                  cwd: Optional[str] = None) -> Optional[WidenedSuite]:
    """*declared* with nothing narrowing it, or None if nothing does.

    None unless *declared* is the same runner as *base* (the project's
    ordinary test command) and either names part of the suite or runs a
    script from outside its folder. The second narrows as well: a runner
    looks for tests where it is started. Measured 2026-12-31: `python
    site/manage.py test` found the seeded contract at the root and none of
    the site's 10 tests, 5 of which were failing. A different
    runner resolves imports differently, and substituting one manufactures
    failures the suite never had; the caller's own comments record that.

    A runner that is a script in a subdirectory (`python site/manage.py`)
    is run from there, which is where a person would run it. Paths already
    read were written for the old folder, so they are rewritten too.
    Measured 2026-12-30: `site\\venv\\Scripts\\python.exe site\\manage.py`
    kept its interpreter path, could not start, and was read as a red suite.
    """
    text = " ".join((declared or "").split())
    lead = re.match(r"^cd\s+(\"[^\"]+\"|\S+)\s*&&\s*(.+)$", text)
    if lead:
        cwd = os.path.join(cwd or "", lead.group(1).strip('"'))
        text = lead.group(2)
    if not text or re.search(r"[&|;<>]", text):
        return None
    everything = [t for t in base.split() if t.startswith("./...")]
    want = [t for t in base.split() if t not in everything]
    if want[:2] == ["python", "-m"] and _program(text.split()[0]) != "python":
        want = want[2:]             # `pytest x.py` and `python -m pytest`

    kept: List[str] = []
    dropped = moved = False
    i = 0
    for tok in re.findall(r"(?:\"[^\"]*\"|'[^']*'|\S)+", text):
        if tok in everything:
            continue
        if i < len(want) and _program(tok) == _program(want[i]):
            i += 1
            script = re.split(r"[\\/]", tok)
            if tok.lower().endswith(".py") and len(script) > 1:
                folder = os.path.join(*script[:-1])
                kept = [_seen_from(k, folder) for k in kept]
                cwd = os.path.join(cwd or "", folder)
                tok = script[-1]
                moved = os.path.normpath(folder) != "."
            kept.append(tok)
        elif tok.startswith("-"):
            if i == len(want):
                kept.append(tok)
        elif i == len(want):
            dropped = True
            # `-k expr`: the flag means nothing without its value.
            if len(kept) > len(want) and "=" not in kept[-1]:
                kept.pop()
        else:
            return None
    if i < len(want) or not (dropped or moved):
        return None
    return WidenedSuite(" ".join(kept + everything), cwd or None)


def suite_beside_its_script(cmd: str, output: str) -> List[Tuple[str, str]]:
    """`python site/manage.py test`, run from `site/`.

    Only for one failure: the seeded contract did its own Django setup and
    collided with the runner's. Ours steps aside, but a contract may carry
    its own. That says nothing about the project, and the contract is run
    separately. Any other failure stands, because from the root the command
    may also run tests the project already had.
    """
    if "setup_test_environment() was already called" not in (output or ""):
        return []
    m = re.match(r"^\s*(\S+)\s+([\w./\\-]+)[\\/]([\w-]+\.py)(\s+[^&|;<>]*)$",
                 cmd or "")
    if m is None or _program(m.group(1)) != "python":
        return []
    folder = os.path.normpath(m.group(2))
    if folder == ".":
        return []
    return [(f"suite-from-{_norm(folder)}",
             f"cd {folder} && {_seen_from(m.group(1), folder)} "
             f"{m.group(3)}{m.group(4)}")]


_FAILURE_LINE_RE = re.compile(
    r"^\W*(?:FAIL(?:ED)?|ERROR)\b[: ]+(.+)$", re.MULTILINE)


def _failure_lines(output: str) -> List[str]:
    """Lines naming one failure, without totals like `FAILED (errors=2)`."""
    return [m.group(1).replace("\\", "/")
            for m in _FAILURE_LINE_RE.finditer(output or "")
            if not re.match(r"^\W*\w+=\d", m.group(1))]


def reports_a_failure(output: str) -> bool:
    return bool(_failure_lines(output))


def failures_are_foreign(output: str, own_files: Iterable[str],
                         root: str = ".") -> bool:
    """Is every failure in a test file this run did not write?

    A wider run also collects the user's older tests and the seeded
    contract. Those may be red for reasons this run is not answerable for,
    and the evidence stage judges them on its own terms.
    """
    from .dependency_check import _is_test_file
    own = {os.path.normcase(os.path.abspath(f)) for f in own_files}
    foreign = []
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for n in names:
            path = os.path.join(base, n)
            if (_is_test_file(_norm(os.path.relpath(path, root)))
                    and os.path.normcase(os.path.abspath(path)) not in own):
                foreign.append(_norm(os.path.relpath(path, root)))
    if not foreign:
        return False
    lines = _failure_lines(output)
    if not lines:
        return True         # unattributable, and there is someone else to blame
    marks = [(f, posixpath.splitext(f)[0].replace("/", ".")) for f in foreign]
    return all(any(path in ln or re.search(rf"(?<!\w){re.escape(dotted)}(?!\w)", ln)
                   for path, dotted in marks) for ln in lines)
