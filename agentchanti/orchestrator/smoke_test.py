"""Runtime smoke verification — actually launch the app after the pipeline.

Tests can pass while the application crashes or renders nothing at runtime
(GUI apps especially: tests mock the graphics library and never draw a
frame).  This stage launches the project's entry point briefly through the
Executor (which resolves the project venv):

- process crashes within the launch window → the traceback is fed to an LLM
  fix loop (bounded attempts), then the launch is retried;
- process is still running after the window → healthy launch, kill it;
- process exits 0 quickly → CLI-style script, success.

The whole stage is best-effort: no entry point, non-Python projects, or a
headless environment (no display) all skip silently rather than fail.
"""

import json
import logging
import os
import re

from ..cli_display import status_only as _status_only
from ..paths import strip_dot_slash

_logger = logging.getLogger(__name__)

# A module with a __main__ guard is a runnable entry point
_MAIN_GUARD_RE = re.compile(r'if\s+__name__\s*==\s*["\']__main__["\']')

# Preferred entry-point basenames, most likely first
_ENTRY_PRIORITY = ("__main__.py", "main.py", "app.py", "run.py", "cli.py", "game.py")

# Crash signatures caused by the environment (headless CI), not the code
_HEADLESS_SIGNATURES = (
    "NoSuchDisplayException",
    "ScreenNotFoundException",
    "no display",
    "cannot connect to display",
    "couldn't connect to display",
    "DISPLAY environment variable",
)

# Traceback file references: File "path", line N
_TB_FILE_RE = re.compile(r'File "([^"]+)"')

_MAX_FIX_ATTEMPTS = 2


def find_python_entrypoint(memory_files: dict[str, str]) -> str | None:
    """Pick the most likely runnable Python entry point from session files."""
    from .pipeline import _is_test_file

    candidates = []
    for path, content in memory_files.items():
        norm = path.replace("\\", "/")
        if not norm.endswith(".py") or norm.startswith("_"):
            continue
        base = norm.rsplit("/", 1)[-1]
        # A package marker is never the program. Measured 2027-01-02: tests
        # written into `tests/__init__.py` were launched as the game.
        if (base in ("conftest.py", "__init__.py") or _is_test_file(norm)
                or {"tests", "test"} & set(norm.split("/")[:-1])):
            continue
        if not isinstance(content, str) or not _MAIN_GUARD_RE.search(content):
            continue
        candidates.append(norm)

    if not candidates:
        return None

    def rank(p: str):
        base = p.rsplit("/", 1)[-1]
        try:
            prio = _ENTRY_PRIORITY.index(base)
        except ValueError:
            prio = len(_ENTRY_PRIORITY)
        return (prio, p.count("/"), len(p))

    return min(candidates, key=rank)


def build_run_command(entry_path: str) -> str:
    """Build the launch command.

    ``python -m pkg.mod`` when the file's own directory is a package
    (has ``__init__.py``) — running such files as scripts breaks their
    relative imports.  Parent levels may be namespace packages (no
    ``__init__.py``); ``-m`` handles those fine.  Otherwise ``python path``.
    """
    norm = strip_dot_slash(entry_path.replace("\\", "/"))
    parts = norm.split("/")
    if len(parts) > 1 and os.path.isfile(
        os.path.join(*parts[:-1], "__init__.py")
    ):
        if parts[-1] == "__main__.py":
            module = ".".join(parts[:-1])
        else:
            module = ".".join(parts)[: -len(".py")]
        return f"python -m {module}"
    return f'python "{norm}"'


def _is_headless_failure(output: str) -> bool:
    low = output.lower()
    return any(sig.lower() in low for sig in _HEADLESS_SIGNATURES)


# A program that dispatches on its arguments is a CLI, and a CLI started
# with NO arguments is supposed to refuse: argparse exits 2, a hand-rolled
# dispatcher exits 1, and both are correct behaviour rather than a crash.
_CLI_DISPATCH_RE = re.compile(
    r"\bimport\s+argparse\b|\bargparse\.ArgumentParser\b|\bsys\.argv\b"
    r"|\bimport\s+click\b|\bimport\s+typer\b|\badd_subparsers\b",
    re.IGNORECASE)


def _is_cli_awaiting_arguments(output: str, entry: str,
                               memory_files: dict[str, str]) -> bool:
    """True when the 'crash' is a CLI correctly refusing an empty command.

    Measured 2026-09-27 on a replayed todo-manager plan, 3 runs of 3: the
    smoke test launched `python main.py` with no arguments, the CLI exited
    1 exactly as the task required ("exit code 1 for an unknown command"),
    and the smoke test called it a crash and **rewrote main.py three
    times** trying to fix it. All three artifacts passed an external
    11-step behavioural probe; the ghost said `failed-but-clean`.

    That is the same shape as the recorded incident where a smoke "fix"
    turned a graphical game into a silent headless one - the repair loop's
    only tool is an edit, so it edits, whether or not anything is wrong.

    A traceback is the discriminator, not the output text: the measured
    launch printed NOTHING, so a usage-message regex would have missed it
    entirely. An unhandled exception is still a crash and still repaired;
    a quiet non-zero exit from a program that reads argv is not.
    """
    if "Traceback (most recent call last)" in (output or ""):
        return False
    src = (memory_files or {}).get(entry)
    if src is None:
        try:
            with open(entry, "r", encoding="utf-8", errors="replace") as fh:
                src = fh.read()
        except OSError:
            return False
    return bool(_CLI_DISPATCH_RE.search(src or ""))


def _launch(executor, cmd: str) -> tuple[bool, str]:
    """Launch *cmd* in the background and classify the result.

    The Executor's background mode waits ~3s: a crash inside that window
    returns ``(False, traceback)``; still-running means a healthy launch
    (we kill the process tree afterwards).
    """
    baseline = len(executor._background_processes)
    try:
        ok, out = executor.run_command(cmd, background=True)
    finally:
        executor.stop_background_processes_from(baseline)
    return ok, out or ""


_RUNNING = "[Background process started]"     # what the executor answers


def launch_problem(executor, root: str, entry: str) -> str:
    """What goes wrong when the program is started, or "".

    Measured 2027-01-02: a game whose `start()` opened the window and returned
    closed at once with exit code 0, and was logged as launched.
    """
    from .entry_point import opens_a_window, python_files
    files = python_files(root)
    cmd = build_run_command(entry)
    ok, out = _launch(executor, cmd)
    if ok and _RUNNING not in out and opens_a_window(files):
        return (f"`{cmd}` opens a window program that closes by itself at once "
                f"with no error, so a user never sees it. Its main loop is "
                f"never entered, or ends immediately. If a test needs a method "
                f"to return at once, put the loop in `{entry}` instead."
                f"\n{out[-800:]}")
    if ok and _RUNNING in out:
        from .play_check import play_problem
        return play_problem(executor, root, entry, files)
    if (ok or _is_headless_failure(out)
            or _is_cli_awaiting_arguments(out, entry, files)):
        return ""
    return f"`{cmd}` crashes when it is started:\n{out[-2000:]}"


# A launch crash that names a package the project environment lacks is an
# ENVIRONMENT finding, and the fix loop below cannot see that: the only
# repair it has is an edit, so the only repair it makes is an edit.
# Measured 2026-08-18 on both benchmark paths — a venv holding nothing but
# pip made `python main.py` crash on `import pygame`, and the fix the
# model returned changed the graphical entry point into a silent fallback
# to headless mode. The app then "launched successfully" and every gate
# stayed green over a Pac-Man that never opens a window. Repairing the
# environment first leaves the app saying what it meant to say.
_MISSING_MODULE_RE = re.compile(r"No module named ['\"]([A-Za-z0-9_.-]+)['\"]")
# The graceful spelling of the same crash, and the reason a bare
# ModuleNotFoundError match is not enough: an app that catches its own
# ImportError prints advice instead of a traceback ("Pygame is required.
# Install it with: python -m pip install pygame") and exits non-zero.
_PIP_HINT_RE = re.compile(
    r"pip install\s+(?:-U\s+|--upgrade\s+)?([A-Za-z0-9_.-]+)", re.IGNORECASE)

# Two, because a project can genuinely be missing two packages, and a
# third round of the same repair means the install is not taking.
_MAX_ENV_REPAIRS = 2


def _dependency_named_by(output: str, memory_files: dict[str, str]) -> str | None:
    """Third-party distribution the crash blames, or None.

    Refuses a name the project itself defines and a name from the standard
    library — installing either fetches whatever squats on PyPI under that
    spelling, which is a far worse outcome than the crash. Module and
    distribution names can differ (``cv2`` ships as ``opencv-python``);
    when they do the install simply fails and the ordinary LLM fix path
    runs untouched, so the guess costs one command and never a verdict.
    """
    import sys

    project = {p.replace("\\", "/").rsplit("/", 1)[-1]
               for p in (memory_files or {})}
    for rx in (_MISSING_MODULE_RE, _PIP_HINT_RE):
        m = rx.search(output or "")
        if not m:
            continue
        name = m.group(1).split(".")[0].strip()
        if len(name) < 2 or name.lower() == "pip":
            continue
        if f"{name}.py" in project or os.path.exists(name):
            continue                      # the project's own module
        if name in getattr(sys, "stdlib_module_names", frozenset()):
            continue
        return name
    return None


def _repair_missing_dependency(name: str, executor) -> bool:
    """Install *name* into the interpreter the app is launched with.

    Silent — and returning False — when the project has no venv of its
    own: installing into the ambient interpreter would be this pipeline
    writing to the user's machine on a guess, the same refusal
    ``PKG_PRESENT`` makes when it resolves ``UNKNOWN``.
    """
    from .agent_loop import _venv_python

    root = os.getcwd()
    py = _venv_python(root)
    if not py:
        _logger.info(
            "[SmokeTest] %s is missing but the project has no venv of its "
            "own — leaving the ambient interpreter alone", name)
        return False
    ok, out = executor.run_command(f'"{py}" -c "import {name}"')
    if ok:
        return False                      # importable — not what crashed us
    _logger.warning(
        "[SmokeTest] launch failed on a missing dependency (%s) — installing "
        "it into the project venv instead of editing the app, which would "
        "fix the crash by removing the feature", name)
    ok, out = executor.run_command(f'"{py}" -m pip install {name}', timeout=300)
    if not ok:
        _logger.warning("[SmokeTest] could not install %s: %s",
                        name, (out or "")[-300:])
    return bool(ok)


def _files_from_traceback(output: str, memory_files: dict[str, str]) -> list[str]:
    """Map traceback file paths back to session files (max 4)."""
    matched: list[str] = []
    for tb_path in _TB_FILE_RE.findall(output):
        tb_norm = tb_path.replace("\\", "/")
        for mem_path in memory_files:
            mem_norm = strip_dot_slash(mem_path.replace("\\", "/"))
            if tb_norm.endswith(mem_norm) and mem_path not in matched:
                matched.append(mem_path)
                break
        if len(matched) >= 4:
            break
    return matched


# Tokens that commonly appear with call syntax in generic error prose and
# would over-match nearly every source file.
_ERROR_SYMBOL_STOPWORDS = frozenset({
    "print", "warn", "warning", "warnings", "exit", "main", "run", "init",
    "str", "int", "type", "format", "len", "open", "input", "call",
    "called", "self", "super",
})


def _files_mentioning_error_symbols(
    crash_output: str, memory_files: dict[str, str]
) -> list[str]:
    """Session files whose content references a symbol the crash text
    names with call syntax (e.g. ``start_render() can only be called
    once``).

    Rescues fix targeting when an app-level try/except swallowed the
    traceback: with no ``File "..."`` lines the loop previously fell back
    to the entry point alone and rewrote the wrong file every attempt
    while the failing call sat in a file the error message named.
    """
    tokens = {
        t for t in re.findall(
            r"\b([A-Za-z_][A-Za-z0-9_]{3,})\s*\(", crash_output or "")
        if t.lower() not in _ERROR_SYMBOL_STOPWORDS
    }
    if not tokens:
        return []
    from .pipeline import _is_test_file
    matched: list[str] = []
    for path, content in memory_files.items():
        norm = path.replace("\\", "/")
        if not norm.endswith(".py") or _is_test_file(norm):
            continue
        if not isinstance(content, str):
            continue
        if any(f"{t}(" in content for t in tokens):
            matched.append(path)
    return matched


def _same_crash(a: str, b: str) -> bool:
    """True when two crash outputs describe the same failure."""
    if not a or not b:
        return False
    return a.strip()[-400:] == b.strip()[-400:]


def _installed_versions_line(executor, memory_files=None) -> str:
    """Installed-packages prompt block so fixes target the real versions."""
    try:
        from .api_grounding import (get_installed_package_versions,
                                    grounding_packages)
        versions = get_installed_package_versions(executor=executor)
        pkgs = grounding_packages(versions, memory_files)
    except Exception:
        return ""
    if not pkgs:
        return ""
    return (
        "=== INSTALLED PACKAGES (write code against these EXACT versions) "
        "===\n" + ", ".join(pkgs) + "\n\n"
    )


def _probe_fix_files(fix_files: dict[str, str], executor, memory_files) -> list[str]:
    """API-probe a proposed fix before it is written. Best-effort."""
    py_fixes = {p: c for p, c in fix_files.items() if p.endswith(".py")}
    if not py_fixes:
        return []
    try:
        from .api_grounding import (local_top_levels_from_files,
                                    probe_api_usage)
        return probe_api_usage(
            py_fixes, executor,
            local_top_levels=local_top_levels_from_files(memory_files.keys()),
        )
    except Exception as exc:
        _logger.debug("[SmokeTest] API probe failed (non-fatal): %s", exc)
        return []


def _attempt_fix(
    crash_output: str,
    cmd: str,
    memory,
    executor,
    coder,
    entry_path: str,
    stuck_note: str = "",
) -> list[str]:
    """One LLM fix attempt from the crash output. Returns the list of
    files written (empty when no fix was applied)."""
    memory_files = memory.all_files()
    fix_targets = _files_from_traceback(crash_output, memory_files)
    if not fix_targets and entry_path in memory_files:
        fix_targets = [entry_path]
    # Widen with files the error text implicates by symbol name — the
    # traceback may have been swallowed by an app-level try/except.
    for extra in _files_mentioning_error_symbols(crash_output, memory_files):
        if extra not in fix_targets and len(fix_targets) < 4:
            fix_targets.append(extra)
    if not fix_targets:
        return []

    sources = []
    for p in fix_targets:
        sources.append(f"--- {p} ---\n```\n{memory_files[p]}\n```")

    prompt = (
        f"The application crashed when launched with `{cmd}`.\n\n"
        f"=== CRASH OUTPUT ===\n{crash_output[-3000:]}\n\n"
        + _installed_versions_line(executor, memory_files)
        + "=== SOURCE FILES ===\n" + "\n\n".join(sources) + "\n\n"
        "Fix the crash. Pay close attention to the exact error message — it "
        "often states the correct API to use. Reply with the COMPLETE "
        "corrected content of each file that needs changes, using exactly "
        "this format for each file:\n"
        "#### [FILE]: path/to/file.py\n"
        "```python\n"
        "# complete file content — never abbreviate\n"
        "```\n"
        "Only modify the files shown above."
        + stuck_note
    )

    allowed = {p.replace("\\", "/") for p in fix_targets}
    feedback = ""
    fix_files: dict[str, str] = {}
    for ground_attempt in range(2):
        try:
            response = coder.llm_client.generate_response(prompt + feedback)
        except Exception as exc:
            _logger.warning("[SmokeTest] Fix LLM call failed: %s", exc)
            return []

        fix_files = executor.parse_code_blocks(response)
        if not fix_files:
            fix_files = executor.parse_code_blocks_fuzzy(response)

        # Only accept fixes for files the crash implicated
        fix_files = {
            p: c for p, c in (fix_files or {}).items()
            if strip_dot_slash(p.replace("\\", "/")) in allowed
        }
        if not fix_files:
            _logger.warning(
                "[SmokeTest] No applicable fix files in LLM response")
            return []

        # A fix that swaps one missing API for another just burns a launch
        # attempt — probe it first and re-ask with the probe's suggestions.
        api_errs = _probe_fix_files(fix_files, executor, memory_files)
        if not api_errs:
            break
        _logger.warning(
            "[SmokeTest] Proposed fix uses missing APIs (attempt %d): %s",
            ground_attempt + 1,
            "; ".join(e.split(" — ")[0] for e in api_errs))
        feedback = (
            "\n\n=== PREVIOUS ATTEMPT REJECTED ===\n"
            "Your previous fix used APIs that do NOT exist in the installed "
            "package versions:\n"
            + "\n".join(f"- {e}" for e in api_errs)
            + "\nUse the suggested replacements above."
        )
    else:
        _logger.warning(
            "[SmokeTest] Fix still uses missing APIs after re-ask — rejecting")
        return []

    executor.write_files(fix_files)
    memory.update(fix_files)
    _logger.info("[SmokeTest] Applied fix to: %s", list(fix_files.keys()))
    return list(fix_files.keys())


# Django page/template verification.
#
# Executed with the project venv's interpreter inside the Django root.
# argv: 1=settings module, 2=json file of [template_name, expected_path]
# pairs, 3=comma-separated URLs to render, 4=(optional) json file of
# acceptance checks [{"url", "kind", "needle"}]. Exits non-zero on
# failures so it doubles as the recovery loop's verify_cmd. ASCII-only:
# this source is written to disk and parsed by an arbitrary interpreter.
_DJANGO_PROBE = '''\
import json
import os
import sys

# `python <script>` puts the SCRIPT dir on sys.path, not the cwd -- the
# settings package lives in the cwd (the Django project root).
sys.path.insert(0, os.getcwd())
os.environ.setdefault("DJANGO_SETTINGS_MODULE", sys.argv[1])
import django
django.setup()
from django.conf import settings
from django.template.loader import get_template
from django.test import Client
from django.urls import NoReverseMatch, get_resolver, reverse

failures = []

with open(sys.argv[2], encoding="utf-8") as f:
    checks = json.load(f)
for name, expected in checks:
    try:
        t = get_template(name)
        got = os.path.realpath(t.origin.name)
        if got not in [os.path.realpath(p) for p in expected]:
            failures.append(
                "SHADOWED: template %r resolves to %s, NOT the created %s. "
                "The created file is invisible to Django - it must live in "
                "an app templates/ dir (APP_DIRS) or a directory listed in "
                "TEMPLATES[0][\\'DIRS\\']." % (name, got, expected[0]))
    except Exception as e:
        failures.append("UNREACHABLE: template %r cannot be loaded: %s: %s"
                        % (name, type(e).__name__, e))

if "testserver" not in settings.ALLOWED_HOSTS:
    settings.ALLOWED_HOSTS.append("testserver")
client = Client()

# Every no-argument named route is cheap ground truth -- render them all,
# not just the explicit list (observed: a task modified signup.html and
# the probe never rendered /accounts/signup/). reverse_dict only lists
# non-namespaced names, which conveniently excludes the admin.
urls = [u for u in sys.argv[3].split(",") if u]
for key in list(get_resolver().reverse_dict.keys()):
    if not isinstance(key, str) or "logout" in key:
        continue
    try:
        u = reverse(key)
    except NoReverseMatch:
        continue
    if u not in urls:
        urls.append(u)

for url in urls[:20]:
    try:
        resp = client.get(url)
        if resp.status_code >= 500:
            failures.append("RENDER_FAILED: GET %s -> HTTP %s"
                            % (url, resp.status_code))
    except Exception as e:
        failures.append("RENDER_CRASH: GET %s raised %s: %s"
                        % (url, type(e).__name__, e))

# Acceptance checks from the task briefing: raw-HTML substring
# assertions on a plain GET (redirects followed). These encode the
# task's requirements -- a green run that fails one of these did not
# accomplish what the user asked for.
if len(sys.argv) > 4 and sys.argv[4]:
    with open(sys.argv[4], encoding="utf-8") as f:
        acceptance = json.load(f)
    for chk in acceptance:
        if chk.get("kind") == "must_resolve":
            # Task-pinned URL: it must exist at this exact path. Any
            # response but 404/5xx counts -- redirects (auth guards)
            # are fine; the address just has to be served.
            try:
                resp = client.get(chk["url"])
                if resp.status_code == 404 or resp.status_code >= 500:
                    failures.append(
                        "ACCEPTANCE_FAILED: GET %s -> HTTP %s, but the "
                        "task names this exact path -- serve it there "
                        "(any 2xx/3xx response)."
                        % (chk["url"], resp.status_code))
            except Exception as e:
                failures.append("ACCEPTANCE_FAILED: GET %s raised %s: %s"
                                % (chk["url"], type(e).__name__, e))
            continue
        try:
            resp = client.get(chk["url"], follow=True)
            html = resp.content.decode("utf-8", "replace")
            status = resp.status_code
        except Exception as e:
            failures.append("ACCEPTANCE_FAILED: GET %s raised %s: %s"
                            % (chk["url"], type(e).__name__, e))
            continue
        if status != 200:
            failures.append(
                "ACCEPTANCE_FAILED: GET %s -> HTTP %s (cannot check %r)"
                % (chk["url"], status, chk["needle"]))
            continue
        present = chk["needle"] in html
        if chk["kind"] == "must_contain" and not present:
            failures.append(
                "ACCEPTANCE_FAILED: GET %s response HTML must contain %r "
                "but it is MISSING" % (chk["url"], chk["needle"]))
        elif chk["kind"] == "must_not_contain" and present:
            failures.append(
                "ACCEPTANCE_FAILED: GET %s response HTML must NOT contain "
                "%r but it is PRESENT (it still renders on a plain GET)"
                % (chk["url"], chk["needle"]))

for line in failures:
    print(line)
print("DJANGO_PROBE_DONE")
sys.exit(1 if failures else 0)
'''


def _find_django_project_dir(memory_files: dict[str, str]) -> str | None:
    """Directory holding manage.py for this run, or None."""
    candidates = ["."]
    for path in memory_files:
        norm = path.replace("\\", "/")
        if "/" in norm:
            top = norm.split("/", 1)[0]
            if top not in candidates and not top.startswith("_"):
                candidates.append(top)
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "manage.py")):
            return cand
    return None


def _django_settings_module(django_dir: str) -> str | None:
    """Find the '<pkg>.settings' module inside the Django root."""
    try:
        for entry in os.listdir(django_dir):
            if os.path.isfile(os.path.join(django_dir, entry, "settings.py")):
                return f"{entry}.settings"
    except OSError:
        pass
    return None


def _django_template_checks(memory_files: dict[str, str],
                            django_dir: str) -> list[tuple[str, str]]:
    """(template_name, absolute_expected_path) for session template files.

    The template NAME is the path after the last ``templates/`` segment —
    what Django's loader is asked for. Pre-existing files resolve to
    themselves and pass; a new file shadowed by an old one under the same
    name is exactly the failure this exists to catch.
    """
    checks: list[tuple[str, str]] = []
    for path in memory_files:
        # Collapse duplicate separators — malformed keys otherwise derive
        # loader names like '/main//base.html' that fail for a working app.
        norm = re.sub(r"/+", "/", path.replace("\\", "/"))
        if "/templates/" not in norm or not norm.endswith(".html"):
            continue
        name = norm.rsplit("/templates/", 1)[1].lstrip("/")
        if name and os.path.isfile(norm):
            checks.append((name, os.path.abspath(norm)))
    return checks


def _any_created_copy(checks: list[tuple[str, str]],
                      before) -> list[tuple[str, list[str]]]:
    """Let any copy this run created satisfy a template name.

    Measured 2026-12-31: a run wrote `password_reset_email.html` in two
    template folders, and every copy was required to be the one Django
    loads. No edit could do that, so a working site was reported failed. A
    file that existed before the run still counts as the wrong one.
    """
    from .workaround_files import _key
    root = os.getcwd()

    def created(path: str) -> bool:
        return (isinstance(before, (set, frozenset))
                and _key(os.path.relpath(path, root)) not in before)

    return [(name, [path] + [p for n, p in checks
                             if n == name and p != path
                             and created(p) and created(path)])
            for name, path in checks]


def _verify_django_forms(memory, executor, coder, display,
                         task: str, language: str | None, cfg,
                         django_dir: str, settings_module: str,
                         tmp_dir: str, pages_cmd: str) -> tuple[bool, str]:
    """Submit the forgot-password form; repair the site if it crashes.

    *pages_cmd* is the page check that has just passed. A repair must keep
    it passing too. See `django_forms` for what counts as a crash.
    """
    from .agent_loop import (
        agent_loop_enabled, build_step_tools, run_recovery_loop,
        truncate_middle,
    )
    from .django_forms import DONE_MARKER, FORMS_PROBE

    script = os.path.join(tmp_dir, "django_forms_probe.py")
    try:
        with open(script, "w", encoding="utf-8") as f:
            f.write(FORMS_PROBE)
        probe_cmd = f'python "{script}" {settings_module}'
        in_root = django_dir == "."
        ok, out = executor.run_command(
            probe_cmd, timeout=180, cwd=None if in_root else django_dir)
        out = out or ""
        if DONE_MARKER not in out:
            _logger.info("[SmokeTest] Django form check did not complete - "
                         "skipping (non-blocking): %s", out[-300:])
            return True, ""
        if ok:
            _logger.info("[SmokeTest] Django form check: %s",
                         truncate_middle(out, 300))
            return True, ""
        _logger.warning("[SmokeTest] Django form check FAILED:\n%s",
                        truncate_middle(out, 1500))
        llm_client = getattr(coder, "llm_client", None)
        if not agent_loop_enabled(cfg, llm_client):
            return False, ("Django form check failed: "
                           f"{truncate_middle(out, 800)}")
        try:
            recovered, info = run_recovery_loop(
                llm_client, build_step_tools(executor, memory),
                step_text=("The site's forgot-password form crashes when a "
                           "registered user submits it. Fix the site so the "
                           "whole flow works, including any page the reset "
                           "email links to. Do not hide the error or remove "
                           "the form."),
                task=task,
                error_info=f"Django form check failed:\n{out}",
                display=_status_only(display, "Django form check"),
                step_idx=0, language=language,
                max_turns=getattr(cfg, "AGENT_LOOP_MAX_TURNS", 8),
                verify_cmd=(probe_cmd if in_root
                            else f"cd {django_dir} && {probe_cmd}"),
                also_verify=[pages_cmd],
                escalation_client=getattr(coder, "escalation_client", None))
        except Exception as exc:
            _logger.warning("[SmokeTest] Django form repair errored "
                            "(non-fatal): %s", exc)
            return False, ("Django form check failed: "
                           f"{truncate_middle(out, 800)}")
        if recovered:
            _logger.info("[SmokeTest] Django form check recovered: %s",
                         info[:200])
            return True, ""
        return False, f"Django form check failing: {truncate_middle(info, 600)}"
    finally:
        try:
            os.unlink(script)
        except OSError:
            pass


def _run_django_verification(memory, executor, coder, display,
                             task: str, language: str | None,
                             cfg, django_dir: str) -> tuple[bool, str]:
    """Ground-truth check for Django: template reachability + page render.

    Catches the class of failure where a run creates template/static files
    at paths Django never consults — every static check passes, yet the
    rendered site is unchanged.
    """
    import json as _json
    import tempfile as _tempfile

    from .page_grounding import parse_acceptance_checks, pinned_urls_from_task

    settings_module = _django_settings_module(django_dir)
    if settings_module is None:
        _logger.info("[SmokeTest] Django settings module not found — skipping")
        return True, ""
    checks = _django_template_checks(memory.all_files(), django_dir)
    # Requirement-derived assertions from the task briefing — the piece
    # that catches "everything renders but the task wasn't accomplished".
    acceptance = parse_acceptance_checks(
        getattr(memory, "_task_briefing", "") or "")
    # URLs the task text pins verbatim become resolvability checks: the
    # user named the address, so delivering the feature at another route
    # is a miss the generated tests won't catch (observed: /dashboard/
    # pinned, dashboard served elsewhere, pipeline green).
    _covered = {c["url"] for c in acceptance}
    for _url in pinned_urls_from_task(task):
        if _url not in _covered:
            acceptance.append(
                {"url": _url, "kind": "must_resolve", "needle": ""})

    tmp_dir = _tempfile.mkdtemp(prefix="agentchanti_django_probe_")
    script = os.path.join(tmp_dir, "django_probe.py")
    checks_file = os.path.join(tmp_dir, "checks.json")
    acceptance_file = os.path.join(tmp_dir, "acceptance.json")
    try:
        with open(script, "w", encoding="utf-8") as f:
            f.write(_DJANGO_PROBE)
        with open(checks_file, "w", encoding="utf-8") as f:
            _json.dump(_any_created_copy(
                checks, getattr(memory, "_files_at_start", None)), f)
        with open(acceptance_file, "w", encoding="utf-8") as f:
            _json.dump(acceptance, f)

        probe_cmd = (f'python "{script}" {settings_module} '
                     f'"{checks_file}" / "{acceptance_file}"')
        verify_cmd = (probe_cmd if django_dir == "."
                      else f"cd {django_dir} && {probe_cmd}")

        def _then_forms() -> tuple[bool, str]:
            return _verify_django_forms(
                memory, executor, coder, display, task, language, cfg,
                django_dir, settings_module, tmp_dir, verify_cmd)

        _logger.info("[SmokeTest] Django verification: %d template check(s) "
                     "+ page render + %d acceptance check(s) (cwd=%s)",
                     len(checks), len(acceptance), django_dir)
        _show_status = getattr(display, "show_status", None)
        if callable(_show_status):
            _show_status("Verifying Django templates and page render...")
        ok, out = executor.run_command(
            probe_cmd, timeout=180,
            cwd=None if django_dir == "." else django_dir)
        if "DJANGO_PROBE_DONE" not in (out or ""):
            _logger.info("[SmokeTest] Django probe did not complete — "
                         "skipping (non-blocking): %s", (out or "")[:300])
            return True, ""
        if ok:
            _logger.info("[SmokeTest] Django verification passed")
            return _then_forms()

        from .agent_loop import (
            agent_loop_enabled, build_step_tools, run_recovery_loop,
            truncate_middle,
        )
        _logger.warning("[SmokeTest] Django verification FAILED:\n%s",
                        truncate_middle(out or "", 1500))
        llm_client = getattr(coder, "llm_client", None)
        if agent_loop_enabled(cfg, llm_client):
            tools = build_step_tools(executor, memory)
            try:
                recovered, info = run_recovery_loop(
                    llm_client, tools,
                    step_text=("Make the Django verification pass: created "
                               "templates reachable by the template loader, "
                               "every page renders without errors, and all "
                               "ACCEPTANCE checks derived from the task hold "
                               "(they assert what the task requires on the "
                               "rendered HTML)."),
                    task=task,
                    error_info=f"Django verification failed:\n{out}",
                    display=_status_only(display, "Django verification"),
                    step_idx=0, language=language,
                    max_turns=getattr(cfg, "AGENT_LOOP_MAX_TURNS", 8),
                    verify_cmd=verify_cmd,
                    escalation_client=getattr(coder, "escalation_client", None))
            except Exception as rec_exc:
                # Recovery is best-effort. A dead LLM endpoint (e.g. a
                # misrouted escalation model 404ing) must not crash the
                # whole run — report the original verification failure.
                _logger.warning(
                    "[SmokeTest] Django recovery loop errored (non-fatal): %s",
                    rec_exc)
                return False, ("Django verification failed: "
                               f"{truncate_middle(out or '', 800)}")
            if recovered:
                _logger.info("[SmokeTest] Django verification recovered: %s",
                             info[:200])
                return _then_forms()
            return False, ("Django verification failing: "
                           f"{truncate_middle(info, 600)}")
        return False, ("Django verification failed: "
                       f"{truncate_middle(out or '', 800)}")
    finally:
        for p in (script, checks_file, acceptance_file):
            try:
                os.unlink(p)
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass


def _find_js_project_dir(memory_files: dict[str, str]) -> str | None:
    """Locate the directory holding package.json for this run's JS files.

    Session file keys are relative to the run cwd (possibly prefixed with
    a scaffolded sub-project, e.g. ``my-app/src/main.jsx``). Checks each
    candidate prefix on disk, most-specific first, then the cwd itself.
    """
    prefixes: list[str] = []
    for path in memory_files:
        norm = path.replace("\\", "/")
        if "/" in norm:
            top = norm.split("/", 1)[0]
            if top not in prefixes and not top.startswith("_"):
                prefixes.append(top)
    for candidate in prefixes + ["."]:
        if os.path.isfile(os.path.join(candidate, "package.json")):
            return candidate
    return None


def _run_js_build_verification(memory, executor, coder, display,
                               task: str, language: str | None,
                               cfg=None) -> tuple[bool, str]:
    """Run the project's production build as the JS ground-truth check.

    Failure gets one agent-loop recovery attempt (when enabled) with the
    build command as the deterministic verify_cmd; otherwise the failure
    is reported as-is.
    """
    import json

    project_dir = _find_js_project_dir(memory.all_files())
    if project_dir is None:
        _logger.info("[SmokeTest] No package.json found — skipping JS build check")
        return True, ""
    try:
        with open(os.path.join(project_dir, "package.json"),
                  encoding="utf-8") as fh:
            pkg = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        _logger.warning("[SmokeTest] Could not read package.json: %s", exc)
        return True, ""
    if not (pkg.get("scripts") or {}).get("build"):
        _logger.info("[SmokeTest] No build script in package.json — skipping")
        return True, ""

    build_cmd = "npm run build"
    _logger.info("[SmokeTest] JS build check: %s (cwd=%s)",
                 build_cmd, project_dir)
    _show_status = getattr(display, "show_status", None)
    if callable(_show_status):
        _show_status("Verifying production build...")
    cwd = None if project_dir == "." else project_dir
    ok, out = executor.run_command(build_cmd, timeout=300, cwd=cwd)
    if ok:
        _logger.info("[SmokeTest] JS build passed")
        return _verify_style_coupling(
            memory, executor, coder, display, task, language, cfg,
            project_dir,
            build_cmd=(build_cmd if project_dir == "."
                       else f"npm --prefix {project_dir} run build"))

    _logger.warning("[SmokeTest] JS build FAILED:\n%s", (out or "")[-1500:])

    from .agent_loop import (
        agent_loop_enabled, build_step_tools, run_recovery_loop,
    )
    llm_client = getattr(coder, "llm_client", None)
    if agent_loop_enabled(cfg, llm_client):
        _REPAIRS_APPLIED.add("build")
        tools = build_step_tools(executor, memory,
                                 project_root=project_dir if cwd else ".")
        recovered, info = run_recovery_loop(
            llm_client, tools,
            step_text=f"Make the production build pass: {build_cmd}",
            task=task,
            error_info=f"Command `{build_cmd}` failed.\nOutput:\n{out}",
            display=_status_only(display, "Production build"),
            step_idx=0, language=language,
            max_turns=getattr(cfg, "AGENT_LOOP_MAX_TURNS", 8),
            verify_cmd=build_cmd,
            escalation_client=getattr(coder, "escalation_client", None))
        if recovered:
            _logger.info("[SmokeTest] JS build recovered: %s", info[:200])
            return True, ""
        return False, f"Production build failing after recovery: {info[:500]}"

    return False, f"Production build failed: {(out or '')[-1000:]}"


_STYLE_FILE_RE = re.compile(r"[\w./\\-]+\.(?:css|scss|sass|less|styl)\b",
                            re.IGNORECASE)
HELD_GATES_PATH = os.path.join(".agentchanti", "style_fix_gates.json")

# Which kinds of repair the last `run_smoke_verification` applied. The
# caller's monotonic check needs it, because the right answer to "this
# stage left a gate red" depends on WHY the stage edited anything.
#
# A launch or build fix exists because the app was broken, so rolling it
# back restores a broken app and failing is right. A style repair is
# advisory — the build had already PASSED before it ran — so rolling it
# back restores a tree that works. Measured 2026-12-28, react-todo on
# glm-5.3: the style repair left an orphaned `}` in index.css, `vite build`
# broke, the stage was treated as a launch fix and the run failed, while
# the wave-7 tree before it passed all four probes, the shipped contract
# and its own 7 tests.
_REPAIRS_APPLIED: set[str] = set()


def smoke_repairs_were_advisory() -> bool:
    """True only when the style repair is the ONLY thing the last smoke
    run edited. Anything else — a launch fix, a build recovery, or a path
    that records nothing — keeps the conservative answer."""
    return _REPAIRS_APPLIED == {"style"}


def _held_gates(executor, drift) -> list[dict]:
    """Ledger gates the style repair must keep green.

    Measured 2026-11-21, "make the home page aesthetic": step 1.2's gate
    asserted `.home-page .home-main { grid-template-columns }` inside the
    48rem media query, and passed. Six rendered classes had no rule at all,
    and the repair correctly added them — and also removed that grid rule,
    which was dead (`.home-main` wraps a single `.home-layout`, the real
    grid). The repair exited green against the style check alone, the
    monotonic check found gate 1.2 red one stage later, and a run whose
    every postcondition held reported GATE CONFLICT and failed.

    Held: a recorded gate that names a stylesheet or a markup file the
    drift report names, that is not a suite (the monotonic check already
    weighs suites), and that passes NOW — a gate already red cannot be a
    condition of exit, or the loop could never finish.
    """
    from .wave_snapshots import get_gate_ledger, is_suite_gate
    markup = {f.replace("\\", "/") for files in drift.unstyled.values()
              for f in files}
    held = []
    for cmd, step in get_gate_ledger().gates().items():
        if is_suite_gate(cmd):
            continue
        norm = cmd.replace("\\", "/")
        if not (_STYLE_FILE_RE.search(cmd) or any(m in norm for m in markup)):
            continue
        try:
            ok, _out = executor.run_command(cmd, timeout=120)
        except Exception:                          # never fail a run
            continue
        if ok:
            held.append({"cmd": cmd, "step": step})
    return held


def _write_held_gates(held: list[dict]) -> str | None:
    if not held:
        return None
    try:
        os.makedirs(os.path.dirname(HELD_GATES_PATH), exist_ok=True)
        with open(HELD_GATES_PATH, "w", encoding="utf-8") as fh:
            json.dump(held, fh, indent=2)
    except OSError:
        return None
    _logger.info("[SmokeTest] style repair must also keep %d plan gate(s) "
                 "green: %s", len(held),
                 ", ".join(h["step"] or "?" for h in held))
    return HELD_GATES_PATH.replace("\\", "/")


def _verify_style_coupling(memory, executor, coder, display, task,
                           language, cfg, project_dir: str,
                           build_cmd: str | None = None
                           ) -> tuple[bool, str]:
    """Do the classes the markup renders exist in the stylesheet?

    Runs only after the build is green, because it answers a question the
    build cannot: an unmatched CSS class is valid CSS, so a page whose
    every element is unstyled compiles perfectly. Observed on four of six
    consecutive runs of one project — once with 7 classes rendered and 0
    styled, while a gate asserting eight structural properties of the
    stylesheet passed on all eight, every one of them describing a
    selector the markup never rendered.

    The check refuses far more often than it fires (see
    :mod:`.style_coupling`); a false accusation here would send a correct
    run into a fix loop.
    """
    from .style_coupling import find_style_drift

    try:
        drift = find_style_drift(project_dir)
    except Exception as exc:                       # never fail a run
        _logger.debug("[SmokeTest] style-coupling check skipped: %s", exc)
        return True, ""
    if drift is None or not drift.broken:
        if drift is not None:
            _logger.info("[SmokeTest] Style coupling OK — every rendered "
                         "class is defined")
        return True, ""

    _logger.warning("[SmokeTest] Style coupling BROKEN:\n%s", drift.describe())
    print(f"  [SmokeTest] {len(drift.unstyled)} rendered class(es) have no "
          f"stylesheet rule — those elements render unstyled.")

    from .agent_loop import (
        agent_loop_enabled, build_step_tools, run_recovery_loop,
    )
    llm_client = getattr(coder, "llm_client", None)
    if not agent_loop_enabled(cfg, llm_client):
        # Reported rather than silently accepted: the run is finished, so
        # this is the last chance to say the page will look wrong.
        return True, ""

    # The same check, as a command, so the fix is held to the real thing
    # rather than the model's opinion of it — and to the plan gates it
    # could break, so it cannot exit green on a tree the monotonic check
    # will reject one stage later (see `_held_gates`).
    gate = (f"python -m agentchanti.orchestrator.style_coupling "
            f"{project_dir or '.'}")
    held = _held_gates(executor, drift)
    if build_cmd:
        # The production build passed moments ago, which makes it a fair
        # exit condition — and the one a CSS edit is likeliest to break.
        # `_held_gates` keeps only gates that NAME a stylesheet or the
        # markup, and a build gate names neither. Measured 2026-12-28: the
        # repair left an orphaned `}` in index.css, exited green on the
        # style check alone, and `vite build` died on the minifier.
        held.append({"cmd": build_cmd, "step": "smoke-test build"})
    held_path = _write_held_gates(held)
    if held_path:
        gate += f" --keep-gates {held_path}"
    _REPAIRS_APPLIED.add("style")
    tools = build_step_tools(executor, memory, project_root=".")
    recovered, info = run_recovery_loop(
        llm_client, tools,
        step_text=("Make the stylesheet and the markup agree on class "
                   "names. Where a class has no rule at all, ADD one; where "
                   "a rule exists under a different name, rename the CSS "
                   "selector to match what the components already render. "
                   "Do NOT delete or restructure existing rules, and do "
                   "NOT rename the className values in the markup unless "
                   "the component is clearly the wrong one."),
        task=task,
        error_info=drift.describe(),
        display=_status_only(display, "Style coupling"),
        step_idx=0, language=language,
        max_turns=getattr(cfg, "AGENT_LOOP_MAX_TURNS", 8),
        verify_cmd=gate,
        escalation_client=getattr(coder, "escalation_client", None))
    if recovered:
        _logger.info("[SmokeTest] Style coupling repaired: %s", info)
        return True, ""
    _logger.warning("[SmokeTest] Style coupling still broken: %s", info)
    return True, ""      # advisory outcome — never fails an otherwise green run


def _repair_launch(out: str, cmd: str, memory, executor, coder, display,
                   task: str, language, cfg) -> bool:
    """One bounded repair with tools. Whether it ran, not whether it worked."""
    from .agent_loop import (
        agent_loop_enabled, build_step_tools, run_recovery_loop)
    llm_client = getattr(coder, "llm_client", None)
    if not agent_loop_enabled(cfg, llm_client):
        return False
    run_recovery_loop(
        llm_client, build_step_tools(executor, memory, project_root="."),
        step_text=(f"Make the program start, stay open and never crash when a "
                   f"user runs `{cmd}`. Keep every feature: do not remove or disable "
                   "anything to get rid of the error."),
        task=task, error_info=out[-3000:],
        display=_status_only(display, "Launch"),
        step_idx=0, language=language,
        max_turns=getattr(cfg, "AGENT_LOOP_MAX_TURNS", 8),
        escalation_client=getattr(coder, "escalation_client", None))
    return True


def _make_it_start(memory, executor, coder, display, task: str,
                   language, cfg) -> tuple[str, str]:
    """(entry file, "") once the program can be started, (_, why) if not.

    Both are "" when nothing says this project is a program at all, which a
    library is not.
    """
    from .agent_loop import (
        agent_loop_enabled, build_step_tools, run_recovery_loop)
    from .checklist import promised_entry
    from .entry_point import entry_problem, find_started, unfinished_entry

    promised = promised_entry()
    # Without that list a file the user wrote could be taken for ours.
    before = getattr(memory, "_files_at_start", None)
    written = {} if not isinstance(before, (set, frozenset)) else {
        p: c for p, c in memory.all_files().items()
        if strip_dot_slash(p.replace("\\", "/")).lower() not in before}
    entry = promised or unfinished_entry(written)
    if not entry:
        return "", ""
    problem = entry_problem(".", entry)
    if not problem:
        return entry, ""
    _logger.warning("[SmokeTest] %s", problem)
    llm_client = getattr(coder, "llm_client", None)
    if agent_loop_enabled(cfg, llm_client):
        _REPAIRS_APPLIED.add("launch")
        run_recovery_loop(
            llm_client, build_step_tools(executor, memory, project_root="."),
            step_text=(f"Make `{entry}` start the program, so that a user who "
                       "runs it can do everything the task asks for. Build on "
                       "the code that is there and write what is missing. If "
                       "that name cannot be used, use another file with an "
                       "`if __name__ == \"__main__\":` block."),
            task=task, error_info=problem,
            display=_status_only(display, "Entry point"),
            step_idx=0, language=language,
            max_turns=getattr(cfg, "AGENT_LOOP_MAX_TURNS", 8),
            escalation_client=getattr(coder, "escalation_client", None))
        # Read from disk, not from what the model says it did.
        problem = entry_problem(".", entry)
    if problem:
        other = find_started(".")
        if other:
            _logger.warning("[SmokeTest] `%s` does not start the program. "
                            "Start it with: %s", entry,
                            build_run_command(other))
            return other, ""
    if problem and not promised and "def " in written.get(entry, ""):
        _logger.warning("[SmokeTest] still not started by anything: %s. "
                        "Nothing promised that it would be.", entry)
        return "", ""
    return entry, problem


def run_smoke_verification(
    memory,
    executor,
    coder,
    display,
    task: str,
    language: str | None,
    cfg=None,
    max_fix_attempts: int = _MAX_FIX_ATTEMPTS,
) -> tuple[bool, str]:
    """Launch the app entry point and fix launch crashes. Returns (ok, error)."""
    _REPAIRS_APPLIED.clear()
    if cfg is not None and not getattr(cfg, "SMOKE_TEST_ENABLED", True):
        return True, ""
    if language in ("javascript", "typescript"):
        # JS/TS apps have no launchable entry point, but the production
        # build is a cheap deterministic ground truth: a broken import or
        # JSX error fails `npm run build` even when no tests exist.
        return _run_js_build_verification(
            memory, executor, coder, display, task, language, cfg)
    if language not in (None, "python"):
        return True, ""  # Python entry points only, for now

    memory_files = memory.all_files()

    # Django projects have no launchable entry point, but template
    # reachability + a test-client page render are cheap ground truth
    # (observed: a run created 7 template/static files at paths Django
    # never consults — green pipeline, unchanged site).
    _django_dir = _find_django_project_dir(memory_files)
    if _django_dir is not None:
        return _run_django_verification(
            memory, executor, coder, display, task, language, cfg,
            _django_dir)

    from .checklist import promised_entry
    entry = find_python_entrypoint(memory_files)
    if promised_entry() and os.path.isfile(promised_entry()):
        # The file the user was told to run, not another that also starts.
        from .entry_point import entry_problem
        entry = ("" if entry_problem(".", promised_entry())
                 else promised_entry())
    if not entry:
        entry, problem = _make_it_start(
            memory, executor, coder, display, task, language, cfg)
        if problem:
            return False, f"[SmokeTest] {problem}"
    if not entry:
        _logger.info("[SmokeTest] No runnable Python entry point — skipping")
        return True, ""

    cmd = build_run_command(entry)
    _logger.info("[SmokeTest] Launching app: %s", cmd)

    out = ""
    prev_out = ""
    prev_fixed: list[str] = []
    attempt = 0
    looped = played = False
    env_repairs: list[str] = []
    from .entry_point import opens_a_window
    while True:
        ok, out = _launch(executor, cmd)
        if (ok and _RUNNING not in out and promised_entry()
                and opens_a_window(memory_files)):
            ok = False
            out += ("\nThe window program closed by itself at once with exit "
                    "code 0. Its main loop is never entered, or ends "
                    "immediately.")
        if ok:
            _logger.info("[SmokeTest] App launched successfully (%s)", entry)
            # New projects only: elsewhere the crash may not be this run's.
            before = getattr(memory, "_files_at_start", None)
            new = bool(promised_entry()) or (before is not None and not any(
                str(p).endswith(".py") for p in before))
            if not new or _RUNNING not in out:
                return True, ""
            from .entry_point import python_files
            from .play_check import play_problem
            out = play_problem(executor, ".", entry, python_files("."))
            if not out:
                return True, ""
            _logger.warning("[SmokeTest] %s", out[-1500:])
            if not played:
                played = True
                _REPAIRS_APPLIED.add("launch")
                if _repair_launch(out, cmd, memory, executor, coder, display,
                                  task, language, cfg):
                    memory_files = memory.all_files()
                    continue
            # It starts, so it is kept: starting over has produced worse.
            from .checklist import keep_build
            keep_build(f"`{cmd}` starts, but " + (
                "cannot be played" if "cannot be played" in out else
                "crashes while it is being used"))
            return False, f"[SmokeTest] {out[:1500]}"
        if _is_headless_failure(out):
            _logger.info(
                "[SmokeTest] No display available — skipping runtime check")
            return True, ""
        if _is_cli_awaiting_arguments(out, entry, memory_files):
            _logger.info(
                "[SmokeTest] `%s` reads its arguments and exited without a "
                "traceback — that is a CLI refusing an empty command line, "
                "not a crash. Skipping the runtime check rather than "
                "editing working code.", entry)
            return True, ""

        _logger.warning(
            "[SmokeTest] App crashed on launch (attempt %d/%d):\n%s",
            attempt + 1, max_fix_attempts + 1, out[-1500:])
        # An environment repair is not a fix attempt: nothing about the
        # code was wrong, so spending one of the code budget on it would
        # push a genuine bug out of reach. Tried before the LLM sees the
        # crash at all — asked to stop a missing import from crashing the
        # app, a model deletes the import, and the feature with it.
        if len(env_repairs) < _MAX_ENV_REPAIRS:
            dep = _dependency_named_by(out, memory_files)
            if dep and dep not in env_repairs and _repair_missing_dependency(
                    dep, executor):
                env_repairs.append(dep)
                continue

        if attempt >= max_fix_attempts:
            break
        _show_status = getattr(display, "show_status", None)
        if callable(_show_status):
            _show_status("[SmokeTest] App crashed on launch — attempting fix")
        # Tell the LLM when its previous fix changed nothing — otherwise
        # it re-polishes the same wrong file every attempt (observed:
        # three identical crashes, three rewrites of the entry point,
        # while the failing call lived in another file).
        stuck_note = ""
        if prev_fixed and _same_crash(prev_out, out):
            _logger.warning(
                "[SmokeTest] Crash unchanged after fixing %s — redirecting",
                prev_fixed)
            stuck_note = (
                "\n\nIMPORTANT: A previous fix modified "
                + ", ".join(f"`{p}`" for p in prev_fixed)
                + " but the crash output is UNCHANGED. The bug is almost "
                "certainly in a DIFFERENT file — fix the file that actually "
                "contains the failing call named in the error message."
            )
        prev_out = out
        _REPAIRS_APPLIED.add("launch")
        # An edit that changed nothing is not asked for again. Measured
        # 2027-01-02: two of them reworded a comment in `main.py` while the
        # loop was missing from another file.
        fixed = [] if stuck_note and not looped else _attempt_fix(
            out, cmd, memory, executor, coder, entry, stuck_note=stuck_note)
        if not fixed and not looped:
            # That fix may only change the files it was shown. Measured
            # 2027-01-02: `main.py` imported a module nobody wrote, no reply
            # could be applied, and the whole build was thrown away.
            looped = True
            if _repair_launch(out, cmd, memory, executor, coder, display,
                              task, language, cfg):
                memory_files = memory.all_files()
                fixed = [entry]
        if not fixed:
            break
        prev_fixed = fixed
        attempt += 1

    return False, (
        f"[SmokeTest] Application crashes when launched with `{cmd}`:\n"
        f"{out[-1500:]}"
    )
