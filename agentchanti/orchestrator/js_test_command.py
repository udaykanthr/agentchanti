"""The command that runs one JavaScript or TypeScript test file.

Measured 2027-01-02, "implement the default home page" in a Vite project: the
build passed all 17 tests and was then judged by ``node
tests/taskLogic.test.js``. That file imports vitest, which refuses to run
outside its own command, so the refusal was read as the user's suite failing,
the finished page was set aside and the task started again.

A plain script (the shipped contract, a file using ``node:test``) still runs
with node. Everything else runs with the runner the file or its package
names. None means nothing here can run it, which is not a verdict.
"""
import json
import os
import re
from typing import Optional

JS_TEST_EXTS = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx")
_SCRIPT_EXTS = (".js", ".mjs", ".cjs")

_IMPORT_RE = re.compile(
    r"""(?:\bfrom\s*|\bimport\s*\(?\s*|\brequire\s*\(\s*)['"]([^'"\n]+)['"]""")
_SUITE_CALL_RE = re.compile(
    r"(?<![.\w])(?<!function )(?:describe|it|test|suite)(?:\.\w+)*\s*\(")
_ASSERTS_RE = re.compile(r"\bassert\b|\bprocess\.exit")
_CONFIG_RE = re.compile(r"(?:--config|-c)[ =]([\w./-]+)")

# Needs a browser, or a server this check must not start.
_NOT_RUNNABLE = ("@playwright/test", "cypress", "@wdio/globals")
_RUNNER_OF = {"vitest": "vitest", "@jest/globals": "jest", "mocha": "mocha",
              "ava": "ava"}
_COMMANDS = {
    "vitest": "npx --no-install vitest run",
    "jest": "npx --no-install jest --runTestsByPath",
    "react-scripts": ("npx --no-install react-scripts test --watchAll=false "
                      "--runTestsByPath"),
    "mocha": "npx --no-install mocha",
    "ava": "npx --no-install ava",
}

# The runner is absent, or this file needs setup only the project's own
# script gives it. Neither says anything about the code.
_RUNNER_BROKE = (
    ("npx canceled due to missing packages", "its test runner is not installed"),
    ("could not determine executable to run", "its test runner is not installed"),
    ("Cannot use import statement outside a module",
     "its test runner was started without the project's own setup"),
    ("Jest encountered an unexpected token",
     "its test runner was started without the project's own setup"),
    ("Vitest failed to access its internal state",
     "it was started without its test runner"),
    ("No test suite found in file", "it holds no tests"),
)


def runner_broke_reason(output: str) -> Optional[str]:
    for marker, reason in _RUNNER_BROKE:
        if marker in (output or ""):
            return reason
    return None


def holds_js_tests(path: str) -> bool:
    """False for a helper that merely sits in a test folder.

    Measured 2027-01-02: `tests/setup.js`, one import, was run as a suite and
    counted among the tests that passed.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return True
    return bool(_SUITE_CALL_RE.search(text) or _ASSERTS_RE.search(text))


def _package(folder: str) -> dict:
    try:
        with open(os.path.join(folder, "package.json"),
                  encoding="utf-8-sig") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _package_runner(folder: str) -> Optional[str]:
    from ..language import detect_test_runner
    package = _package(folder)
    deps = {**(package.get("dependencies") or {}),
            **(package.get("devDependencies") or {})}
    if "react-scripts" in deps and "vitest" not in deps:
        return "react-scripts"
    found = detect_test_runner(folder)
    if found:
        return found
    return next((name for name in ("mocha", "ava") if name in deps), None)


def _package_folders(root: str, rel: str) -> list[str]:
    """Folders from the file up to *root* that own a package.json."""
    found, folder = [], os.path.dirname(rel)
    while True:
        if os.path.isfile(os.path.join(root, folder, "package.json")):
            found.append(folder)
        if not folder:
            return found
        folder = os.path.dirname(folder)


def _quoted(path: str) -> str:
    return path if re.fullmatch(r"[\w./-]+", path) else f'"{path}"'


def js_test_command(root: str, rel: str) -> Optional[str]:
    from .acceptance_seed import SEED_BASENAME_JS
    rel = rel.replace("\\", "/")
    script = ("node " + rel.replace("/", os.sep)
              if rel.endswith(_SCRIPT_EXTS) else None)
    if rel == SEED_BASENAME_JS:
        return script
    try:
        with open(os.path.join(root, rel), encoding="utf-8",
                  errors="replace") as fh:
            text = fh.read()
    except OSError:
        return script

    imported = set(_IMPORT_RE.findall(text))
    if imported & set(_NOT_RUNNABLE):
        return None
    runner = next((_RUNNER_OF[name] for name in _RUNNER_OF
                   if name in imported), None)
    if runner is None and ("node:test" in imported
                           or not _SUITE_CALL_RE.search(text)):
        return script

    folders = _package_folders(root, rel)
    folder = folders[0] if folders else ""
    if runner is None:
        for folder in folders:
            runner = _package_runner(os.path.join(root, folder))
            if runner:
                break
        else:
            return None

    command = _COMMANDS[runner]
    declared = (_package(os.path.join(root, folder)).get("scripts")
                or {}).get("test")
    config = _CONFIG_RE.search(declared) if isinstance(declared, str) else None
    if config and runner in ("vitest", "jest", "mocha"):
        head, _, last = command.rpartition(" ")
        command = (f"{command} --config {config.group(1)}"
                   if runner != "jest" else
                   f"{head} --config {config.group(1)} {last}")
    inside = rel[len(folder):].lstrip("/") if folder else rel
    command = f"{command} {_quoted(inside)}"
    return f"cd {_quoted(folder)} && {command}" if folder else command
