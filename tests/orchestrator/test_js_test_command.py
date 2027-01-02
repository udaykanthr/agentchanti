"""A JavaScript suite is judged by its own runner, never by plain node.

Measured 2027-01-02: a home page that passed 17 of 17 tests was set aside,
because `node tests/taskLogic.test.js` cannot run a file importing vitest.
"""
import json

import pytest

from agentchanti.orchestrator import checklist
from agentchanti.orchestrator.acceptance_seed import SEED_BASENAME_JS
from agentchanti.orchestrator.evidence import run_pre_existing_tests
from agentchanti.orchestrator.js_test_command import js_test_command

VITEST = "import { describe, it, expect } from 'vitest'\ndescribe('a', () => {})\n"
GLOBALS = "describe('a', () => {\n  it('b', () => {})\n})\n"


def project(root, files, **package):
    (root / "package.json").write_text(json.dumps(package))
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


class Exec:
    def __init__(self, ok=True, out="1 passed"):
        self.ok, self.out, self.ran = ok, out, []

    def run_command(self, cmd, **_):
        self.ran.append(cmd)
        return self.ok, self.out


def test_the_measured_suite_runs_with_vitest(tmp_path):
    project(tmp_path, {"tests/taskLogic.test.js": VITEST},
            devDependencies={"vitest": "^3"})
    ex = Exec()
    assert run_pre_existing_tests(
        ex, str(tmp_path), ["tests/taskLogic.test.js"])[0] is True
    assert ex.ran == ["npx --no-install vitest run tests/taskLogic.test.js"]


@pytest.mark.parametrize("name, text, package, expected", [
    ("a.test.js", GLOBALS, {"devDependencies": {"jest": "29"}},
     "npx --no-install jest --runTestsByPath a.test.js"),
    ("a.test.tsx", GLOBALS, {"dependencies": {"react-scripts": "5"}},
     "npx --no-install react-scripts test --watchAll=false "
     "--runTestsByPath a.test.tsx"),
    ("test/a.js", GLOBALS, {"devDependencies": {"mocha": "10"}},
     "npx --no-install mocha test/a.js"),
    ("a b.test.js", VITEST, {}, 'npx --no-install vitest run "a b.test.js"'),
    ("a.test.js", VITEST, {"scripts": {"test": "vitest --config v.js run"}},
     "npx --no-install vitest run --config v.js a.test.js"),
    ("a.test.js", GLOBALS, {"devDependencies": {"jest": "29"},
                            "scripts": {"test": "jest --config=j.json"}},
     "npx --no-install jest --config j.json --runTestsByPath a.test.js"),
])
def test_each_runner(tmp_path, name, text, package, expected):
    project(tmp_path, {name: text}, **package)
    assert js_test_command(str(tmp_path), name) == expected


def test_it_runs_in_the_package_that_owns_the_file(tmp_path):
    project(tmp_path, {"web/src/a.test.js": GLOBALS})
    (tmp_path / "web/package.json").write_text(
        json.dumps({"devDependencies": {"vitest": "3"}}))
    assert js_test_command(str(tmp_path), "web/src/a.test.js") == \
        "cd web && npx --no-install vitest run src/a.test.js"


@pytest.mark.parametrize("name, text", [
    (SEED_BASENAME_JS, VITEST),
    ("a.test.js", "const test = require('node:test')\ntest('x', () => {})\n"),
    ("a.test.mjs", "import assert from 'node:assert'\nassert.equal(1, 1)\n"),
])
def test_a_plain_script_still_runs_with_node(tmp_path, name, text):
    project(tmp_path, {name: text}, devDependencies={"vitest": "3"})
    assert js_test_command(str(tmp_path), name) == f"node {name}"


@pytest.mark.parametrize("name, text", [
    ("e2e.spec.ts", "import { test } from '@playwright/test'\ntest('x', f)\n"),
    ("a.test.js", GLOBALS),
])
def test_a_file_nothing_here_can_run_is_no_verdict(tmp_path, name, text):
    project(tmp_path, {name: text})
    ex = Exec(ok=False)
    passed, detail = run_pre_existing_tests(ex, str(tmp_path), [name])
    assert passed is None and "no test runner" in detail and not ex.ran


@pytest.mark.parametrize("out, verdict", [
    ("npm error npx canceled due to missing packages and no YES option", None),
    ("SyntaxError: Cannot use import statement outside a module", None),
    ("No test files found, exiting with code 1", None),
    ("AssertionError: expected 1 to be 2\n Tests  1 failed (1)", False),
])
def test_only_a_suite_that_ran_can_fail_the_code(tmp_path, out, verdict):
    project(tmp_path, {"a.test.js": VITEST})
    assert run_pre_existing_tests(
        Exec(False, out), str(tmp_path), ["a.test.js"])[0] is verdict


def test_a_helper_in_the_test_folder_is_not_a_suite(tmp_path):
    from agentchanti.orchestrator.evidence import snapshot_test_files
    project(tmp_path, {
        "tests/setup.js": "import '@testing-library/jest-dom/vitest';\n",
        "tests/a.test.js": VITEST,
        "tests/b.test.js": "for (const n of [1]) test(`x ${n}`, () => {})\n",
        "tests/c.js": "const assert = require('assert')\nassert(1)\n"})
    assert set(snapshot_test_files(str(tmp_path))) == {
        "tests/a.test.js", "tests/b.test.js", "tests/c.js"}


def test_a_build_an_older_test_disagrees_with_is_kept():
    """The branch sits inside `_main_impl`, so the call is read from source."""
    from pathlib import Path
    import agentchanti
    src = (Path(agentchanti.__file__).parent
           / "orchestrator/cli.py").read_text("utf-8")
    after = src.split("nothing outside this run's own output verified it")[-1]
    assert "keep_build(" in after[:700]
    checklist._run = checklist._Run()
    try:
        checklist.keep_build("x")
        assert not checklist.should_fall_back()
    finally:
        checklist._run = None
