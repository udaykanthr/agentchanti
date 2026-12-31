"""A JavaScript project's own `npm test` script decides how it is tested."""
import json

import pytest

from agentchanti.language import get_test_framework
from agentchanti.orchestrator.step_handlers import _read_js_project_env


def runner(root, script, **deps):
    (root / "package.json").write_text(json.dumps(
        {"scripts": {"test": script} if script else {},
         "devDependencies": deps}))
    return _read_js_project_env(str(root))["test_runner"]


@pytest.mark.parametrize("script", [
    "node --test", "node test/run.js", "tsx --test", "ava"])
def test_an_unrecognised_script_is_run_as_written(tmp_path, script):
    # Vite alone used to mean Vitest, which finds no tests in these files.
    assert runner(tmp_path, script, vite="6") == "npm"
    for language in ("javascript", "typescript"):
        assert get_test_framework(language, "npm")["command"] == "npm test"


@pytest.mark.parametrize("script, deps, expected", [
    ("vitest run", {}, "vitest"), ("jest", {"vite": "6"}, "vitest"),
    ("mocha", {}, "mocha"), ("ng test", {}, "ng"),
    ('echo "Error: no test specified" && exit 1', {"vite": "6"}, "vitest"),
    ("react-scripts test", {}, "jest"), (None, {"vite": "6"}, "vitest"),
    (None, {}, "jest")])
def test_everything_else_is_chosen_as_before(tmp_path, script, deps, expected):
    assert runner(tmp_path, script, **deps) == expected


def test_the_testing_advice_names_no_other_runner():
    from agentchanti.language_backend import get_backend
    rules = get_backend("typescript").get_test_rules("npm")
    assert "npm test" in rules and "Do not add Jest" in rules
