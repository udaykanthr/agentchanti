"""Ground truth must not be decided by a contract the pipeline wrote.

Measured 2026-12-28, snake-strict on glm-5.3: all six external probes
passed and the row read FAIL, because the task's first ground-truth check,
`python -m unittest -v`, discovers from the root and so collected the
pipeline's own `test_acceptance_contract.py`. That contract drove the snake
straight for 4 s on a 20-wide grid at 0.12 s a tile and asserted it was
still alive. The pipeline had correctly refused to let it convict.
"""
import subprocess
import sys
from pathlib import Path

from agentchanti.orchestrator.acceptance_seed import _header
from benchmarks.run_ab import (
    _HIDDEN_SUFFIX, _hide_seeded_contracts, _restore_hidden,
)

FAILING = ("import unittest\n\nclass T(unittest.TestCase):\n"
           "    def test_x(self):\n        self.assertEqual(1, 2)\n")


def _write_seeded(root: Path, name="test_acceptance_contract.py") -> Path:
    p = root / name
    p.write_text(_header("snake", FAILING) + FAILING, encoding="utf-8")
    return p


def test_a_seeded_contract_is_set_aside_and_put_back(tmp_path):
    seeded = _write_seeded(tmp_path)
    before = seeded.read_bytes()
    hidden = _hide_seeded_contracts(tmp_path)
    assert [o.name for o, _a in hidden] == [seeded.name]
    assert not seeded.exists()
    assert (tmp_path / (seeded.name + _HIDDEN_SUFFIX)).exists()
    _restore_hidden(hidden)
    assert seeded.read_bytes() == before


def test_root_discovery_no_longer_collects_it(tmp_path):
    """The measured shape: root `unittest` with the agent's own green suite."""
    _write_seeded(tmp_path)
    (tmp_path / "test_mine.py").write_text(
        "import unittest\n\nclass M(unittest.TestCase):\n"
        "    def test_ok(self):\n        self.assertTrue(True)\n",
        encoding="utf-8")
    run = lambda: subprocess.run([sys.executable, "-m", "unittest"],  # noqa: E731
                                 cwd=tmp_path, capture_output=True).returncode
    assert run() != 0                       # what the harness used to see
    hidden = _hide_seeded_contracts(tmp_path)
    try:
        assert run() == 0
    finally:
        _restore_hidden(hidden)


def test_an_agent_file_with_the_same_name_is_still_judged(tmp_path):
    """Decided by the seed header, never by the file name."""
    (tmp_path / "test_acceptance_contract.py").write_text(FAILING,
                                                          encoding="utf-8")
    assert _hide_seeded_contracts(tmp_path) == []


def test_the_shipped_js_contract_is_set_aside_too(tmp_path):
    """vitest's default include matches `acceptance.contract.test.mjs`."""
    from agentchanti.orchestrator.acceptance_seed import (
        SEED_BASENAME_JS, _seed_js_builtin)
    _seed_js_builtin("todo", str(tmp_path / SEED_BASENAME_JS))
    hidden = _hide_seeded_contracts(tmp_path)
    assert [o.name for o, _a in hidden] == [SEED_BASENAME_JS]
    _restore_hidden(hidden)
