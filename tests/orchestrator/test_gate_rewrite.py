"""A crashing check may get a new setup, never weaker claims."""
import pytest

from agentchanti.agent_tools import AgentTools
from agentchanti.executor import Executor
from agentchanti.orchestrator import gate_integrity, gate_rewrite as gr
from agentchanti.orchestrator.evidence import Evidence

OLD = ("import json; from shop import total; "
       "rates = json.loads(None); cart = total([2, 3]); "
       "assert cart == 5 and rates == {}")
FIXED = OLD.replace("json.loads(None)", "json.loads('{}')")
CRASH = ("exit: failure\nTraceback (most recent call last):\n"
         "  File \"<string>\", line 1\nTypeError: must be str, not NoneType")


def _ours(module):
    return module == "shop"


@pytest.mark.parametrize("new", [
    FIXED,
    "import os; " + FIXED,
    FIXED + "; print('done')",
    "import json, contextlib\nfrom shop import total\n"
    "with contextlib.nullcontext():\n    rates = {}\n"
    "    cart = total([2, 3])\n    assert cart == 5 and rates == {}",
])
def test_a_new_setup_is_allowed(new):
    assert gr.same_claims(OLD, new, _ours)


@pytest.mark.parametrize("new", [
    FIXED.replace("cart == 5", "cart"),                     # weaker claim
    FIXED.replace("cart == 5 and ", ""),                    # dropped
    FIXED.split("; assert")[0],                             # no claim
    FIXED.replace("total([2, 3])", "5"),                    # not asked
    FIXED.replace("; assert", "; cart = 5; total = 1; assert"),
    FIXED.replace("; rates", "; total = lambda x: 5; rates"),
    FIXED.replace("; rates", "; from fake import total; rates"),
    "from unittest.mock import patch; patch('shop.total').start(); " + FIXED,
    "import sys; sys.modules['shop'] = 1; " + FIXED,
    FIXED.replace("; assert", "; import sys; sys.exit(0); assert"),
    "try:\n    " + FIXED.replace("; ", "\n    ") + "\nexcept Exception: pass",
    "if False:\n    " + FIXED.replace("; ", "\n    "),
    "KEEP",
    "",
])
def test_a_changed_claim_is_refused(new):
    assert not gr.same_claims(OLD, new, _ours)


@pytest.mark.parametrize("tail, crash", [
    ("TypeError: unhashable type: 'list'", True),
    ("django.db.utils.OperationalError: no such table: auth_user", True),
    ("AssertionError", False),
    ("AssertionError: 4 != 5", False),
    ("ModuleNotFoundError: No module named 'shop'", False),
])
def test_what_counts_as_a_crash(tail, crash):
    out = f"Traceback (most recent call last):\n  File \"x\", line 1\n{tail}"
    assert gr.crashed(out) is crash
    assert not gr.crashed(tail)


class _LLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate_response(self, prompt):
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture
def shop(tmp_path):
    gr.reset_rewritten()
    gate_integrity.reset_repairs()
    (tmp_path / "shop.py").write_text("def total(xs):\n    return sum(xs)\n")
    yield AgentTools(project_root=str(tmp_path), executor=Executor())
    gr.reset_rewritten()
    gate_integrity.reset_repairs()


def _try(tools, reply=FIXED):
    cmd = f'python -c "{OLD}"'
    red = gr.run_gate(tools, cmd)
    new = gr.rewrite_crashed_gate(cmd, red, "the total", _LLM(reply),
                                  root=tools.project_root)
    return cmd, new, gr.adopt_if_it_passes(cmd, new, tools)


def test_the_corrected_check_is_used_from_then_on(shop):
    cmd, new, adopted = _try(shop)
    assert adopted
    assert gate_integrity.effective_gate(cmd) == new
    assert gr.rewritten_gates() == [new]


def test_wrong_code_still_fails(shop, tmp_path):
    (tmp_path / "shop.py").write_text("def total(xs):\n    return 0\n")
    cmd, new, adopted = _try(shop)
    assert new and not adopted
    assert gate_integrity.effective_gate(cmd) == cmd
    assert not gr.rewritten_gates()


def test_a_verdict_costs_no_model_call(shop):
    llm = _LLM(FIXED)
    out = CRASH.replace("TypeError: must be str, not NoneType",
                        "AssertionError")
    assert gr.rewrite_crashed_gate(f'python -c "{OLD}"', out, "", llm,
                                   root=shop.project_root) is None
    assert not llm.prompts


@pytest.mark.parametrize("cmd", [
    "python -m pytest", "npm test", 'node -e "process.exit(1)"',
    f'python -c "{OLD}" && python -c "{OLD}"',
    f'python -c "{OLD}" > out.txt',
])
def test_only_a_lone_inline_python_check(shop, cmd):
    llm = _LLM(FIXED)
    assert gr.rewrite_crashed_gate(cmd, CRASH, "", llm,
                                   root=shop.project_root) is None
    assert not llm.prompts


def test_the_launcher_is_kept(shop, tmp_path):
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "shop.py").write_text("total = sum\n")
    (tmp_path / "shop.py").unlink()
    new = gr.rewrite_crashed_gate(
        f'cd site && python manage.py shell -c "{OLD}"', CRASH, "",
        _LLM(f"```python\n{FIXED}\n```"), root=str(tmp_path))
    assert new.startswith('cd site && python manage.py shell -c "import json;')


@pytest.mark.parametrize("code, recovery, step_ok, loops", [
    ("def total(xs):\n    return sum(xs)\n", False, True, 0),
    ("def total(xs):\n    return 0\n", False, False, 1),
])
def test_the_failed_step(shop, tmp_path, monkeypatch, code, recovery,
                         step_ok, loops):
    """Right code: done without 8 more turns. Wrong code: still fails."""
    from unittest.mock import MagicMock

    from agentchanti.orchestrator import agent_loop
    from agentchanti.orchestrator.memory import FileMemory
    from agentchanti.orchestrator.pipeline import _run_diagnosis_loop
    from agentchanti.orchestrator.plan_step import PlanStep
    from agentchanti.orchestrator.wave_snapshots import get_gate_ledger

    (tmp_path / "shop.py").write_text(code)
    monkeypatch.chdir(tmp_path)
    get_gate_ledger().reset()
    loop = MagicMock(return_value=(recovery, "still failing"))
    monkeypatch.setattr(agent_loop, "run_recovery_loop", loop)
    llm, display, cfg = MagicMock(), MagicMock(), MagicMock()
    llm.generate_response.return_value = FIXED
    llm.supports_tools.return_value = True
    display.steps = [{"type": "CODE"}]
    cfg.AGENT_LOOP, cfg.AGENT_LOOP_MAX_TURNS = True, 8
    cmd = f'python -c "{OLD}"'
    step = PlanStep(id="1.1", step_type="CODE", index=0, verify_cmd=cmd,
                    target_files=["shop.py"])
    ok = _run_diagnosis_loop(
        0, "the total", CRASH, steps=["s"], llm_client=llm,
        executor=Executor(), coder=MagicMock(), reviewer=MagicMock(),
        tester=MagicMock(), task="t", memory=FileMemory(), display=display,
        language="python", cfg=cfg, plan_step=step)
    assert ok is step_ok
    assert loop.call_count == loops
    if step_ok:
        assert list(get_gate_ledger()._gates) == gr.rewritten_gates()
    get_gate_ledger().reset()


def test_the_summary_says_so():
    ev = Evidence(True, "pre-existing-tests", "ok", rewritten=1)
    assert "setup" in ev.set_aside_note and ev.set_aside_note in ev.log_line()
