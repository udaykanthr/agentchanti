"""Recovery is held to the declared files, and a red gate is shown.

Both measured 2026-12-29 on gpt-5.6-terra. django-webapp: recovery ended on
a green gate with five declared templates unwritten and the step was marked
complete. react-todo: 29,256 characters of test failure were dropped after
an edit, and the model spent 8 turns without seeing the cause.
"""
import inspect
import os
from unittest.mock import MagicMock

import pytest

from agentchanti.agent_tools import AgentTools
from agentchanti.llm.chat_types import ChatResponse, ToolCall
from agentchanti.orchestrator import pipeline
from agentchanti.orchestrator.agent_loop import (
    run_agent_loop, run_recovery_loop,
)

GATE = "python -m pytest -q"


def write(path, body="x = 1\n"):
    return ChatResponse(tool_calls=[ToolCall(
        name="write_file", arguments={"path": path, "content": body},
        id="w")], stop_reason="tool_calls")


def run(cmd):
    return ChatResponse(tool_calls=[ToolCall(
        name="run_command", arguments={"command": cmd}, id="r")],
        stop_reason="tool_calls")


@pytest.fixture
def ex():
    e = MagicMock()
    e.last_exit_code = 1
    return e


@pytest.fixture
def tools(tmp_path, ex):
    return AgentTools(project_root=str(tmp_path), executor=ex)


class LLM:
    """Records each prompt as it was sent; the loop reuses one list."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None):
        self.seen.append([(m.role, m.content or "") for m in messages])
        return self.replies.pop(0)


def test_recovery_does_not_stop_while_a_declared_file_is_missing(
        tools, ex, tmp_path):
    ex.run_command.return_value = (True, "3 passed")
    llm = LLM(write("a.py"), write("b.py"))
    ok, _ = run_recovery_loop(llm, tools, "step", "task", "err",
                              verify_cmd=GATE,
                              required_files={"a.py", "b.py"})
    assert ok and os.path.exists(tmp_path / "b.py")
    # Named before the first turn, not one green gate at a time.
    assert "a.py, b.py" in llm.seen[0][-1][1]


def test_recovery_without_targets_still_stops_at_the_green_gate(tools, ex):
    ex.run_command.return_value = (True, "3 passed")
    llm = LLM(write("a.py"))
    assert run_recovery_loop(llm, tools, "s", "t", "err", verify_cmd=GATE)[0]
    assert len(llm.seen) == 1


def test_the_diagnosis_loop_passes_the_declared_targets():
    src = inspect.getsource(pipeline._run_diagnosis_loop)
    call = src[src.index("run_recovery_loop(\n"):]
    assert "required_files=_rec_targets" in call[:call.index("except Exc")]
    assert '_rec_targets = set(getattr(plan_step, "target_files"' in src


def test_a_failing_check_after_an_edit_is_shown(tools, ex):
    ex.run_command.side_effect = [
        (False, "1 failed\nAssertionError: expected 2 got 3"),
        (True, "1 passed")]
    llm = LLM(write("a.py"), write("a.py", "x = 2\n"))
    assert run_agent_loop(llm, tools, "s", "t", max_turns=5,
                          verify_cmd=GATE)[0]
    role, text = llm.seen[1][-1]
    assert role == "user"
    assert "expected 2 got 3" in text and GATE in text


def test_an_unchanged_failure_is_not_repeated_in_full(tools, ex):
    same = (False, "1 failed\nAssertionError: expected 2 got 3")
    ex.run_command.side_effect = [same, same, (True, "1 passed")]
    llm = LLM(write("a.py"), write("a.py", "x = 2\n"), write("a.py", "x=3\n"))
    assert run_agent_loop(llm, tools, "s", "t", max_turns=6,
                          verify_cmd=GATE)[0]
    text = llm.seen[2][-1][1]
    assert "identical" in text and "expected 2" not in text


def test_a_long_failure_is_capped_but_keeps_its_end(tools, ex):
    ex.run_command.side_effect = [
        (False, "noise\n" * 5000 + "NoReverseMatch: 'home'"),
        (True, "1 passed")]
    llm = LLM(write("a.py"), write("a.py", "x = 2\n"))
    run_agent_loop(llm, tools, "s", "t", max_turns=5, verify_cmd=GATE)
    text = llm.seen[1][-1][1]
    assert "NoReverseMatch" in text and len(text) < 2500


def test_unwritten_targets_are_named_with_the_failure(tools, ex):
    ex.run_command.side_effect = [(False, "no b"), (True, "1 passed")]
    llm = LLM(write("a.py"), write("b.py"))
    assert run_agent_loop(llm, tools, "s", "t", max_turns=5, verify_cmd=GATE,
                          required_files={"a.py", "b.py"})[0]
    assert "not written yet: b.py" in llm.seen[1][-1][1]


def test_output_the_model_already_has_is_not_sent_twice(tools, ex):
    ex.run_command.side_effect = [
        (False, "boom one"),                      # check after the edit
        (False, "boom two"), (False, "boom two"),  # its own run, then ours
        (True, "ok")]
    llm = LLM(write("a.py"), run(GATE), write("a.py", "x = 2\n"))
    assert run_agent_loop(llm, tools, "s", "t", max_turns=6,
                          verify_cmd=GATE)[0]
    assert llm.seen[2][-1][0] == "tool"
    assert sum("boom two" in c for _r, c in llm.seen[2]) == 1
