"""A step that passes its own check by breaking another gets one more go.

Measured 2026-12-30, django-webapp: a view had to redirect to a URL, the
model changed a setting an earlier step had pinned, and the run was rolled
back and ended without the model ever seeing the check it broke.
"""
import inspect
import os
from types import SimpleNamespace

import pytest

from agentchanti.agent_tools import AgentTools
from agentchanti.executor import Executor
from agentchanti.llm.chat_types import ChatResponse, ToolCall
from agentchanti.orchestrator import cli
from agentchanti.orchestrator.cli import _enforce_monotonic_gates
from agentchanti.orchestrator.gate_retry import make_retry
from agentchanti.orchestrator.wave_snapshots import (
    ProjectSnapshots, get_gate_ledger)

# Text checks rather than imports: a .pyc can hide a same-size edit.
EARLIER = "python -c \"assert 'A' in open('settings.py').read()\""
OWN = "python -c \"assert 'url' in open('view.py').read()\""
THIRD = "python -c \"assert 'keep' in open('other.py').read()\""


def put(path, body):
    return ChatResponse(tool_calls=[ToolCall(
        name="write_file", arguments={"path": path, "content": body},
        id="w")], stop_reason="tool_calls")


def sh(cmd):
    return ChatResponse(tool_calls=[ToolCall(
        name="run_command", arguments={"command": cmd}, id="r")],
        stop_reason="tool_calls")


DONE = ChatResponse(text="done", stop_reason="stop")


class LLM:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None):
        self.seen.append("\n".join(m.content or "" for m in messages))
        reply = self.replies.pop(0) if self.replies else DONE
        if isinstance(reply, Exception):
            raise reply
        return reply


def write(rel, text):
    with open(rel, "w", encoding="utf-8") as fh:
        fh.write(text)


def read(rel):
    with open(rel, encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture
def broken(tmp_path, monkeypatch):
    """Step 2.1 passed its own check by overwriting step 1.1's setting."""
    monkeypatch.chdir(tmp_path)
    ledger = get_gate_ledger()
    ledger.reset()
    write("settings.py", "A\n")
    write("other.py", "keep\n")
    write("test_app.py", "original\n")
    snaps = ProjectSnapshots(str(tmp_path))
    assert snaps.start()
    ledger.record(EARLIER, "1.1")
    ledger.record(THIRD, "1.2")
    snaps.commit_wave("wave 1")
    snaps.mark_green()
    write("settings.py", "B\n")
    write("view.py", "url\n")

    def enforce(llm, own=OWN, max_turns=4):
        if own:
            ledger.record(own, "2.1")
        step = SimpleNamespace(id="2.1", index=1, target_files=["view.py"],
                               verify_cmd=OWN)
        retry = make_retry(
            plan_steps=[step], step_texts=["Write the view"], ledger=ledger,
            root=str(tmp_path), llm_client=llm,
            tools=AgentTools(project_root=str(tmp_path), executor=Executor()),
            task="task", language="python", max_turns=max_turns)
        return _enforce_monotonic_gates(snaps, Executor(), "wave 2",
                                        retry=retry)
    yield SimpleNamespace(enforce=enforce, snaps=snaps)
    ledger.reset()


def rolled_back():
    return read("settings.py") == "A\n" and not os.path.exists("view.py")


def test_the_step_sees_what_it_broke_and_keeps_its_work(broken):
    green = broken.snaps.last_green_sha()
    llm = LLM(put("settings.py", "A\n"))
    assert broken.enforce(llm)
    assert read("settings.py") == "A\n" and read("view.py") == "url\n"
    assert broken.snaps.last_green_sha() != green
    assert len(llm.seen) == 1
    assert EARLIER in llm.seen[0] and OWN in llm.seen[0]
    assert "AssertionError" in llm.seen[0]


def test_undoing_the_steps_work_does_not_end_the_retry(broken):
    """The broken check is green again at once, and that is not enough."""
    llm = LLM(put("view.py", "nothing\n"), put("settings.py", "A\n"),
              put("view.py", "url\n"))
    assert broken.enforce(llm)
    assert len(llm.seen) == 3
    assert read("view.py") == "url\n"
    assert "must pass as well" in llm.seen[2]


def test_running_the_first_check_by_hand_does_not_skip_the_others(broken):
    llm = LLM(put("view.py", "nothing\n"), put("settings.py", "A\n"),
              sh(EARLIER), put("view.py", "url\n"))
    assert broken.enforce(llm)
    assert len(llm.seen) == 4 and read("view.py") == "url\n"


@pytest.mark.parametrize("replies", [
    # Never fixes it.
    [put("settings.py", "C\n"), put("settings.py", "D\n")],
    # Fixes it by breaking a third check nobody mentioned.
    [put("other.py", "gone\n"), put("settings.py", "A\n")],
    # Fixes it, and edits a test on the way.
    [put("test_app.py", "weaker\n"), put("settings.py", "A\n")],
    # Fixes it, and deletes a test.
    [ChatResponse(tool_calls=[ToolCall(name="run_command", arguments={
        "command": "python -c \"import os; os.remove('test_app.py')\""},
        id="r")], stop_reason="tool_calls"), put("settings.py", "A\n")],
    [RuntimeError("provider down")],
], ids=["unfixed", "third-check", "test-edited", "test-deleted", "raises"])
def test_anything_less_still_rolls_back(broken, replies):
    assert not broken.enforce(LLM(*replies))
    assert rolled_back()
    assert read("other.py") == "keep\n" and read("test_app.py") == "original\n"


def test_a_step_with_no_check_of_its_own_is_not_retried(broken):
    """Nothing would notice the retry throwing the step's work away."""
    llm = LLM(put("settings.py", "A\n"))
    assert not broken.enforce(llm, own=None)
    assert not llm.seen and rolled_back()


def test_it_is_tried_once(broken):
    llm = LLM(*[put("settings.py", f"{i}\n") for i in range(20)])
    assert not broken.enforce(llm, max_turns=3)
    assert len(llm.seen) <= 3


def test_a_green_wave_never_calls_the_model(broken):
    write("settings.py", "A\n")
    llm = LLM()
    assert broken.enforce(llm) and not llm.seen


def test_the_wave_loop_passes_the_retry():
    """The wiring: a missing argument is invisible to every test above."""
    src = inspect.getsource(cli)
    assert "retry=_retry" in src and "make_retry(" in src
