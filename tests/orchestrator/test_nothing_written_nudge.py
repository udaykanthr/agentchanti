"""A step that must create a file is told so before its turns run out."""
from unittest.mock import MagicMock

import pytest

from agentchanti.agent_tools import AgentTools
from agentchanti.llm.chat_types import ChatResponse, ToolCall
from agentchanti.orchestrator.agent_loop import run_agent_loop


def _run_cmd(i):
    return ChatResponse(stop_reason="tool_calls", tool_calls=[ToolCall(
        id=f"c{i}", name="run_command", arguments={"command": f"probe {i}"})])


def _write(path):
    return ChatResponse(stop_reason="tool_calls", tool_calls=[ToolCall(
        id="w", name="write_file",
        arguments={"path": path, "content": "x = 1\n"})])


class _LLM:
    def __init__(self, *responses):
        self.responses, self.offers, self.asked = list(responses), [], []

    def chat(self, messages, tools=None):
        self.offers.append({t.name for t in tools or ()})
        self.asked.append(any("nothing has been written yet" in
                              (m.content or "") for m in messages))
        return self.responses.pop(0)


@pytest.fixture
def tools(tmp_path):
    executor = MagicMock()
    executor.run_command.return_value = (True, "fine")
    return AgentTools(project_root=str(tmp_path), executor=executor)


def _loop(llm, tools, **kw):
    return run_agent_loop(llm, tools, "write the tests", "a game", max_turns=8, **kw)


def test_experiments_without_the_file_are_interrupted(tools):
    llm = _LLM(*[_run_cmd(i) for i in range(7)], ChatResponse(text="done", stop_reason="stop"))
    _loop(llm, tools, required_files={"test_x.py"})
    assert llm.asked == [False] * 4 + [True] * 4        # asked after turn 4
    assert "run_command" in llm.offers[4]               # one more chance
    assert "run_command" not in llm.offers[5]
    assert "write_file" in llm.offers[5]


def test_writing_the_file_gives_the_commands_back(tools):
    llm = _LLM(*[_run_cmd(i) for i in range(5)], _write("test_x.py"),
               _run_cmd(6), ChatResponse(text="done", stop_reason="stop"))
    _loop(llm, tools, required_files={"test_x.py"})
    assert "run_command" not in llm.offers[5]
    assert "run_command" in llm.offers[6]


@pytest.mark.parametrize("required", [None, {"exists.py"}])
def test_a_step_with_nothing_to_create_is_left_alone(tools, tmp_path, required):
    (tmp_path / "exists.py").write_text("x = 1\n")
    llm = _LLM(*[_run_cmd(i) for i in range(7)], ChatResponse(text="done", stop_reason="stop"))
    _loop(llm, tools, required_files=required)
    assert not any(llm.asked)
    assert all("run_command" in o for o in llm.offers[:7])
