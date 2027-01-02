"""A local model server that is not running is named, not traced."""
import pytest

from agentchanti.llm.base import LLMError, unreachable_model
from agentchanti.orchestrator import cli

# Word for word from a run on 2027-01-02.
REFUSED = (
    "LLM chat failed after 3 retries: HTTPConnectionPool(host='localhost', "
    "port=11434): Max retries exceeded with url: /api/chat (Caused by "
    "NewConnectionError(\"HTTPConnection(host='localhost', port=11434): Failed "
    "to establish a new connection: [WinError 10061] No connection could be "
    "made because the target machine actively refused it\"))")


@pytest.mark.parametrize("text,name", [
    (REFUSED, "Ollama"), (REFUSED.replace("11434", "1234"), "LM Studio"),
    (REFUSED.replace("localhost", "api.openai.com"), ""),
    ("LLM returned empty chat response after all retries", "")])
def test_which_server_is_named(text, name):
    said = unreachable_model(LLMError(text))
    assert name in said and bool(said) is bool(name)


def test_the_run_stops_without_a_traceback(monkeypatch, capsys, tmp_path):
    def fail():
        raise LLMError(REFUSED)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_main_impl", fail)
    for name in ("install_sigint_handler", "_arm_faulthandler",
                 "install_crash_diagnostics"):
        monkeypatch.setattr(cli, name, lambda: None)
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 1 and "Start Ollama" in capsys.readouterr().out
