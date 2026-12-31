"""An account with no credit is reported once, not retried as a rate limit."""
import json

import pytest
import requests

from agentchanti.cli_display import CLIDisplay
from agentchanti.kb.local.embedder import _embed_batch
from agentchanti.llm import base
from agentchanti.llm.anthropic_client import AnthropicClient
from agentchanti.llm.base import LLMError, OutOfCreditError
from agentchanti.llm.openai_client import OpenAIClient
from agentchanti.llm.chat_types import Message

OPENAI = (429, {"error": {
    "message": "You have no credits remaining. Add credits to continue.",
    "type": "insufficient_quota", "code": "credit_balance_exhausted"}})
ANTHROPIC = (400, {"type": "error", "error": {
    "type": "invalid_request_error",
    "message": "Your credit balance is too low to access the Anthropic API."}})
PAYMENT = (402, {"error": {"message": "Insufficient Balance"}})
RATE_LIMIT = (429, {"error": {
    "message": "Rate limit reached for requests", "code": "rate_limit_exceeded"}})


@pytest.fixture
def post(monkeypatch):
    calls = []
    base.reset_out_of_credit()
    monkeypatch.setattr(base.time, "sleep", lambda _s: None)

    def answer(status, body):
        def fake(url, **_kw):
            calls.append(url)
            r = requests.Response()
            r.status_code, r.url = status, url
            r._content = json.dumps(body).encode()
            return r
        monkeypatch.setattr(requests, "post", fake)
        return calls
    yield answer
    base.reset_out_of_credit()


def _client(cls, host):
    return cls(base_url=f"https://api.{host}/v1", model="m", api_key="k")


@pytest.mark.parametrize("cls, host, reply", [
    (OpenAIClient, "openai.com", OPENAI),
    (OpenAIClient, "deepseek.com", PAYMENT),
    (AnthropicClient, "anthropic.com", ANTHROPIC)])
@pytest.mark.parametrize("call", [
    lambda c: c.chat([Message(role="user", content="hi")]),
    lambda c: c.generate_response("hi")])
def test_one_request_and_a_plain_reason(post, cls, host, reply, call):
    calls = post(*reply)
    with pytest.raises(OutOfCreditError, match=f"{host} is out of credit"):
        call(_client(cls, host))
    assert len(calls) == 1
    assert host in base.out_of_credit_notice()


def test_a_rate_limit_is_still_retried(post):
    calls = post(*RATE_LIMIT)
    with pytest.raises(LLMError) as error:
        _client(OpenAIClient, "openai.com").generate_response("hi")
    assert not isinstance(error.value, OutOfCreditError)
    assert len(calls) == 3 and not base.out_of_credit_notice()


def test_embeddings_do_not_ask_once_per_text(post):
    calls = post(*OPENAI)
    with pytest.raises(RuntimeError, match="out of credit"):
        _embed_batch(_client(OpenAIClient, "openai.com"), ["a", "b", "c"], "e")
    assert len(calls) == 1
    # Search falls back to keywords, so this alone never explains a failure.
    assert not base.out_of_credit_notice()


def test_the_summary_says_why_the_run_stopped(post, capsys):
    post(*OPENAI)
    with pytest.raises(OutOfCreditError):
        _client(OpenAIClient, "openai.com").generate_response("hi")
    CLIDisplay("task").finish(success=False)
    out = capsys.readouterr().out
    assert "out of credit" in out and "Some tasks failed" not in out
