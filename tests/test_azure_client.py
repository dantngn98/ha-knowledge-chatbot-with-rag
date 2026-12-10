"""AzureChatClient request shaping and fallbacks, with the OpenAI SDK mocked out."""
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from omega_rag.config import Settings
from omega_rag.harness import AzureChatClient, ContentFiltered, Harness, Budget
from omega_rag.schemas import RAGAnswer, strict_json_schema

S = Settings(azure_endpoint="https://res.openai.azure.com", azure_api_key="k", chat_deployment="dep")
GOOD = json.dumps({"status": "not_found", "answer": "", "citations": []})


def resp(text=GOOD, finish="stop"):
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=12))
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=text))],
                           usage=usage, model="dep-2026")


def bad_request(msg):
    r = httpx.Response(400, request=httpx.Request("POST", "https://x"))
    return openai.BadRequestError(msg, response=r, body=None)


class MockCompletions:
    def __init__(self, behaviors):
        self.behaviors, self.calls = list(behaviors), []

    def create(self, **kw):
        self.calls.append(kw)
        b = self.behaviors.pop(0)
        if isinstance(b, Exception):
            raise b
        return b


def client_with(behaviors):
    c = AzureChatClient(S)
    fake = MockCompletions(behaviors)
    c.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return c, fake


def test_base_url_and_no_temperature():
    assert S.azure_base_url() == "https://res.openai.azure.com/openai/v1/"
    c, fake = client_with([resp()])
    out = c.complete("sys", "user", "RAGAnswer", strict_json_schema(RAGAnswer), 500)
    kw = fake.calls[0]
    assert "temperature" not in kw and kw["max_completion_tokens"] == 500
    assert kw["response_format"]["type"] == "json_schema" and kw["response_format"]["json_schema"]["strict"]
    assert (out.input_tokens, out.output_tokens, out.reasoning_tokens) == (100, 20, 12)


def test_content_filter_raises():
    c, _ = client_with([bad_request("The response was filtered due to content_filter")])
    with pytest.raises(ContentFiltered):
        c.complete("s", "u", "RAGAnswer", {}, 10)


def test_harness_retries_openai_rate_limit():
    rl = openai.RateLimitError("429", response=httpx.Response(429, headers={"retry-after": "0"},
                                                              request=httpx.Request("POST", "https://x")), body=None)
    c, fake = client_with([rl, resp()])
    h = Harness(c, S, Budget(S), sleep=lambda s: None)
    parsed, rec = h.call("rag", "sys", "user", RAGAnswer)
    assert parsed is not None and rec.attempts == 2 and len(fake.calls) == 2


def test_missing_credentials_message():
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_ENDPOINT"):
        AzureChatClient(Settings())
