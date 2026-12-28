import groq
import httpx
import httpx2
import pytest
from google.genai import errors
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

import model
import runtime
from schemas import CitationReport

MESSAGES = [SystemMessage(content="s"), HumanMessage(content="h")]


def rate_limit(retry_after):
    response = httpx.Response(429, headers={"retry-after": retry_after}, request=httpx.Request("POST", "https://x"))
    return groq.RateLimitError("slow down", response=response, body=None)


class FakeGemini:
    def __init__(self, result):
        self.models, self.result = self, result

    def generate_content(self, **kwargs):
        if isinstance(self.result, Exception):
            raise self.result
        return type("R", (), {"text": self.result})()


class FakeGroq:
    def __init__(self, *results):
        self.results, self.count = list(results), 0

    def with_structured_output(self, schema, method):
        return self

    def invoke(self, messages):
        self.count += 1
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def context(monkeypatch):
    monkeypatch.setattr(model, "sleep", lambda s: None)
    ctx = runtime.RunContext(keys={"GEMINI_API_KEY": "fake"})
    runtime.use_run(ctx)
    return ctx


def test_gemini_is_first(monkeypatch, context):
    fake = FakeGroq()
    monkeypatch.setattr(model, "_gemini_client", lambda key: FakeGemini("hello"))
    monkeypatch.setattr(model, "_groq", lambda: fake)
    assert model.generate(None, MESSAGES, "writer") == "hello"
    assert fake.count == 0 and context.calls == [("writer", "gemini")]


@pytest.mark.parametrize("bad", [errors.ClientError(429, {"error": {}}), "", "not json",
                                 httpx2.ReadTimeout("slow"), httpx2.ConnectError("down")])
def test_groq_is_the_fallback(monkeypatch, context, bad):
    monkeypatch.setattr(model, "_gemini_client", lambda key: FakeGemini(bad))
    monkeypatch.setattr(model, "_groq", lambda: FakeGroq(CitationReport()))
    assert model.generate(CitationReport, MESSAGES) == CitationReport()
    assert [p for _, p in context.calls] == ["gemini", "groq"]


def test_groq_waits_then_works_and_gives_up_after_4(monkeypatch, context):
    fake = FakeGroq(rate_limit("1"), rate_limit("1"), "ok")
    assert model.invoke_groq(fake, MESSAGES) == "ok" and fake.count == 3
    fake = FakeGroq(*[rate_limit("1")] * 9)
    with pytest.raises(groq.RateLimitError):
        model.invoke_groq(fake, MESSAGES)
    assert fake.count == 4


def test_daily_quota_is_not_retried(context):
    fake = FakeGroq(rate_limit("3600"))
    with pytest.raises(groq.RateLimitError):
        model.invoke_groq(fake, MESSAGES)
    assert fake.count == 1


def test_sidebar_key_overrides_env_and_is_hidden(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "from-env")
    assert runtime.get_key("GEMINI_API_KEY") == "from-env"      # old name still works
    ctx = runtime.RunContext(keys={"GEMINI_API_KEY": "typed-secret"})
    runtime.use_run(ctx)
    assert runtime.get_key("GEMINI_API_KEY") == "typed-secret"
    assert "typed-secret" not in repr(ctx)


@pytest.mark.parametrize("failure", [ChatGoogleGenerativeAIError("429"), httpx2.ReadTimeout("slow")])
def test_agent_switches_to_groq_and_stays_there(monkeypatch, context, failure):
    from conftest import ScriptedModel, call
    from langchain.agents import create_agent
    from langchain_core.tools import tool

    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    gemini = ScriptedModel(script=[call("ping", 1), failure])
    groq_model = ScriptedModel(script=[call("ping", 2), AIMessage(content="end")])
    monkeypatch.setattr(model, "_gemini_chat", lambda key: gemini)
    monkeypatch.setattr(model, "_groq", lambda: groq_model)
    agent = create_agent(model.agent_model(), [ping], middleware=[model.GeminiThenGroq("reader")])
    result = agent.invoke({"messages": [HumanMessage(content="go")]})
    assert result["messages"][-1].content == "end"
    assert [p for _, p in context.calls] == ["gemini", "gemini", "groq", "groq"]


def test_missing_keys(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(model.MissingKeyError):
        model.generate(None, MESSAGES)
