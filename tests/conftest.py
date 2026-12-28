"""Shared fakes. No test here can reach the internet or use a real key."""
import socket
import sys
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import images
import main
import model
import reader
import research
import runtime
from schemas import (CitationReport, CriticReport, ImagePlan, PassageChoices, Plan, RouterDecision)

PAGE = ("Widgets cut latency by 40 percent in the 2026 benchmark run by Example Labs. "
        "The team measured widgets on twelve machines for a full week. ") * 3


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def blocked(*args, **kwargs):
        raise AssertionError("A test tried to use the internet.")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    for names in runtime.KEY_NAMES.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.setenv("TAVILY_API_KEY", "fake")
    monkeypatch.setattr(images, "OUTPUT_DIR", tmp_path)
    runtime.use_run(runtime.RunContext())


def hit(n, **changes):
    return {"title": f"Widgets source {n}", "url": f"https://site{n}.example/widgets",
            "content": f"Widgets are fast, according to source number {n} in this list.",
            "score": 0.9 - n / 100, **changes}


class ScriptedModel(BaseChatModel):
    """A chat model that replays a list of AIMessages (or raises errors)."""
    script: list

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        step = self.script.pop(0) if self.script else AIMessage(content="Done.")
        if isinstance(step, Exception):
            raise step
        return ChatResult(generations=[ChatGeneration(message=step)])


def call(name, number=1, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{number}"}])


class FakeLLM:
    """Replaces model.generate. Answers by schema and remembers each request."""

    def __init__(self):
        self.requests = []          # (step, text)
        self.research = True
        self.critic_scores = []     # one {section: score} per critic call, else 9
        self.unsupported = []       # one list of claim ids per check, else none
        self.fail = {}              # step -> list of errors to raise first
        self.writes = {}
        self.sections = 3

    def steps(self, name):
        return [text for step, text in self.requests if step == name]

    def __call__(self, schema, messages, step="llm"):
        text = messages[1].content
        self.requests.append((step, text))
        if self.fail.get(step):
            raise self.fail[step].pop(0)
        if schema is RouterDecision:
            return RouterDecision(subject="widgets", needs_research=self.research,
                                  mode="hybrid" if self.research else "closed_book", queries=["widgets", "fast widgets"])
        if schema is PassageChoices:
            return PassageChoices(choices=[{"source_id": "S1", "passage_numbers": [1]}])
        if schema is Plan:
            version = len(self.steps("planner"))
            return Plan(blog_title=f"Widgets v{version}", audience="Students", tone="Clear", tasks=[
                {"id": 50 + n, "title": f"Part {n}", "goal": "Explain widgets", "bullets": ["a", "b", "c"],
                 "target_words": 100} for n in range(1, self.sections + 1)])
        if schema is CitationReport:
            ids = self.unsupported.pop(0) if self.unsupported else []
            return CitationReport(unsupported=[{"claim_id": i} for i in ids])
        if schema is CriticReport:
            scores = self.critic_scores.pop(0) if self.critic_scores else {}
            return CriticReport(reviews=[
                {"section_id": n, "score": scores.get(n, 9), "feedback": f"fix part {n}"}
                for n in range(1, self.sections + 1) if f'<section id="{n}">' in text])
        if schema is ImagePlan:
            return ImagePlan(images=[{"section_id": 2, "alt": "A widget", "caption": "How a widget works.",
                                      "prompt": "draw a widget", "search_query": "widget"}])
        title = text.split("Section title: ")[1].split("\n")[0]
        self.writes[title] = self.writes.get(title, 0) + 1
        cite = " [S1]" if self.research else ""
        return f"## Wrong heading\n\n{title} version {self.writes[title]}. Widgets cut latency by 40 percent{cite}."


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(model, "generate", fake)
    monkeypatch.setattr(model, "agent_model", lambda: ScriptedModel(script=[]))
    monkeypatch.setattr(model, "_groq", lambda: ScriptedModel(
        script=[call("open_page", source_id="S1"), AIMessage(content="Done.")]))
    monkeypatch.setattr(research, "tavily_search", lambda q, s: [hit(1), hit(2), hit(3)])
    monkeypatch.setattr(research, "link_works", lambda url: True)
    monkeypatch.setattr(reader, "fetch_page", lambda url: PAGE)
    return fake


class Run:
    """Drives the real graph with fakes."""

    def __init__(self, output_type="Short report", image_mode="none", topic="Widgets"):
        self.graph = main.build_graph()
        state, self.config = main.new_run(topic, "2026-12-28", output_type, image_mode)
        self.context = runtime.RunContext()
        self.nodes = []
        self._take(main.stream(self.graph, state, self.config, self.context))

    def _take(self, events):
        for node, _ in events:
            self.nodes.append(node)

    def answer(self, **value):
        self._take(main.answer_review(self.graph, value, self.config, self.context))
        return self.review

    def retry(self):
        self._take(main.retry_failed(self.graph, self.config, self.context))

    @property
    def review(self):
        return main.waiting_review(self.graph, self.config)

    @property
    def state(self):
        return self.graph.get_state(self.config).values


@pytest.fixture
def start(llm):
    return Run
