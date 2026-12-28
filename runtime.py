"""Per-run settings that must NOT go into the graph state: API keys, call log.

LangGraph saves the whole state in its checkpointer, so keys never go there.
A ContextVar is like a global variable that is separate for each run, and
LangGraph passes it on to its worker threads.
"""
from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

# The first name is the main one. The others are accepted too.
KEY_NAMES = {
    "GEMINI_API_KEY": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "GROQ_API_KEY": ("GROQ_API_KEY",),
    "TAVILY_API_KEY": ("TAVILY_API_KEY",),
}


@dataclass
class RunContext:
    keys: dict = field(default_factory=dict, repr=False)  # typed in the sidebar
    calls: list = field(default_factory=list)             # (step, provider)


_current: ContextVar[RunContext | None] = ContextVar("run_context", default=None)


def use_run(context: RunContext) -> None:
    _current.set(context)


def get_key(name: str) -> str:
    """Sidebar key first, then .env / environment."""
    context = _current.get()
    typed = (context.keys.get(name) or "").strip() if context else ""
    if typed:
        return typed
    for env_name in KEY_NAMES[name]:
        value = (os.getenv(env_name) or "").strip()
        if value:
            return value
    return ""


def missing_keys() -> list[str]:
    return [name for name in KEY_NAMES if not get_key(name)]


def record_call(step: str, provider: str) -> None:
    context = _current.get()
    if context is not None:
        context.calls.append((step, provider))
