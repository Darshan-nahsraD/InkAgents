"""Gemini first, Groq as the fallback. Every LLM call in the project is here."""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from threading import Lock
from time import sleep

import httpx
import httpx2
from google import genai
from google.genai import errors, types
from groq import BadRequestError, RateLimitError
from langchain.agents.middleware import AgentMiddleware
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from langchain_groq import ChatGroq
from pydantic import ValidationError

from config import GEMINI_MODEL, GROQ_MAX_ATTEMPTS, GROQ_MAX_WAIT_SECONDS, GROQ_MODEL
from runtime import get_key, record_call

logger = logging.getLogger(__name__)

# google-genai uses httpx2, so its timeouts are httpx2 errors, not httpx errors.
GEMINI_ERRORS = (errors.APIError, ChatGoogleGenerativeAIError,
                 httpx.TransportError, httpx2.TransportError)


class MissingKeyError(RuntimeError):
    pass


# --- Clients. Cached per key, so a key typed in the sidebar gets its own client.

@lru_cache(maxsize=4)
def _gemini_client(key: str):
    options = types.HttpOptions(timeout=60000, retry_options=types.HttpRetryOptions(attempts=1))
    return genai.Client(api_key=key, http_options=options)


@lru_cache(maxsize=4)
def _groq_client(key: str):
    return ChatGroq(model=GROQ_MODEL, api_key=key, timeout=30, max_retries=0)


@lru_cache(maxsize=4)
def _gemini_chat(key: str):
    """The same Gemini model in LangChain form, needed for tool calling."""
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, api_key=key, timeout=60, max_retries=1)


def _groq():
    key = get_key("GROQ_API_KEY")
    if not key:
        raise MissingKeyError("Gemini was not available and GROQ_API_KEY is not set.")
    return _groq_client(key)


# --- Normal calls (router, planner, writers, critic, ...)

def generate(schema, messages, step: str = "llm"):
    """Return text (schema=None) or a filled Pydantic object."""
    key = get_key("GEMINI_API_KEY")
    if key:
        config = types.GenerateContentConfig(system_instruction=messages[0].content)
        if schema:
            config.response_mime_type = "application/json"
            config.response_json_schema = schema.model_json_schema()
        try:
            record_call(step, "gemini")
            response = _gemini_client(key).models.generate_content(
                model=GEMINI_MODEL, contents=messages[1].content, config=config
            )
            if response.text:
                return schema.model_validate_json(response.text) if schema else response.text
            logger.warning("Gemini returned no text. Trying Groq.")
        except (*GEMINI_ERRORS, ValidationError) as error:
            logger.warning("Gemini failed (%s). Trying Groq.", getattr(error, "code", type(error).__name__))

    groq = _groq()
    if schema is None:
        return invoke_groq(groq, messages, step).content
    return invoke_groq(groq.with_structured_output(schema, method="function_calling"), messages, step)


_request_lock = Lock()


def invoke_groq(runnable, messages, step: str = "llm"):
    return call_groq(lambda: runnable.invoke(messages), step)


def call_groq(action, step: str = "llm"):
    """Run one Groq request at a time and wait when Groq says 'slow down'."""
    with _request_lock:
        for attempt in range(GROQ_MAX_ATTEMPTS):
            try:
                record_call(step, "groq")
                return action()
            except RateLimitError as error:
                if attempt == GROQ_MAX_ATTEMPTS - 1:
                    raise
                retry_after = error.response.headers.get("retry-after", "")
                if re.fullmatch(r"\d+(?:\.\d+)?", retry_after):
                    delay = float(retry_after)
                else:
                    match = re.search(r"try again in (\d+(?:\.\d+)?)(ms|s)\b", str(error))
                    delay = float(match[1]) / (1000 if match[2] == "ms" else 1) if match else 60
                if delay > GROQ_MAX_WAIT_SECONDS:
                    raise
                sleep(delay + 1)


def is_bad_output(error: Exception) -> bool:
    """True when the LLM answered, but not in the format we asked for."""
    if isinstance(error, (OutputParserException, ValidationError)):
        return True
    if isinstance(error, BadRequestError):
        body = error.body if isinstance(error.body, dict) else {}
        details = body.get("error", body)
        return isinstance(details, dict) and details.get("code") in {
            "json_validate_failed", "tool_use_failed"}
    return False


# --- Tool-calling agent (reader)

def agent_model():
    """The model create_agent() starts with. GeminiThenGroq picks the real one."""
    key = get_key("GEMINI_API_KEY")
    return _gemini_chat(key) if key else _groq()


class GeminiThenGroq(AgentMiddleware):
    """Gives an agent the same Gemini-first, Groq-fallback rule as generate()."""

    def __init__(self, step: str):
        super().__init__()
        self.step = step
        self.gemini_failed = False

    def wrap_model_call(self, request, handler):
        key = get_key("GEMINI_API_KEY")
        if key and not self.gemini_failed:
            try:
                record_call(self.step, "gemini")
                return handler(request.override(model=_gemini_chat(key)))
            except GEMINI_ERRORS as error:
                # Stay on Groq for the rest of this agent run.
                self.gemini_failed = True
                logger.warning("Gemini agent call failed (%s). Trying Groq.", type(error).__name__)

        # Gemini message content can be a list of blocks. Groq needs plain text.
        messages = [
            AIMessage(content=m.text, tool_calls=m.tool_calls, id=m.id)
            if isinstance(m, AIMessage) else m
            for m in request.messages
        ]
        groq_request = request.override(model=_groq(), messages=messages)
        return call_groq(lambda: handler(groq_request), self.step)
