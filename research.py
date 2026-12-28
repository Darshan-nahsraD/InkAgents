"""Workflow steps 3 and 4: router and multi-search."""
from __future__ import annotations

import ipaddress
import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import requests
from langchain_core.messages import HumanMessage, SystemMessage
from tavily import TavilyClient

import model
from config import (MAX_EVIDENCE, MAX_QUERIES, MIN_SEARCH_SCORE, MIN_SNIPPET_LENGTH,
                    RECENCY_DAYS, RESULTS_PER_QUERY)
from runtime import get_key
from schemas import EvidenceItem, RouterDecision, State
from textutil import relevance

# --- Step 3: router ---------------------------------------------------------

ROUTER_SYSTEM = """You are a routing module for a technical blog planner.
Decide whether web research is needed BEFORE planning. Do not search or write.

Modes:
- closed_book (needs_research=false): evergreen concepts.
- hybrid (needs_research=true): evergreen + needs up-to-date examples/tools/models.
- open_book (needs_research=true): volatile weekly/news/"latest"/pricing/policy.

Also return:
- subject: the main subject in a few words.
- blog_kind: explainer, tutorial, news_roundup, comparison or system_design.
- recency_days: how old sources may be (a weekly roundup = 7). 0 = default.
- queries: if needs_research=true, up to 4 high-signal, scoped and different queries.
"""


def router_node(state: State) -> dict:
    decision = model.generate(
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"),
        ],
        step="router",
    )

    # Make the answer consistent: needs_research decides.
    mode = decision.mode
    if not decision.needs_research:
        mode = "closed_book"
    elif mode == "closed_book":
        mode = "hybrid"

    queries = []
    if decision.needs_research:
        queries = list(dict.fromkeys(q.strip() for q in decision.queries if q.strip()))
        queries = queries[:MAX_QUERIES] or [state["topic"][:300]]

    recency_days = decision.recency_days if decision.recency_days > 0 else RECENCY_DAYS[mode]
    if mode == "open_book":
        recency_days = min(recency_days, 90)

    return {
        "subject": decision.subject,
        "mode": mode,
        "blog_kind": "news_roundup" if mode == "open_book" else decision.blog_kind,
        "needs_research": decision.needs_research,
        "queries": queries,
        "recency_days": recency_days,
    }


# --- Step 4: multi-search ---------------------------------------------------

def tavily_search(query: str, state: State) -> list[dict]:
    """One Tavily request. News mode gives real publication dates."""
    options = {"max_results": RESULTS_PER_QUERY, "search_depth": "basic", "timeout": 20}
    if state["mode"] == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        options.update(
            topic="news",
            start_date=(as_of - timedelta(days=state["recency_days"])).isoformat(),
            end_date=as_of.isoformat(),
        )
    client = TavilyClient(api_key=get_key("TAVILY_API_KEY"))
    return client.search(query=query, **options).get("results", [])


def parse_date(text) -> date | None:
    """Accept 2026-12-20 and 'Sun, 20 Dec 2026 10:00:00 GMT'."""
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(text).date()
    except (ValueError, TypeError):
        return None


def is_safe_url(url: str) -> bool:
    """Only public http(s) addresses, never localhost or a private network."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
            return False
        addresses = socket.getaddrinfo(parsed.hostname, None)
        return bool(addresses) and all(ipaddress.ip_address(a[4][0]).is_global for a in addresses)
    except (ValueError, OSError):
        return False


def link_works(url: str) -> bool:
    """False for a dead link. 403 or a timeout often just means 'no bots'."""
    if not is_safe_url(url):
        return False
    try:
        with requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=(4, 6),
                          allow_redirects=False, stream=True) as response:
            return response.status_code not in (404, 410)
    except requests.Timeout:
        return True
    except requests.RequestException:
        return False


def clean_results(raw: list[dict], state: State, seen_urls=()) -> list[EvidenceItem]:
    """Remove duplicates, weak, badly dated and dead results. Best one first."""
    as_of = date.fromisoformat(state["as_of"])
    cutoff = as_of - timedelta(days=state["recency_days"])
    seen = {u.rstrip("/") for u in seen_urls}
    items = []
    for hit in raw:
        url = (hit.get("url") or "").strip()
        snippet = " ".join((hit.get("content") or "").split())
        score = float(hit.get("score") or 0)
        key = url.split("#")[0].rstrip("/")
        if not url or key in seen:
            continue
        if score < MIN_SEARCH_SCORE or len(snippet) < MIN_SNIPPET_LENGTH:
            continue
        published = parse_date(hit.get("published_date"))
        if published and published > as_of:
            continue
        if state["mode"] == "open_book" and (not published or published < cutoff):
            continue
        seen.add(key)
        items.append(EvidenceItem(
            title=(hit.get("title") or url)[:200], url=url, snippet=snippet[:500], score=score,
            published_at=published.isoformat() if published else None,
            source=(urlparse(url).hostname or "").removeprefix("www."),
        ))

    with ThreadPoolExecutor(max_workers=8) as pool:
        alive = list(pool.map(link_works, [item.url for item in items]))
    items = [item for item, ok in zip(items, alive) if ok]

    topic = f"{state.get('subject', '')} {state['topic']}"
    items.sort(key=lambda i: i.score + relevance(topic, f"{i.title} {i.snippet}"), reverse=True)
    return items


def search_node(state: State) -> dict:
    if not get_key("TAVILY_API_KEY"):
        return {"evidence": [], "notices": ["TAVILY_API_KEY is missing, so no web search was done."]}

    raw, notices = [], []
    for query in state["queries"]:
        try:
            raw += tavily_search(query, state)
        except Exception as error:      # one failed query must not stop the others
            notices.append(f"A web search failed ({type(error).__name__}).")

    items = clean_results(raw, state)[:MAX_EVIDENCE]
    for number, item in enumerate(items, start=1):
        item.id = f"S{number}"
        item.passages = [item.snippet]   # until the reader opens the page
    if not items:
        notices.append("No usable web sources were found.")
    return {"evidence": [item.model_dump() for item in items], "notices": notices}
