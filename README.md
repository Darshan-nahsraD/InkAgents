# InkCanvas-Merged

A human-guided, multi-agent research and blog-writing system built with LangGraph.
It searches the web, reads the best pages, plans, writes, checks its citations and
reviews itself. You approve the plan and the draft.

It merges two projects: **InkCanvas** (planner, parallel writers, images, export) and
**ResearchMind** (guardrail, reader agent, critic, human review).

## Workflow

```mermaid
flowchart TD
    A[Topic and settings] --> B[Input guardrail]
    B -->|blocked| Z[Stop]
    B --> C[Router]
    C -->|research needed| D[Multi-search]
    C -->|not needed| F[Planner]
    D --> E[Reader agent]
    E --> F
    F --> G{{Human 1: plan review}}
    G -->|request changes| F
    G -->|stop| Z
    G -->|approve| H[Parallel section writers]
    H --> I[Merge and citation check]
    I --> J[Critic]
    J -->|weak sections, one round| H
    J --> K{{Human 2: draft review}}
    K -->|comment on one section| H
    K -->|stop, keep draft| M
    K -->|approve| L[Images]
    L --> M[Save Markdown and ZIP]
```

## Setup

Python 3.11 or newer.

```bash
pip install uv              # once per computer; uv is a much faster pip
uv venv                     # creates .venv (skip if it exists)
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env        # skip this if you already have a .env
streamlit run frontend.py
```

Without uv: `python3 -m venv .venv`, activate it, then `pip install -r requirements.txt`.

| Key | Used for |
| --- | --- |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | Main LLM and Gemini images |
| `GROQ_API_KEY` | Fallback LLM |
| `TAVILY_API_KEY` | Web search and page reading |

Keys typed in the sidebar override `.env` and are not saved.

## Files

| File | Purpose |
| --- | --- |
| `config.py` | All limits and model names |
| `runtime.py` | API keys and the LLM call counter |
| `model.py` | Gemini first, Groq fallback, rate-limit waiting |
| `schemas.py` | LLM output shapes, graph state, reducers |
| `guardrails.py` | Input guardrail, key redaction |
| `research.py` | Router and multi-search |
| `reader.py` | Reader agent and its two tools |
| `writing.py` | Planner and section writers |
| `citations.py` | Merge, citation check, links, References |
| `critic.py` | Scores and the rewrite round |
| `human.py` | The two human reviews |
| `images.py` | Diagrams, web photos or Gemini images |
| `diagrams.py` | Draws free diagrams as PNG |
| `export.py` | Markdown and ZIP |
| `main.py` | The graph and the functions that run it |
| `frontend.py` | Streamlit screens |
| `textutil.py` | Keyword matching, passages, file names |
| `live_test.py` | Test with real keys |
| `tests/` | Offline tests with fake answers |

## Limits (`config.py`)

| Setting | Value | Meaning |
| --- | --- | --- |
| `MAX_CRITIC_REWRITES` | 1 | One automatic round, only the 3 weakest sections |
| `MIN_CRITIC_SCORE` | 7 | Lower is weak; shown as a warning after the round |
| `MAX_PLAN_CHANGES` | 2 | Then only Approve or Stop |
| `MAX_DRAFT_CHANGES` | 2 | Then only Approve or Stop |
| `MAX_READER_TOOL_CALLS` | 4 | Searches and page openings together |

Editing the plan by hand uses no LLM call and does not count as a change.

| Output type | Sections | Words per section |
| --- | --- | --- |
| Short report | 3-4 | 80-180 |
| Illustrated blog | 5-7 | 150-450 |

## How the main parts work

- **Passages:** the reader cuts each opened page into numbered passages and the LLM
  returns only numbers. Stored passages are therefore exact page text.
- **Allowed pages:** `open_page` takes a source ID such as `S1`, never a URL.
- **Citations:** writers cite `[S1]`. An LLM check compares each cited sentence with
  the passages. Unsupported sentences are removed. Code creates the links and References.
- **Rewrites:** the `sections` reducer overwrites by section ID, and the article is
  rebuilt from the raw sections every time, so a rewrite never appears twice.
- **Human review:** each `interrupt()` has its own node and resumes with
  `Command(resume=...)`. A crashed run resumes with `None` ("Continue" button).
- **Images:** chosen after approval and placed at the end of a section. The approved
  text does not change. Web images come from Openverse with author and licence. An
  image is used only if its title matches the search words, so an article may get none.
  Diagrams are free: the text model writes the boxes and
  `diagrams.py` draws them. If Gemini has no image quota, diagrams are drawn instead.

## Tests

```bash
python -m pytest            # offline, no keys needed
python live_test.py         # real keys: short report, then a full blog
```

The live test uses your API quota. It stops at once when a quota limit is reached.

## Known limits

- Checkpoints are in memory. Closing the app loses a run that is waiting for review.
  Articles already saved in `outputs/` stay.
- The citation check and the critic are LLM opinions. Uncited sentences are not checked.
- The guardrail is a basic filter, not full protection against prompt injection.
- News topics use only results with a known, recent publication date.
- Google gives `gemini-2.5-flash-image` no free quota, so Gemini images need billing.
- Diagrams support Latin text only.
