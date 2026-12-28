"""Shapes of the data. Pydantic = what an LLM must return. State = shared memory."""
from __future__ import annotations

from typing import Annotated, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

BlogKind = Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"]


# --- LLM outputs ------------------------------------------------------------

class RouterDecision(BaseModel):
    subject: str = Field(..., description="The main subject in 2-8 words.")
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    blog_kind: BlogKind = "explainer"
    reason: str = ""
    queries: List[str] = Field(default_factory=list, description="Up to 4 web search queries.")
    recency_days: int = Field(0, description="How old a source may be, in days. 0 = default.")


class PassageChoice(BaseModel):
    source_id: str = Field(..., description="e.g. S1")
    passage_numbers: List[int]


class PassageChoices(BaseModel):
    choices: List[PassageChoice] = Field(default_factory=list)


class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence: what the reader should do or understand.")
    bullets: List[str] = Field(..., min_length=1, description="3 to 5 points to cover.")
    target_words: int
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: BlogKind = "explainer"
    tasks: List[Task] = Field(..., min_length=1)


class UnsupportedClaim(BaseModel):
    claim_id: str
    reason: str = ""


class CitationReport(BaseModel):
    unsupported: List[UnsupportedClaim] = Field(default_factory=list)


class SectionReview(BaseModel):
    section_id: int
    score: int = Field(..., ge=0, le=10)
    feedback: str


class CriticReport(BaseModel):
    reviews: List[SectionReview]


class DiagramBox(BaseModel):
    label: str = Field(..., description="1 to 4 words.")
    points: List[str] = Field(default_factory=list, description="0 to 3 facts, at most 8 words each.")


class ImageIdea(BaseModel):
    section_id: int
    alt: str
    caption: str
    prompt: str = Field("", description="Prompt for an image generator.")
    search_query: str = Field("", description="1-3 words for a photo search.")
    title: str = Field("", description="Diagram title, at most 8 words.")
    layout: Literal["steps", "comparison"] = "steps"
    boxes: List[DiagramBox] = Field(default_factory=list, description="2 to 6 diagram boxes.")


class ImagePlan(BaseModel):
    images: List[ImageIdea] = Field(default_factory=list)


# --- Evidence ---------------------------------------------------------------

class EvidenceItem(BaseModel):
    id: str = ""                    # S1, S2, ...
    title: str
    url: str
    snippet: str = ""
    published_at: Optional[str] = None
    source: str = ""
    score: float = 0.0
    passages: List[str] = Field(default_factory=list)
    was_read: bool = False          # True = the reader agent opened the page


# --- Reducers: how LangGraph combines an old value with a new one ------------

def merge_sections(old, new):
    """Overwrite by section ID, so a rewrite replaces the old section."""
    return list({**dict(old or []), **dict(new)}.items())


def merge_notices(old, new):
    """Add new notices once, keep their order."""
    return list(dict.fromkeys([*(old or []), *(new or [])]))


class State(TypedDict, total=False):
    # Settings
    run_id: str
    topic: str
    as_of: str
    output_type: str
    image_mode: str

    # Progress
    status: str        # running, blocked, approved, stopped
    error: str
    notices: Annotated[List[str], merge_notices]

    # Router
    subject: str
    mode: str
    blog_kind: str
    needs_research: bool
    queries: List[str]
    recency_days: int

    # Research and plan (plain dicts, so the checkpointer can save them)
    evidence: List[dict]
    plan: Optional[dict]

    # Human 1
    plan_action: str
    plan_feedback: str
    plan_changes: int

    # Writing
    to_write: List[int]                  # sections to write or rewrite now
    section_feedback: dict               # section id -> feedback for a rewrite
    sections: Annotated[List[tuple[int, str]], merge_sections]  # raw, with [S1]
    bad_claims: dict                     # section id -> {unsupported claim: reason}
    article: str                         # rebuilt from raw sections each time

    # Critic and human 2
    reviews: dict                        # section id -> {score, feedback}
    critic_rewrites: int
    draft_action: str
    draft_changes: int
    review_error: str

    # Output
    image_plan: List[dict]
    images: List[dict]
    final: str
    output_dir: str
