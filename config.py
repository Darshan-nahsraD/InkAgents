"""All limits and model names in one place. Change a number here, nowhere else."""
from pathlib import Path

# --- Retry limits -----------------------------------------------------------
MAX_CRITIC_REWRITES = 1     # one automatic rewrite round
MAX_SECTIONS_PER_REWRITE = 3  # only the 3 weakest sections
MIN_CRITIC_SCORE = 7        # below this, a section is weak
MAX_PLAN_CHANGES = 2        # "Request changes" on the plan
MAX_DRAFT_CHANGES = 2       # comments on the draft
MAX_READER_TOOL_CALLS = 4   # searches + page openings by the reader agent

GROQ_MAX_ATTEMPTS = 4       # InkCanvas limit: 1 try + 3 retries on a rate limit
GROQ_MAX_WAIT_SECONDS = 90  # a longer wait means a daily quota: give up

# --- Research ---------------------------------------------------------------
MAX_TOPIC_LENGTH = 2000
MAX_QUERIES = 4
RESULTS_PER_QUERY = 5
MAX_EVIDENCE = 10
MIN_SEARCH_SCORE = 0.3      # Tavily relevance, 0 to 1
MIN_SNIPPET_LENGTH = 40
RECENCY_DAYS = {"open_book": 7, "hybrid": 45, "closed_book": 3650}

PASSAGE_LENGTH = 500        # characters in one passage
CANDIDATE_PASSAGES = 6      # passages per page shown to the LLM
PASSAGES_PER_SOURCE = 3     # passages kept per page
PASSAGES_PER_SECTION = 6    # passages given to one writer

# --- Output types: (min sections, max sections, min words, max words) --------
OUTPUT_TYPES = {
    "Short report": (3, 4, 80, 180),
    "Illustrated blog": (5, 7, 150, 450),
}
IMAGE_MODES = ("none", "diagram", "web", "gemini")
MAX_IMAGES = 3
MIN_IMAGE_MATCH = 0.6       # share of the search words that a web image title must contain

# --- Models -----------------------------------------------------------------
GEMINI_MODEL = "gemini-3.1-flash-lite"
GROQ_MODEL = "openai/gpt-oss-20b"
GEMINI_IMAGE_MODEL = "gemini-2.5-flash-image"   # paid only: Google gives it no free quota

# --- Running ----------------------------------------------------------------
MAX_PARALLEL_WRITERS = 3
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
