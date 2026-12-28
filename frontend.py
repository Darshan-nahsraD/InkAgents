"""Streamlit interface. Run: streamlit run frontend.py

Logic: the screen depends only on where the graph is.
  nothing started      -> welcome text
  waiting at a review  -> plan review or draft review screen
  crashed              -> error + "Continue" button
  finished             -> Preview, Evidence, Images and Logs tabs
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from groq import RateLimitError

from config import MAX_TOPIC_LENGTH, MIN_CRITIC_SCORE, OUTPUT_DIR, OUTPUT_TYPES
from main import answer_review, build_graph, new_run, retry_failed, stream, waiting_review
from model import MissingKeyError
from runtime import KEY_NAMES, RunContext, missing_keys, use_run

LABELS = {
    "input_guardrail": "Topic checked",
    "router": "Research strategy chosen",
    "search": "Web searched",
    "reader": "Best pages read",
    "planner": "Outline written",
    "plan_review": "Plan review received",
    "writer": "Section written",
    "merge_and_check": "Citations checked",
    "critic": "Critic review done",
    "draft_review": "Draft review received",
    "plan_images": "Images planned",
    "get_images": "Images collected",
    "save": "Files saved",
}
IMAGE_LABELS = {"none": "No images", "diagram": "Diagrams (free)", "web": "Web photos (free)",
                "gemini": "Gemini images (paid)"}
IMAGE_MD = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>images/[^)]+)\)\n\*(?P<caption>.+)\*")

st.set_page_config(page_title="InkCanvas", page_icon="📝", layout="wide")
session = st.session_state
session.setdefault("graph", None)       # holds the checkpointer of this run
session.setdefault("config", None)
session.setdefault("context", None)
session.setdefault("logs", [])
session.setdefault("failure", "")
session.setdefault("old_article", None)


# --- Helpers ------------------------------------------------------------------

def log_line(node: str, update) -> str:
    """A short log line. Never the full state, never a key."""
    details = []
    if isinstance(update, dict):
        for key in ("mode", "queries", "to_write", "plan_action", "draft_action", "status", "error"):
            if update.get(key):
                details.append(f"{key}={update[key]}")
        if "evidence" in update:
            read = sum(e["was_read"] for e in update["evidence"])
            details.append(f"sources={len(update['evidence'])}, read={read}")
        if update.get("sections"):
            details.append(f"section={update['sections'][0][0]}")
        if update.get("reviews"):
            details.append("scores=" + str({i: r["score"] for i, r in update["reviews"].items()}))
    return f"{LABELS.get(node, node)}  {'; '.join(details)}".strip()


def execute(events) -> None:
    """Run the graph until its next pause and show progress."""
    session.failure = ""
    with st.status("Working…", expanded=True) as status:
        try:
            for node, update in events:
                if node == "__interrupt__":
                    continue
                st.write(LABELS.get(node, node))
                session.logs.append(log_line(node, update))
        except RateLimitError:
            session.failure = "Groq's rate limit or daily quota is reached. Try again later."
        except MissingKeyError as error:
            session.failure = str(error)
        except Exception as error:      # show the type only: messages can hold request details
            session.failure = f"The run stopped because of an error ({type(error).__name__})."
        if session.failure:
            session.logs.append(session.failure)
        status.update(label="Stopped" if session.failure else "Done",
                      state="error" if session.failure else "complete")
    st.rerun()


def answer(value: dict) -> None:
    execute(answer_review(session.graph, value, session.config, session.context))


def show_article(md: str, folder: Path | None) -> None:
    """st.markdown cannot show local images, so those are drawn separately."""
    last = 0
    for match in IMAGE_MD.finditer(md):
        st.markdown(md[last:match.start()])
        path = folder / match["src"] if folder else None
        if path and path.is_file():
            st.image(str(path), caption=match["caption"])
        else:
            st.warning(f"Image not found: {match['src']}")
        last = match.end()
    st.markdown(md[last:])


def show_evidence(evidence: list[dict]) -> None:
    if not evidence:
        st.info("No web sources. The article relies on the model's general knowledge.")
        return
    st.dataframe(pd.DataFrame([{
        "ID": e["id"], "Title": e["title"], "Website": e["source"],
        "Published": e["published_at"], "Page read": e["was_read"], "Link": e["url"],
    } for e in evidence]), hide_index=True, column_config={"Link": st.column_config.LinkColumn()})
    for e in evidence:
        if e["was_read"]:
            with st.expander(f"{e['id']}: passages from {e['source']}"):
                for passage in e["passages"]:
                    st.text(passage)        # plain text: page content is untrusted


def show_messages(review: dict) -> None:
    if review["error"]:
        st.error(review["error"])
    for notice in review["notices"]:
        st.info(notice)


# --- Review screens -------------------------------------------------------------

def plan_screen(review: dict) -> None:
    plan, actions = review["plan"], review["actions"]
    st.header("Review the plan")
    show_messages(review)
    st.subheader(plan["blog_title"])
    st.markdown(f"**Audience:** {plan['audience']}  \n**Tone:** {plan['tone']}  \n"
                f"**Kind:** {plan['blog_kind'].replace('_', ' ')}")
    for t in plan["tasks"]:
        code = ", with code" if t["requires_code"] else ""
        st.markdown(f"**{t['id']}. {t['title']}** ({t['target_words']} words{code})  \n{t['goal']}")
        st.markdown("\n".join(f"- {b}" for b in t["bullets"]))
    with st.expander(f"Sources ({len(review['evidence'])})"):
        show_evidence(review["evidence"])

    left, right = st.columns(2)
    if left.button("Approve plan", type="primary", width="stretch"):
        answer({"action": "approve"})
    if right.button("Stop", width="stretch"):
        answer({"action": "stop"})

    if "change" not in actions:
        st.caption("The limit for plan changes is reached. You can approve or stop.")
        return
    change_tab, edit_tab = st.tabs(["Request changes", "Edit plan"])
    with change_tab, st.form("change_plan", clear_on_submit=True):
        st.caption(f"The planner writes a new outline. Requests left: {review['changes_left']}")
        feedback = st.text_area("What should change?", max_chars=MAX_TOPIC_LENGTH)
        if st.form_submit_button("Request changes"):
            answer({"action": "change", "feedback": feedback})
    with edit_tab, st.form("edit_plan"):
        title = st.text_input("Title", plan["blog_title"])
        audience = st.text_input("Audience", plan["audience"])
        tone = st.text_input("Tone", plan["tone"])
        st.caption("Change, add or delete rows. Put one bullet on each line, or separate them with |.")
        table = st.data_editor(pd.DataFrame([{
            "Title": t["title"], "Goal": t["goal"], "Bullets": " | ".join(t["bullets"]),
            "Words": t["target_words"], "Code": t["requires_code"]} for t in plan["tasks"]]),
            num_rows="dynamic", hide_index=True, key="plan_table")
        if st.form_submit_button("Save edits"):
            rows = table.fillna({"Title": "", "Goal": "", "Bullets": "", "Words": 0, "Code": False})
            answer({"action": "edit", "plan": {
                **plan, "blog_title": title, "audience": audience, "tone": tone,
                "tasks": [{
                    "id": n, "title": r["Title"], "goal": r["Goal"],
                    "bullets": [b.strip() for b in re.split(r"[|\n]", r["Bullets"]) if b.strip()],
                    "target_words": int(r["Words"]), "requires_code": bool(r["Code"]),
                } for n, r in enumerate(rows.to_dict("records"), start=1)]}})


def draft_screen(review: dict) -> None:
    st.header("Review the draft")
    show_messages(review)
    for warning in review["warnings"]:
        st.warning(warning)
    scores = {s["id"]: review["reviews"].get(s["id"]) for s in review["sections"]}
    st.dataframe(pd.DataFrame([{
        "Section": s["title"],
        "Score": f"{scores[s['id']]['score']}/10" if scores[s["id"]] else "none",
        "Critic feedback": scores[s["id"]]["feedback"] if scores[s["id"]] else "",
    } for s in review["sections"]]), hide_index=True)
    st.caption(f"The score is the critic model's opinion. Below {MIN_CRITIC_SCORE} counts as weak.")

    with st.container(border=True):
        st.markdown(review["article"])

    left, right = st.columns(2)
    if left.button("Approve draft", type="primary", width="stretch"):
        answer({"action": "approve"})
    if right.button("Stop and keep draft", width="stretch"):
        answer({"action": "stop"})

    if "comment" not in review["actions"]:
        st.caption("The limit for draft comments is reached. You can approve or stop.")
        return
    with st.form("comment", clear_on_submit=True):
        st.caption(f"Only the chosen section is rewritten and checked. Comments left: {review['changes_left']}")
        titles = {s["id"]: s["title"] for s in review["sections"]}
        section_id = st.selectbox("Section", list(titles), format_func=titles.get)
        feedback = st.text_area("Your comment", max_chars=MAX_TOPIC_LENGTH)
        if st.form_submit_button("Rewrite this section"):
            answer({"action": "comment", "section_id": section_id, "feedback": feedback})


# --- Result screen --------------------------------------------------------------

def result_screen(state: dict) -> None:
    if state.get("status") == "blocked":
        st.error(state["error"])
        return
    if not state.get("final"):
        st.info("You stopped this run at the plan, so there is no article.")
        return
    folder = Path(state["output_dir"])
    if state["status"] == "approved":
        st.success("Article approved and saved.")
    else:
        st.warning("You stopped before approval. The latest draft is saved.")
    for notice in state.get("notices", []):
        st.info(notice)

    preview, evidence, images, logs = st.tabs(["Preview", "Evidence", "Images", "Logs"])
    md_file, zip_file = next(folder.glob("*.md"), None), next(folder.glob("*.zip"), None)
    with preview:
        left, right = st.columns(2)
        if md_file:
            left.download_button("Download Markdown", md_file.read_bytes(), md_file.name,
                                 "text/markdown", width="stretch")
        if zip_file:
            right.download_button("Download ZIP", zip_file.read_bytes(), zip_file.name,
                                  "application/zip", width="stretch")
        show_article(state["final"], folder)
    with evidence:
        show_evidence(state.get("evidence", []))
    with images:
        if not state.get("images"):
            st.info("This article has no images.")
        for image in state.get("images") or []:
            st.image(str(folder / image["path"]), caption=f"{image['caption']} {image['credit']}")
    with logs:
        show_logs()


def show_logs() -> None:
    calls = session.context.calls if session.context else []
    st.metric("LLM calls", len(calls))
    if calls:
        st.dataframe(pd.DataFrame(
            [{"Step": s, "Provider": p, "Calls": n} for (s, p), n in Counter(calls).items()]), hide_index=True)
    st.code("\n".join(session.logs) or "No events yet.", language=None)


# --- Sidebar ----------------------------------------------------------------------

st.title("InkCanvas")
st.caption("Human-guided, multi-agent research and blog writing")

with st.sidebar:
    with st.expander("API keys"):
        st.caption("Leave a box empty to use the key from .env. Keys typed here are not saved.")
        typed = {name: st.text_input(name, type="password", key=f"key_{name}") for name in KEY_NAMES}
    with st.form("settings", border=False):
        topic = st.text_area("Topic", height=120)
        as_of = st.date_input("As-of date", value=date.today())
        output_type = st.radio("Output type", list(OUTPUT_TYPES))
        image_mode = st.selectbox("Images", list(IMAGE_LABELS), format_func=IMAGE_LABELS.get)
        start = st.form_submit_button("Start", type="primary", width="stretch")

    saved = sorted(OUTPUT_DIR.glob("*/*.md"), key=lambda p: p.stat().st_mtime, reverse=True)[:50]
    if saved:
        st.divider()
        chosen = st.selectbox("Past articles", saved, format_func=lambda p: p.stem.replace("_", " "))
        if st.button("Open article"):
            session.old_article = chosen

# Keys can also be typed or changed in the middle of a run.
if session.context:
    session.context.keys = typed
use_run(session.context or RunContext(keys=typed))
if missing := missing_keys():
    st.sidebar.warning("Missing keys: " + ", ".join(missing))

if start:
    session.old_article, session.logs = None, []
    session.graph, session.context = build_graph(), RunContext(keys=typed)
    first_state, session.config = new_run(topic, as_of.isoformat(), output_type, image_mode)
    execute(stream(session.graph, first_state, session.config, session.context))


# --- Choose the screen --------------------------------------------------------------

if session.old_article:
    if session.graph and st.button("Back to the current run"):
        session.old_article = None
        st.rerun()
    article_file = Path(session.old_article)
    if article_file.is_file():
        st.download_button("Download Markdown", article_file.read_bytes(), article_file.name, "text/markdown")
        show_article(article_file.read_text(encoding="utf-8"), article_file.parent)
    else:
        st.warning("This file no longer exists.")
elif session.graph is None:
    st.info("Enter a topic in the sidebar and select **Start**.")
else:
    if session.failure:
        st.error(session.failure)
    snapshot = session.graph.get_state(session.config)
    review = waiting_review(session.graph, session.config)
    if review:
        {"plan": plan_screen, "draft": draft_screen}[review["review"]](review)
    elif snapshot.next:
        st.info("Finished steps are kept. Continue from the step that failed.")
        if st.button("Continue", type="primary"):
            execute(retry_failed(session.graph, session.config, session.context))
        if snapshot.values.get("article"):
            with st.expander("Latest draft"):
                st.markdown(snapshot.values["article"])
    else:
        result_screen(snapshot.values)
    if review or snapshot.next:
        with st.expander("Logs"):
            show_logs()
