"""Workflow steps 7 and 11: the two human reviews.

IMPORTANT: when a run resumes, LangGraph starts the node with interrupt() again
from its first line. So these nodes only prepare data and wait. No LLM calls.

Resume values:
  Plan :  {"action": "approve"}
          {"action": "edit", "plan": {...}}
          {"action": "change", "feedback": "..."}
          {"action": "stop"}
  Draft:  {"action": "approve"}
          {"action": "comment", "section_id": 2, "feedback": "..."}
          {"action": "stop"}
"""
from __future__ import annotations

from langgraph.types import interrupt
from pydantic import ValidationError

from config import MAX_DRAFT_CHANGES, MAX_PLAN_CHANGES, MIN_CRITIC_SCORE, OUTPUT_TYPES
from guardrails import check_text
from schemas import Plan, State
from writing import finish_plan


# --- Step 7: plan review ----------------------------------------------------

def plan_actions(state: State) -> list[str]:
    if state.get("plan_changes", 0) >= MAX_PLAN_CHANGES:
        return ["approve", "stop"]
    return ["approve", "edit", "change", "stop"]


def plan_review_node(state: State) -> dict:
    actions = plan_actions(state)
    answer = interrupt({
        "review": "plan",
        "plan": state["plan"],
        "evidence": state.get("evidence", []),
        "notices": state.get("notices", []),
        "actions": actions,
        "changes_left": MAX_PLAN_CHANGES - state.get("plan_changes", 0),
        "error": state.get("review_error", ""),
    })

    def ask_again(reason):
        return {"plan_action": "ask_again", "review_error": reason}

    action = answer.get("action") if isinstance(answer, dict) else None
    if action not in actions:
        return ask_again("This action is not available.")

    if action == "approve":
        return {"plan_action": "approve", "review_error": "",
                "to_write": [t["id"] for t in state["plan"]["tasks"]], "section_feedback": {}}

    if action == "stop":
        return {"plan_action": "stop", "review_error": "", "status": "stopped"}

    if action == "change":
        problem = check_text(answer.get("feedback"), "Feedback")
        if problem:
            return ask_again(problem)
        return {"plan_action": "change", "review_error": "", "plan_feedback": answer["feedback"].strip(),
                "plan_changes": state.get("plan_changes", 0) + 1}

    # edit: save the human's version and show it once more. No LLM call, so it
    # does not use up a change.
    try:
        plan = Plan.model_validate(answer.get("plan"))
    except ValidationError:
        return ask_again("The edited plan is incomplete. Every section needs a title, a goal and a bullet.")
    if not plan.blog_title.strip() or any(not t.title.strip() for t in plan.tasks):
        return ask_again("The article and every section need a title.")
    most = OUTPUT_TYPES[state["output_type"]][1]
    if len(plan.tasks) > most:
        return ask_again(f"This output type allows at most {most} sections.")
    return {"plan_action": "edit", "review_error": "", "plan": finish_plan(plan, state)}


# --- Step 11: draft review --------------------------------------------------

def draft_actions(state: State) -> list[str]:
    if state.get("draft_changes", 0) >= MAX_DRAFT_CHANGES:
        return ["approve", "stop"]
    return ["approve", "comment", "stop"]


def draft_warnings(state: State) -> list[str]:
    """Low scores, missing scores and removed claims, in plain words."""
    warnings = []
    reviews, bad = state.get("reviews") or {}, state.get("bad_claims") or {}
    for t in state["plan"]["tasks"]:
        review = reviews.get(t["id"])
        if review is None:
            warnings.append(f'"{t["title"]}" has no critic score.')
        elif review["score"] < MIN_CRITIC_SCORE:
            warnings.append(f'"{t["title"]}" scored only {review["score"]}/10: {review["feedback"]}')
        if bad.get(t["id"]):
            warnings.append(f'{len(bad[t["id"]])} unsupported claim(s) removed from "{t["title"]}".')
    return warnings


def draft_review_node(state: State) -> dict:
    actions = draft_actions(state)
    answer = interrupt({
        "review": "draft",
        "article": state["article"],
        "sections": [{"id": t["id"], "title": t["title"]} for t in state["plan"]["tasks"]],
        "reviews": state.get("reviews") or {},
        "warnings": draft_warnings(state),
        "notices": state.get("notices", []),
        "actions": actions,
        "changes_left": MAX_DRAFT_CHANGES - state.get("draft_changes", 0),
        "error": state.get("review_error", ""),
    })

    action = answer.get("action") if isinstance(answer, dict) else None
    if action not in actions:
        return {"draft_action": "ask_again", "review_error": "This action is not available."}
    if action == "approve":
        return {"draft_action": "approve", "review_error": "", "status": "approved"}
    if action == "stop":
        return {"draft_action": "stop", "review_error": "", "status": "stopped"}

    section_id = answer.get("section_id")
    problem = check_text(answer.get("feedback"), "Comment")
    if section_id not in {t["id"] for t in state["plan"]["tasks"]}:
        problem = "Choose a section."
    if problem:
        return {"draft_action": "ask_again", "review_error": problem}
    return {
        "draft_action": "comment", "review_error": "",
        "draft_changes": state.get("draft_changes", 0) + 1,
        "to_write": [section_id],
        "section_feedback": {section_id: answer["feedback"].strip()},
    }
