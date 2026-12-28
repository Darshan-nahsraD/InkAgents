"""The LangGraph workflow: all nodes, edges and the functions that run it."""
from __future__ import annotations

from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from citations import merge_and_check_node
from config import IMAGE_MODES, MAX_PARALLEL_WRITERS, OUTPUT_TYPES
from critic import critic_node
from export import save_node
from guardrails import input_guardrail_node
from human import draft_review_node, plan_review_node
from images import get_images_node, plan_images_node
from reader import reader_node
from research import router_node, search_node
from runtime import RunContext, use_run
from schemas import State
from writing import fanout, planner_node, writer_node


# --- Routing: each function returns the name of the next node -----------------

def after_guardrail(state: State):
    return END if state["error"] else "router"


def after_router(state: State):
    return "search" if state["needs_research"] else "planner"


def after_plan_review(state: State):
    action = state["plan_action"]
    if action == "approve":
        return fanout(state)
    return {"change": "planner", "stop": END}.get(action, "plan_review")   # edit / ask_again


def after_critic(state: State):
    return fanout(state) if state["to_write"] else "draft_review"


def after_draft_review(state: State):
    action = state["draft_action"]
    if action == "comment":
        return fanout(state)
    if action == "approve":
        return "save" if state["image_mode"] == "none" else "plan_images"
    return "save" if action == "stop" else "draft_review"


# --- Graph --------------------------------------------------------------------

def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("input_guardrail", input_guardrail_node)
    g.add_node("router", router_node)
    g.add_node("search", search_node)
    g.add_node("reader", reader_node)
    g.add_node("planner", planner_node)
    g.add_node("plan_review", plan_review_node)
    g.add_node("writer", writer_node)
    g.add_node("merge_and_check", merge_and_check_node)
    g.add_node("critic", critic_node)
    g.add_node("draft_review", draft_review_node)
    g.add_node("plan_images", plan_images_node)
    g.add_node("get_images", get_images_node)
    g.add_node("save", save_node)

    g.add_edge(START, "input_guardrail")
    g.add_conditional_edges("input_guardrail", after_guardrail, ["router", END])
    g.add_conditional_edges("router", after_router, ["search", "planner"])
    g.add_edge("search", "reader")
    g.add_edge("reader", "planner")
    g.add_edge("planner", "plan_review")
    g.add_conditional_edges("plan_review", after_plan_review, ["writer", "planner", "plan_review", END])
    g.add_edge("writer", "merge_and_check")
    g.add_edge("merge_and_check", "critic")
    g.add_conditional_edges("critic", after_critic, ["writer", "draft_review"])
    g.add_conditional_edges("draft_review", after_draft_review,
                            ["writer", "plan_images", "save", "draft_review"])
    g.add_edge("plan_images", "get_images")
    g.add_edge("get_images", "save")
    g.add_edge("save", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# --- Running ------------------------------------------------------------------

def new_run(topic: str, as_of: str, output_type: str, image_mode: str) -> tuple[dict, dict]:
    """Return (first state, config). One thread_id = one run."""
    if output_type not in OUTPUT_TYPES or image_mode not in IMAGE_MODES:
        raise ValueError("Unknown output type or image mode.")
    run_id = uuid4().hex
    state = {"run_id": run_id, "topic": topic, "as_of": as_of, "output_type": output_type,
             "image_mode": image_mode, "status": "running", "error": ""}
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 100,
              "max_concurrency": MAX_PARALLEL_WRITERS}
    return state, config


def stream(graph, graph_input, config, context: RunContext):
    """Run until the next pause or the end. Yields (node name, its update)."""
    use_run(context)
    for event in graph.stream(graph_input, config, stream_mode="updates"):
        yield from event.items()


def answer_review(graph, answer: dict, config, context: RunContext):
    """Continue after a human review."""
    yield from stream(graph, Command(resume=answer), config, context)


def retry_failed(graph, config, context: RunContext):
    """Continue a run that crashed. Finished steps are not repeated."""
    snapshot = graph.get_state(config)
    if snapshot.interrupts or not snapshot.next:
        raise ValueError("This run did not fail, so there is nothing to retry.")
    yield from stream(graph, None, config, context)


def waiting_review(graph, config) -> dict | None:
    """The data of the review the run is waiting for, or None."""
    interrupts = graph.get_state(config).interrupts
    return interrupts[0].value if interrupts else None
