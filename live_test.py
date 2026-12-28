"""Live test with your real keys. It plays the human reviewer.

  python live_test.py          short report, then (only if it passes) a full blog
  python live_test.py short    only the short report
  python live_test.py blog     only the illustrated blog

It requests one plan change, comments on one section, then approves.
On a quota error it stops at once. Keys are never printed.
"""
from __future__ import annotations

import logging
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from groq import RateLimitError

from main import answer_review, build_graph, new_run, stream, waiting_review
from runtime import KEY_NAMES, RunContext, get_key

TESTS = {
    "short": ("How retrieval-augmented generation reduces hallucinations: current techniques",
              "Short report", "none"),
    "blog": ("Agentic AI frameworks compared: how LangGraph handles human review",
             "Illustrated blog", "diagram"),
}


def run_test(name: str) -> bool:
    topic, output_type, image_mode = TESTS[name]
    print(f"\n{'=' * 70}\nLIVE TEST: {output_type}, images: {image_mode}\nTopic: {topic}\n{'=' * 70}")
    graph, context = build_graph(), RunContext()
    state, config = new_run(topic, date.today().isoformat(), output_type, image_mode)
    did_change = did_comment = False
    before = after = ""
    events = stream(graph, state, config, context)
    try:
        while True:
            for node, update in events:
                if node != "__interrupt__":
                    print(f"  done: {node}")
            review = waiting_review(graph, config)
            if review is None:
                break
            if review["review"] == "plan":
                print("\nPLAN:", review["plan"]["blog_title"])
                for t in review["plan"]["tasks"]:
                    print(f"  {t['id']}. {t['title']}")
                if not did_change:
                    did_change = True
                    reply = {"action": "change", "feedback": "Add a section about practical limitations."}
                else:
                    reply = {"action": "approve"}
            else:
                print("\nSCORES:", {i: r["score"] for i, r in review["reviews"].items()})
                for warning in review["warnings"]:
                    print("  warning:", warning)
                section = review["sections"][1]
                raw = dict(graph.get_state(config).values["sections"])
                if not did_comment:
                    did_comment, before = True, raw
                    reply = {"action": "comment", "section_id": section["id"],
                             "feedback": "Make this section more concrete with one short example."}
                else:
                    after = raw
                    reply = {"action": "approve"}
            print(f"HUMAN: {reply}\n")
            events = answer_review(graph, reply, config, context)
    except RateLimitError:
        print("\nQUOTA LIMIT REACHED. Stopped, no more retries. Try again later.")
        show_calls(context)
        sys.exit(2)
    except Exception as error:
        print(f"\nERROR: {type(error).__name__}")
        code = getattr(error, "status_code", None) or getattr(error, "code", None)
        if code:
            print("Status code:", code)
        show_calls(context)
        return False

    final = graph.get_state(config).values
    if final.get("final"):
        print(f"\n{'-' * 70}\n{final['final']}\n{'-' * 70}")
    for notice in final.get("notices", []):
        print("notice:", notice)
    changed = [i for i in after if after[i] != before.get(i)] if before and after else []
    folder = Path(final["output_dir"]) if final.get("output_dir") else None
    checks = {
        "approved": final.get("status") == "approved",
        "one plan change used": final.get("plan_changes") == 1,
        "only the commented section was rewritten": len(changed) == 1,
        "web sources found": bool(final.get("evidence")),
        "at least one page read": any(e["was_read"] for e in final.get("evidence", [])),
        "references in the article": "## References" in final.get("final", ""),
        "Markdown and ZIP saved": bool(folder and list(folder.glob("*.md")) and list(folder.glob("*.zip"))),
    }
    if image_mode != "none":
        skipped = any("mage" in notice for notice in final.get("notices", []))
        checks["images added, or skipped with a reason"] = bool(
            final.get("images") or skipped or final.get("image_plan") == [])
    print()
    for text, ok in checks.items():
        print("PASS" if ok else "FAIL", "-", text)
    show_calls(context)
    print("Saved in:", folder)
    return all(checks.values())


def show_calls(context: RunContext) -> None:
    print(f"\nLLM calls: {len(context.calls)}")
    for (step, provider), count in Counter(context.calls).items():
        print(f"  {step:<15} {provider:<7} {count}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="  %(message)s")
    choice = sys.argv[1] if len(sys.argv) > 1 else "all"
    if choice not in ("all", *TESTS):
        sys.exit(__doc__)
    for key_name in KEY_NAMES:
        print(f"{key_name}: {'found' if get_key(key_name) else 'MISSING'}")
    for test_name in (TESTS if choice == "all" else [choice]):
        if not run_test(test_name):
            sys.exit(f"\n{test_name}: FAILED. Later live tests were not started.")
    print("\nAll chosen live tests passed.")
