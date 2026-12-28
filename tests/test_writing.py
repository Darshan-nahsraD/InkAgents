from citations import build_article, find_claims, merge_and_check_node, remove_claims, strip_urls
from schemas import merge_notices, merge_sections
from writing import best_passages, tidy_section

EVIDENCE = [
    {"id": "S1", "title": "One [draft]", "url": "https://a.example/x_(y)", "source": "a.example",
     "published_at": "2026-12-01", "passages": ["Speed is 40 percent."], "was_read": True},
    {"id": "S2", "title": "Two", "url": "https://b.example", "source": "b.example", "published_at": None,
     "passages": ["Costs fell in 2026."], "was_read": False},
]
PLAN = {"blog_title": "T", "tasks": [{"id": 1, "title": "A"}, {"id": 2, "title": "B"}]}


def test_reducers():
    assert merge_sections([(1, "old"), (2, "b")], [(1, "new")]) == [(1, "new"), (2, "b")]
    assert merge_sections(None, [(1, "a")]) == [(1, "a")]
    assert merge_notices(["a"], ["b", "a"]) == ["a", "b"]


def test_urls_are_removed_but_code_is_kept():
    md = ("See [docs](https://x.example/a) at https://y.example/b.\n`https://keep.example`\n"
          "```python\nget('https://keep.example')\n```")
    out = strip_urls(md)
    assert "x.example" not in out and "y.example" not in out and out.count("keep.example") == 2
    assert out.startswith("See docs at")


def test_claims_and_removal():
    md = ("## A\n\nPlain text. Speed is 40 percent [S1]. It is free, e.g. today. [S2]\n"
          "- Bullet claim [S1, S2].\n\n```\nx = '[S1]'\n```")
    claims = find_claims(md)
    assert claims == ["Speed is 40 percent [S1].", "It is free, e.g. today [S2].", "Bullet claim [S1][S2]."]
    out = remove_claims(md, [claims[0], claims[2]], {"S1", "S2"})
    assert "40 percent" not in out and "Bullet" not in out
    assert "Plain text." in out and "today [S2]." in out and "x = '[S1]'" in out


def test_only_heading_left():
    assert "did not support" in remove_claims("## A\n\nBad [S1].", ["Bad [S1]."], {"S1"})


def test_table_row_is_removed_as_one_claim():
    md = "## A\n\n| x | y |\n|---|---|\n| 1 | good |\n| 2 | bad [S1] |"
    assert remove_claims(md, find_claims(md), {"S1"}).endswith("| 1 | good |")


def test_article_links_and_references():
    state = {"plan": PLAN, "evidence": EVIDENCE, "sections": [(2, "## B\n\nCheap [S1]."), (1, "## A\n\nFast [S2][S1].")]}
    md = build_article(state)
    assert "Fast [[1]](https://b.example)[[2]](https://a.example/x_%28y%29)." in md
    assert md.index("## A") < md.index("## B") < md.index("## References")
    assert "2. [One draft](https://a.example/x_%28y%29) (a.example, 2026-12-01)" in md


def test_check_only_new_sections_and_keep_old_verdicts(llm):
    state = {"plan": PLAN, "evidence": EVIDENCE, "to_write": [1, 2],
             "sections": [(1, "## A\n\nTrue [S1]. False [S1]. Ghost [S9]."), (2, "## B\n\nCheap [S2].")]}
    llm.unsupported = [["1.2"], []]
    out = merge_and_check_node(state)
    assert "True" in out["article"] and "False" not in out["article"] and "Ghost" not in out["article"]

    state.update(out, to_write=[2], sections=[state["sections"][0], (2, "## B\n\nCheaper [S2].")])
    out = merge_and_check_node(state)
    assert "True" not in llm.steps("citation_check")[1]             # section 1 is not checked again
    assert "False" not in out["article"] and "Cheaper" in out["article"]
    assert out["article"].count("## B") == 1


def test_no_claims_means_no_llm_call(llm):
    out = merge_and_check_node({"plan": PLAN, "evidence": [], "to_write": [1], "sections": [(1, "## A\n\nHello.")]})
    assert "References" not in out["article"] and llm.requests == []


def test_tidy_section():
    assert tidy_section("```markdown\n# Other\nText\n```", "Mine") == "## Mine\n\nText"
    assert "gsk_" not in tidy_section("key gsk_" + "a" * 30, "Mine")


def test_best_passages():
    task = {"title": "Costs", "goal": "Explain costs in 2026", "bullets": ["costs fell"]}
    assert best_passages(task, EVIDENCE)[0] == ("S2", "Costs fell in 2026.")
