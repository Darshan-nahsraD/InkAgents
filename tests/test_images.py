import io
import zipfile
from pathlib import Path

import pytest

import diagrams
import images
from diagrams import draw_diagram

PNG = b"\x89PNG" + b"0" * 50
IDEA = {"section_id": 2, "alt": "a", "caption": "c", "prompt": "p", "search_query": "widget",
        "title": "How it works", "layout": "steps",
        "boxes": [{"label": "Input", "points": ["one"]}, {"label": "Output", "points": []}]}


class FakeResponse:
    status_code = 200

    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def json(self):
        return self.data

    def iter_content(self, size):
        yield self.data


def test_web_image_credit_and_safe_host(monkeypatch):
    base = {"title": "The [new] widget", "creator": "Ann", "license": "by", "license_version": "4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/", "foreign_landing_url": "https://photos.example/1"}
    results = [{**base, "thumbnail": "https://evil.example/x.png"},
               {**base, "title": "College entrance", "thumbnail": "https://api.openverse.org/v1/images/0/thumb/"},
               {**base, "thumbnail": "https://api.openverse.org/v1/images/1/thumb/"}]
    asked = []

    def get(url, **kwargs):
        asked.append(url)
        return FakeResponse({"results": results} if url == images.OPENVERSE else PNG)
    monkeypatch.setattr(images.requests, "get", get)
    idea = dict(IDEA)
    data, credit = images.web_image(idea)
    assert idea["alt"] == "The new widget" and idea["caption"] == "Related image:"
    assert not any("/0/" in url for url in asked)          # wrong title: not even downloaded
    assert data == PNG and not any("evil" in url for url in asked)
    assert credit == ("[The new widget](https://photos.example/1) by Ann, "
                      "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).")


def test_no_relevant_image_is_a_notice(monkeypatch):
    hit = {"title": "College entrance", "thumbnail": "https://api.openverse.org/v1/images/0/thumb/"}
    monkeypatch.setattr(images.requests, "get", lambda url, **k: FakeResponse({"results": [hit]}))
    out = images.get_images_node({"image_mode": "web", "image_plan": [IDEA], "run_id": "r" * 32,
                                  "plan": {"blog_title": "T"}})
    assert out["images"] == [] and "nothing suitable" in out["notices"][0]


def run_images(mode, *ideas):
    return images.get_images_node({"image_mode": mode, "image_plan": list(ideas), "run_id": "r" * 32,
                                   "plan": {"blog_title": "T"}})


def test_no_gemini_quota_draws_diagrams_instead(monkeypatch):
    class Quota(Exception):
        code = 429
    calls = []

    def fail(idea):
        calls.append(1)
        raise Quota
    monkeypatch.setattr(images, "gemini_image", fail)
    out = run_images("gemini", IDEA, {**IDEA, "section_id": 3})
    assert len(calls) == 1 and len(out["images"]) == 2              # Gemini is asked only once
    assert len(out["notices"]) == 1 and "diagrams were drawn" in out["notices"][0]


def test_diagram_mode_and_too_few_boxes():
    out = run_images("diagram", IDEA, {**IDEA, "boxes": IDEA["boxes"][:1]})
    assert [i["path"] for i in out["images"]] == ["images/image_1.png"]
    assert (images.OUTPUT_DIR / "t_rrrrrrrr" / "images" / "image_1.png").read_bytes().startswith(b"\x89PNG")
    assert "Image 2 was skipped" in out["notices"][0]


@pytest.mark.parametrize("layout", ["steps", "comparison"])
@pytest.mark.parametrize("count", [2, 3, 4, 5, 6, 9])
def test_diagram_sizes_and_long_text(layout, count):
    box = {"label": "Convolution " * 5, "points": ["x" * 200, "short", "", "a b c " * 20]}
    assert images.image_type(draw_diagram("Title " * 30, layout, [box] * count)) == "png"


def test_backup_font_gets_simple_letters(monkeypatch):
    monkeypatch.setattr(diagrams, "font_file", lambda: "")
    assert diagrams.printable("• 3 × 3 → café") == "- 3 x 3 -> cafe"
    assert draw_diagram("T", "steps", [{"label": "3 × 3", "points": ["• a"]}] * 2).startswith(b"\x89PNG")


def test_images_only_after_approval_and_text_unchanged(monkeypatch, start, llm):
    monkeypatch.setattr(images, "web_image", lambda idea: (PNG, "By Ann."))
    llm.sections = 5
    run = start("Illustrated blog", "web")
    run.answer(action="approve")
    assert llm.steps("image_plan") == [] and "plan_images" not in run.nodes
    approved = run.review["article"]
    assert run.answer(action="approve") is None

    final, folder = run.state["final"], Path(run.state["output_dir"])
    block = "![A widget](images/image_1.png)\n*How a widget works. By Ann.*\n\n"
    assert final.replace(block, "") == approved
    assert final.index("## Part 2") < final.index(block) < final.index("## Part 3")
    with zipfile.ZipFile(io.BytesIO(next(folder.glob("*.zip")).read_bytes())) as archive:
        assert sorted(archive.namelist()) == ["images/image_1.png", "widgets_v1.md"]
