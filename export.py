"""Workflow step 13: save the article as Markdown and as a ZIP with its images."""
from __future__ import annotations

import zipfile
from pathlib import Path

from citations import build_article
from images import run_folder
from schemas import State
from textutil import safe_slug


def image_markdown(image: dict) -> str:
    alt = image["alt"].replace("[", "").replace("]", "").replace("\n", " ")
    caption = image["caption"].replace("\n", " ").replace("*", "").strip()
    return f"![{alt}]({image['path']})\n*{caption} {image['credit']}*"


def save_node(state: State) -> dict:
    """Also runs when the human stops at the draft, so the draft is never lost."""
    images = state.get("images") or []
    final = build_article(state, {i["section_id"]: image_markdown(i) for i in images})
    folder = run_folder(state)
    folder.mkdir(parents=True, exist_ok=True)
    ending = "" if state["status"] == "approved" else "_draft"
    name = safe_slug(state["plan"]["blog_title"]) + ending
    (folder / f"{name}.md").write_text(final, encoding="utf-8")
    make_zip(folder / f"{name}.zip", folder, f"{name}.md", [i["path"] for i in images])
    return {"final": final, "output_dir": str(folder)}


def make_zip(target: Path, folder: Path, md_name: str, image_paths: list[str]) -> None:
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in [md_name, *image_paths]:
            archive.write(folder / relative, arcname=relative)
