"""Draw a simple diagram as a PNG with Pillow. Free: no image model is used.

Logic: the LLM returns only the TEXT of the boxes (see DiagramBox in schemas.py).
This file decides sizes and positions, so the words are always spelled correctly.
  steps       boxes joined by arrows, for a process or data flow
  comparison  boxes side by side without arrows
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache
from io import BytesIO
from math import ceil

from PIL import Image, ImageDraw, ImageFont

SCALE = 2                       # draw at double size, so text stays sharp
WIDTH, MARGIN, GAP, PAD = 1200, 40, 56, 18
COLORS = ["#2563EB", "#0F766E", "#B45309", "#7C3AED", "#BE123C", "#475569"]
MAX_BOXES, MAX_POINTS = 6, 4


FONTS = ("Arial.ttf", "arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf")   # Mac, Windows, Linux
# Pillow's built-in font knows only simple letters. Used when no font above exists.
SIMPLE = {"•": "-", "×": "x", "→": "->", "←": "<-", "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"',
          "≤": "<=", "≥": ">=", "≈": "~", "…": "..."}


@lru_cache
def font_file() -> str:
    for name in FONTS:
        try:
            ImageFont.truetype(name, 10)
            return name
        except OSError:
            continue
    return ""


def font(size: int):
    name = font_file()
    return ImageFont.truetype(name, size * SCALE) if name else ImageFont.load_default(size * SCALE)


def printable(text: str) -> str:
    if font_file():
        return text
    text = "".join(SIMPLE.get(c, c) for c in text)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def wrap(text: str, text_font, max_width: int) -> list[str]:
    """Break text into lines that fit. A very long word is cut into pieces."""
    lines, current = [], ""
    for word in " ".join(printable(text).split()).split(" "):
        while text_font.getlength(word) > max_width and len(word) > 1:
            cut = len(word)
            while cut > 1 and text_font.getlength(word[:cut]) > max_width:
                cut -= 1
            if current:
                lines.append(current)
                current = ""
            lines.append(word[:cut])
            word = word[cut:]
        candidate = f"{current} {word}".strip()
        if text_font.getlength(candidate) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    return lines + [current] if current else lines


def draw_diagram(title: str, layout: str, boxes: list[dict]) -> bytes:
    boxes = [b for b in boxes if b["label"].strip()][:MAX_BOXES]
    if len(boxes) < 2:
        raise LookupError("A diagram needs at least two boxes.")

    s = SCALE
    title_font, label_font, point_font = font(30), font(22), font(18)
    columns = len(boxes) if len(boxes) <= 3 else ceil(len(boxes) / 2)   # 4-6 boxes: two rows
    box_width = (WIDTH - 2 * MARGIN - GAP * (columns - 1)) // columns
    inner = (box_width - 2 * PAD) * s

    # 1. Break all text into lines first, because the box height depends on it.
    texts = []
    for number, box in enumerate(boxes, start=1):
        label = f"{number}. {box['label']}" if layout == "steps" else box["label"]
        points = [wrap(f"• {p}" if len(box["points"]) > 1 else p, point_font, inner)
                  for p in box["points"][:MAX_POINTS] if p.strip()]
        texts.append((wrap(label, label_font, inner), [line for p in points for line in p]))
    title_lines = wrap(title, title_font, (WIDTH - 2 * MARGIN) * s)
    head_height = PAD * 2 + 28 * max(len(label) for label, _ in texts)
    longest = max(len(points) for _, points in texts)
    box_height = head_height + (PAD * 2 + 25 * longest if longest else 0)

    # 2. Now the picture size is known.
    rows = ceil(len(boxes) / columns)
    top = MARGIN + 40 * len(title_lines) + 20
    height = top + rows * box_height + (rows - 1) * GAP + MARGIN
    image = Image.new("RGB", (WIDTH * s, height * s), "white")
    draw = ImageDraw.Draw(image)
    for n, line in enumerate(title_lines):
        draw.text((MARGIN * s, (MARGIN + 40 * n) * s), line, font=title_font, fill="#111827")

    # 3. Boxes. In "steps", the second row runs right to left, so arrows stay short.
    places = []
    for index, (label, points) in enumerate(texts):
        row, column = divmod(index, columns)
        if layout == "steps" and row == 1:
            column = columns - 1 - column
        x, y = MARGIN + column * (box_width + GAP), top + row * (box_height + GAP)
        places.append((row, x, y))
        color = COLORS[index % len(COLORS)]
        area = [x * s, y * s, (x + box_width) * s, (y + box_height) * s]
        draw.rounded_rectangle(area, 12 * s, fill="#F8FAFC", outline=color, width=2 * s)
        draw.rounded_rectangle([*area[:3], (y + head_height) * s], 12 * s, fill=color,
                               corners=(True, True, not longest, not longest))
        for n, line in enumerate(label):
            draw.text(((x + PAD) * s, (y + PAD + 28 * n) * s), line, font=label_font, fill="white")
        for n, line in enumerate(points):
            draw.text(((x + PAD) * s, (y + head_height + PAD + 25 * n) * s), line, font=point_font, fill="#1F2937")

    # 4. Arrows between neighbours.
    if layout == "steps":
        for (row, x, y), (next_row, next_x, next_y) in zip(places, places[1:]):
            if row != next_row:
                middle = x + box_width / 2
                arrow(draw, (middle, y + box_height + 6), (middle, next_y - 6))
            else:
                middle = y + box_height / 2
                start, end = (x + box_width + 6, next_x - 6) if next_x > x else (x - 6, next_x + box_width + 6)
                arrow(draw, (start, middle), (end, middle))

    data = BytesIO()
    image.save(data, "PNG", optimize=True)
    return data.getvalue()


def arrow(draw, start, end) -> None:
    (x1, y1), (x2, y2) = [(x * SCALE, y * SCALE) for x, y in (start, end)]
    size = 11 * SCALE
    dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)       # direction: -1, 0 or 1
    draw.line([x1, y1, x2 - dx * size, y2 - dy * size], fill="#475569", width=3 * SCALE)
    base = (x2 - dx * size, y2 - dy * size)
    side = size * 0.7
    draw.polygon([(x2, y2), (base[0] - dy * side, base[1] - dx * side),
                  (base[0] + dy * side, base[1] + dx * side)], fill="#475569")
