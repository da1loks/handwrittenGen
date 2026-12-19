"""Export coloured Scrawler strokes to editable XNotes A4 pages and a matching SVG."""

import json
import math
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path


DPI = 150
WIDTH, HEIGHT = (mm * DPI / 25.4 for mm in (210, 297))
MARGIN, RIGHT, TOP = 65, 40, 48
TEXT_WIDTH = WIDTH - MARGIN - RIGHT
PITCH, SKETCH_HEIGHT = 60, 156
BODY_SIZE, BODY_HEIGHT = 56, 55
SECTION_PITCH, HEADING_PITCH, GAP = 76, 104, 20
WHITE = "#FFFFFF"


def _smooth(points):
    """Round each pen-down trajectory independently, retaining its endpoints."""
    if len(points) < 3:
        return points
    a = points[0]
    out = [a]
    for i in range(1, len(points) - 1):
        b, c = points[i], points[i + 1]
        if i < len(points) - 2:
            c = ((b[0] + c[0]) / 2, (b[1] + c[1]) / 2)
        bend = math.hypot(a[0] - 2 * b[0] + c[0], a[1] - 2 * b[1] + c[1])
        steps = min(16, max(1, math.ceil(math.sqrt(bend / (4 * 0.025)))))
        for k in range(1, steps):
            t = k / steps
            u = 1 - t
            out.append((u*u*a[0] + 2*u*t*b[0] + t*t*c[0], u*u*a[1] + 2*u*t*b[1] + t*t*c[1]))
        out.append(c)
        a = c
    return out


def _route(top, pen_width):
    """Sketch in a 520 × 120 box, with editable endpoints, arrow and flag."""
    scale = min((TEXT_WIDTH - pen_width) / 520, (SKETCH_HEIGHT - 16 - pen_width) / 120)

    def draw(path):
        return WHITE, [(WIDTH / 2 + (x - 260) * scale, top + SKETCH_HEIGHT / 2 + (y - 60) * scale)
                       for x, y in path]

    def segment(a, b):
        n = math.ceil(math.dist(a, b) / 3)
        return draw((a[0] + (b[0] - a[0]) * i/n, a[1] + (b[1] - a[1]) * i/n)
                    for i in range(n + 1))

    def ring(x, y):
        return draw((x + 8 * math.cos(i * math.pi / 16), y + 8 * math.sin(i * math.pi / 16))
                    for i in range(33))

    stops = [(30, 94), (172, 18), (324, 102), (470, 57)]
    trail = [stops[0]]
    for (x0, y0), (x1, y1) in zip(stops, stops[1:]):
        for i in range(1, 65):
            t = i / 64
            trail.append((x0 + (x1-x0)*t, y0 + (y1-y0)*t*t*(3-2*t)))
    yield ring(22, 94)
    yield draw(trail)
    mid = len(trail) // 2
    a, tip, b = trail[mid-1:mid+2]
    dx, dy = ((v - u) * 18 / math.dist(a, b) for u, v in zip(a, b))
    x, y = tip[0] - dx, tip[1] - dy
    yield segment((x - dy*0.46, y + dx*0.46), tip)
    yield segment(tip, (x + dy*0.46, y - dx*0.46))
    yield ring(478, 57)
    yield segment((478, 49), (478, 10))
    yield segment((478, 10), (506, 19))
    yield segment((506, 19), (478, 28))


def body_scale(span, height, fill):
    # Keep the aspect ratio of every letter. Short paragraph endings stay natural.
    size = BODY_SIZE * (1.06 if fill else 1)
    return min(size, TEXT_WIDTH / span if span else size, BODY_HEIGHT / height if height else size)


def _place(line, top, size, box_height):
    points = [(float(x), float(y), float(up)) for x, y, up in line["points"]]
    if not points or not all(math.isfinite(v) for p in points for v in p):
        raise ValueError("A line needs finite Scrawler points")
    colors = line["colors"]
    if len(colors) != 1 + sum(up > 0.5 for _, _, up in points[:-1]):
        raise ValueError("Expected one colour per pen stroke")
    underline = line.get("underline", colors[0])
    if not all(re.fullmatch(r"#[a-fA-F0-9]{6}", color) for color in (*colors, underline)):
        raise ValueError("Expected #RRGGBB colours")

    xs, ys, _ = zip(*points)
    left, low = min(xs), min(ys)
    span, height = max(xs) - left, max(ys) - low
    if line.get("heading") or line.get("section"):
        available = WIDTH - 2 * MARGIN if line.get("heading") else TEXT_WIDTH
        scale = min(size, available / span if span else size, box_height / height if height else size)
    else:
        scale = body_scale(span, height, line.get("fill"))
    start = (WIDTH - span * scale) / 2 if line.get("heading") else MARGIN
    center = sorted(ys)[len(ys) // 2]
    offset = min(max(0, box_height / 2 - (center - low) * scale), max(0, box_height - height * scale))
    stroke = []
    palette = iter(colors)
    for i, (x, y, up) in enumerate(points):
        stroke.append((start + (x-left) * scale, top + offset + (y-low) * scale))
        if up > 0.5 or i == len(points) - 1:
            yield next(palette), _smooth(stroke)
            stroke = []
    if line.get("heading") or line.get("section"):
        width = min(TEXT_WIDTH, span * scale + 10)
        start = (WIDTH - width) / 2 if line.get("heading") else MARGIN
        yield underline, [(start + width*t, top + box_height + 7 - 2*t + 5*t*(1-t))
                          for t in (i / 47 for i in range(48))]


def _metrics(line):
    if line.get("heading"):
        return 80, 82, HEADING_PITCH
    if line.get("section"):
        return 64, 62, SECTION_PITCH
    return BODY_SIZE, BODY_HEIGHT, PITCH


def _advance(line):
    return _metrics(line)[2] + (SKETCH_HEIGHT if line.get("route") else 0)


def _layout(lines, pen_width):
    pages = [[]]
    top = TOP
    for i, line in enumerate(lines):
        size, box_height, pitch = _metrics(line)
        if line.get("gap"):
            top += GAP
        advance, keep = _advance(line), 0
        j = i
        while j + 1 < len(lines) and (lines[j].get("heading") or lines[j].get("section")):
            j += 1
            keep += _advance(lines[j]) + (GAP if lines[j].get("gap") else 0)
            if advance + keep > HEIGHT - 2 * TOP:
                # An oversized group of headings cannot stay on a single page.
                keep = 0
                break
        if pages[-1] and top + advance + keep > HEIGHT - TOP:
            pages.append([])
            top = TOP
        strokes = list(_place(line, top, size, box_height))
        if line.get("route"):
            strokes.extend(_route(top + pitch, pen_width))
        for color, path in strokes:
            pages[-1].append([color, [[round(x, 2), round(y, 2)] for x, y in path]])
        top += advance
    return pages


def _manifest(pages, pen_width):
    def item(color, path):
        return {
            "kind": "stroke", "tool": "pen", "smooth_scale": 0,
            "config": {"base_width": pen_width, "pressure_enabled": False, "pressure_min_factor": 0.35,
                       "direction_strength": 0, "rgba": [*bytes.fromhex(color[1:]), 255]},
            "samples": [[x, y, 1] for x, y in path],
        }

    return {
        "format": "xnote", "version": 1, "writer": 67, "dpi": DPI,
        "created": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "has_pdf": False, "bookmarks": [],
        "pages": [{"width": WIDTH, "height": HEIGHT, "pdf_page": None,
                   "items": [item(color, path) for color, path in page]} for page in pages],
        "style": {"page_color": [0, 0, 0, 255], "pattern": "dots",
                  "pattern_color": [65, 70, 80, 255], "spacing": 30},
    }


def _svg(pages, pen_width):
    yield (f'<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="{297*len(pages)}mm" '
           f'viewBox="0 0 {WIDTH} {HEIGHT*len(pages)}">')
    yield ('<defs><pattern id="dots" patternUnits="userSpaceOnUse" x="15" y="15" width="30" height="30">'
           '<circle cx="15" cy="15" r="2" fill="#414650"/></pattern></defs>')
    for i, page in enumerate(pages):
        yield f'<g transform="translate(0 {i*HEIGHT})">'
        yield f'<rect width="{WIDTH}" height="{HEIGHT}" fill="black"/>'
        yield f'<rect x="15" y="15" width="{WIDTH-15}" height="{HEIGHT-15}" fill="url(#dots)"/>'
        yield f'<g fill="none" stroke-width="{pen_width}" stroke-linecap="round" stroke-linejoin="round">'
        for color, path in page:
            # A single tap needs a zero-length segment for SVG to draw its round end cap.
            coords = " ".join(f"{x},{y}" for x, y in path)
            if len(path) == 1:
                coords += " l0,0"
            yield f'<path stroke="{color}" d="M{coords}"/>'
        yield '</g></g>'
    yield '</svg>'


def export_note(folder: Path, lines: list[dict], pen_width: float = 2.5) -> None:
    """Write note.xnote, note.svg and ink.json using one common set of page-local pen paths.

    Each line has absolute [x, y, pen_up] points and one #RRGGBB colour per pen-down
    stroke. Optional heading, section, gap and route flags control the page layout.
    """
    if not lines or pen_width not in (1.5, 2.5):
        raise ValueError("Expected a non-empty note and a 1.5 or 2.5 pen")
    pages = _layout(lines, pen_width)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Choose an empty output folder")
    with zipfile.ZipFile(folder / "note.xnote", "x", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(_manifest(pages, pen_width), separators=(",", ":")))
    (folder / "note.svg").write_text("\n".join(_svg(pages, pen_width)), encoding="utf-8")
    (folder / "ink.json").write_text(json.dumps(pages, separators=(",", ":")), encoding="utf-8")
