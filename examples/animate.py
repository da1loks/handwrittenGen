"""Replay the bundled note for the README. Run with python examples/animate.py."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw


SOURCE = Path(__file__).with_name("note.xnote")
OUTPUT = SOURCE.parents[1] / "docs" / "assets"
AA = 4
FRAME_MS = 40


def paper(size, detail):
    background = "#fffdf7" if detail else "#111923"
    page = Image.new("RGB", tuple(n * AA for n in size), background)
    draw = ImageDraw.Draw(page)
    w, h = page.size
    if detail:
        for x in range(20 * AA, w, 40 * AA):
            draw.line((x, 0, x, h), "#d8e5ee", AA)
        for y in range(20 * AA, h, 40 * AA):
            draw.line((0, y, w, y), "#d8e5ee", AA)
    else:
        for x in range(15 * AA, w, 30 * AA):
            for y in range(10 * AA, h, 30 * AA):
                draw.circle((x, y), AA, "#354456")
    return page


def trace(canvas, path, color, width):
    draw = ImageDraw.Draw(canvas)
    points = [tuple(xy) for xy in np.rint(path).astype(int)]
    draw.line(points, color, width, joint="curve")
    for p in (points[0], points[-1]):
        draw.circle(p, (width - 1) / 2, color)


def tip(canvas, point, detail):
    draw = ImageDraw.Draw(canvas)
    if not detail:
        draw.circle(tuple(point), 6 * AA, "#52cbff")
        draw.circle(tuple(point), 3 * AA, "white")
        return

    # A short stylus, aligned along its axis with the nib at the last sample.
    def part(vertices, color):
        axes = np.array([[3, 4], [4, -3]]) / 5
        points = point + AA * (np.array(vertices) @ axes)
        draw.polygon([tuple(p) for p in points], color)

    part([(-1, 0), (1, 0), (7, 18), (-7, 18)], "#8495ad")
    part([(-1, 0), (1, 0), (3, 6), (-3, 6)], "#102f56")
    part([(-7, 17), (7, 17), (7, 78), (4, 82), (-4, 82), (-7, 78)], "#182841")
    part([(-5, 18), (-2, 18), (-2, 79), (-5, 77)], "#465f81")
    part([(-7, 68), (7, 68), (7, 72), (-7, 72)], "#50bff1")


def timing(paths):
    # The note stores ordered coordinates without timestamps. Slow down at
    # tight bends and allow time for lifts, including the return to a new line.
    end = 0
    previous = paths[0][0]
    for path in paths:
        deltas = np.diff(path, axis=0)
        lengths = np.linalg.norm(deltas, axis=1)
        tangent = deltas / np.maximum(lengths[:, None], 1e-6)
        turns = np.linalg.norm(np.diff(tangent, axis=0), axis=1)
        cost = lengths * (1 + 0.6 * np.r_[0, turns])
        start = end + 4 + 0.35 * np.linalg.norm(path[0] - previous)
        times = start + np.r_[0, cost.cumsum()]
        yield times
        end, previous = times[-1], path[-1]


def render(items, detail=False):
    size = (1000, 240) if detail else (1080, 710)
    scale = 2.45 if detail else 1.3
    width = round(2.5 * scale * AA)
    page = paper(size, detail)
    # Stroke ranges of the bundled example: title, then body. The close-up
    # is the first sentence after the example heading.
    paths = [np.array(s["samples"], dtype=float)[:, :2] for s in items]
    if detail:
        paths = paths[70:84]
    else:
        for path in paths[:13]:
            path[:, 0] -= 187  # Center the title within the cropped page.
    points = np.vstack(paths)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    colors = ["#173d80" if detail else "#eff6ff"] * len(paths)
    if not detail:
        colors[69] = "#58c4ff"
    first = 0 if detail else 13
    times = list(timing(paths[first:]))
    for path in paths:
        path[:] = ((path - center) * scale + np.array(size) / 2) * AA

    # A fixed palette keeps the grid and ink stable between frames.
    sample = page.copy()
    for path, color in zip(paths, colors):
        trace(sample, path, color, width)
    tip(sample, paths[-1][-1], detail)
    palette = sample.resize(size, Image.Resampling.BOX).quantize(colors=128)
    del sample

    def snapshot(position=None):
        frame = page
        if position is not None:
            frame = page.copy()
            tip(frame, position, detail)
        small = frame.resize(size, Image.Resampling.BOX)
        return small.quantize(palette=palette, dither=Image.Dither.NONE)

    for i in range(first):
        trace(page, paths[i], colors[i], width)
    paths, colors = paths[first:], colors[first:]
    frames = []
    i = 0
    drawn = 0
    for now in np.linspace(0, times[-1][-1], 145 if detail else 290, endpoint=False):
        while now >= times[i][-1]:
            trace(page, paths[i][drawn:], colors[i], width)
            i += 1
            drawn = 0
        path, t = paths[i], times[i]
        if now < t[0]:
            # During a short lift, move the nib without adding ink.
            pos = None
            a = paths[i - 1][-1] if i else path[0]
            if detail or (i and np.linalg.norm(path[0] - a) < 120 * AA):
                start = times[i - 1][-1] if i else 0
                fraction = (now - start) / (t[0] - start)
                lift = (12 if detail else 4) * AA * np.sin(np.pi * fraction)
                pos = a + (path[0] - a) * fraction - [0, lift]
        else:
            j = t.searchsorted(now, side="right") - 1
            fraction = (now - t[j]) / (t[j + 1] - t[j])
            pos = path[j] + (path[j + 1] - path[j]) * fraction
            trace(page, np.vstack((path[drawn:j + 1], pos)), colors[i], width)
            drawn = j
        frames.append(snapshot(pos))
    trace(page, paths[i][drawn:], colors[i], width)
    for k in range(i + 1, len(paths)):
        trace(page, paths[k], colors[k], width)
    frames.append(snapshot())
    output = OUTPUT / ("detail.gif" if detail else "writing.gif")
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0,
                   duration=[FRAME_MS] * (len(frames) - 1) + [3000],
                   disposal=1, optimize=False)


if __name__ == "__main__":
    with ZipFile(SOURCE) as archive:
        strokes = json.loads(archive.read("manifest.json"))["pages"][0]["items"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    render(strokes)
    render(strokes, detail=True)
