"""Turn a UTF-8 text file into editable XNotes pages using Scrawler-open."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from .adapter import apply_adapter, load_adapter
from .reference import read_reference
from .colored_note import BODY_SIZE, TEXT_WIDTH, body_scale, export_note
from .ink_roles import EQUATION, EXPLICIT, PALETTE, ROLES

DASHES = {"\u2013": "-", "\u2014": "-", "−": "-"}
SYMBOLS = str.maketrans({**DASHES, "²": "^2", "³": "^3", "×": "·", "÷": "/"})
LIST_ITEM = re.compile(r"^(?:[-*•]|\d+[.)])\s")
MAX_CHARS = 80  # Bound context for the recogniser even on very narrow text.
CHAR_WIDTH = 17.8  # Median on labelled A4 handwriting samples.
COLOR_MODES = ("minimal", "white")


def split_at(text, limit):
    if len(text) <= limit:
        return len(text)
    for expr in EQUATION.finditer(text):
        if 0 < expr.start() < limit < expr.end() and len(expr[0]) <= limit:
            return expr.start() - 1 if text[expr.start() - 1] == " " else expr.start()
    space = text.rfind(" ", 0, limit + 1)
    return space if space > 0 else limit


def row_end(text, measure):
    """Prefer a complete word close to the right margin, keeping inline maths together."""
    limit = min(MAX_CHARS, len(text))
    protected = {i for m in EQUATION.finditer(text[:2 * MAX_CHARS])
                 if len(m[0]) <= MAX_CHARS for i in range(m.start(), m.end())}
    stops = [i for i in range(1, limit + 1)
             if i == len(text) or (text[i] == " " and i not in protected)]
    best, error = None, float("inf")
    for stop in reversed(stops):
        used = measure(text[:stop]) / TEXT_WIDTH
        # A small adjustment to the timing budget can save a whole line at the
        # end of a paragraph. Do not pack every line this tightly.
        if stop == len(text) and used <= 1.17:
            return stop
        if used > 1.09:
            continue
        cost = abs(used - 1)
        if text[:stop].rsplit(" ", 1)[-1].lower() in {"в", "на", "и", "с", "к", "по", "о", "из", "не"}:
            cost += .055
        if cost < error:
            best, error = stop, cost
        if used < .92:
            break
    return best or (stops[0] if stops else limit)


def plan_note(text, route=False, measure=None, keep_lines=False, alphabet=None, color_mode="minimal"):
    """Set ink and underline colours before splitting paragraphs into rows."""
    if color_mode not in COLOR_MODES:
        raise ValueError("Choose minimal or white")
    source = text.strip().splitlines()
    blocks, gap = [], False
    if measure is None:
        measure = lambda s: len(s) * CHAR_WIDTH
    for i, raw in enumerate(source):
        value = " ".join(raw.split()).translate(SYMBOLS)
        if not value:
            gap = True
            continue
        heading = value.startswith("# ")
        section = value.startswith("## ")
        if heading or section:
            value = value.split(" ", 1)[1]
        match = re.match(r"^\[([а-яА-ЯёЁ]+)\]\s*", value)
        override = None
        if match and match[1].lower() in EXPLICIT:
            override = EXPLICIT[match[1].lower()]
            value = value[match.end():]
        if not value:
            continue
        key = value.lower().rstrip(":.!")
        following = source[i + 1].strip() if i + 1 < len(source) else ""
        short_title = ((gap or i == 0) and len(value) <= 24 and value[-1].isalpha()
                       and bool(following) and not following[0].islower()
                       and not LIST_ITEM.match(value) and not EQUATION.search(value))
        if not heading and override is None and (key in EXPLICIT or short_title):
            section = True
        role = 0 if color_mode == "white" or override is None else override
        if gap and route and blocks and not blocks[-1]["heading"]:
            blocks[-1]["route"] = True
            route = False
        last_equation = next((m for m in EQUATION.finditer(value) if m.end() == len(value)), None)
        flow = not (keep_lines or heading or section or override is not None
                    or LIST_ITEM.match(value) or EQUATION.fullmatch(value.rstrip(".,;")))
        if flow and not gap and blocks and blocks[-1]["flow"]:
            blocks[-1]["text"] += " " + value
        else:
            blocks.append(dict(text=value, role=role, heading=heading, section=section,
                               gap=gap, route=False))
            if color_mode == "minimal" and section and override is None and key in EXPLICIT:
                blocks[-1]["underline"] = PALETTE[EXPLICIT[key]]
        # A line ending with a bare equation may be followed by its legend.
        blocks[-1]["flow"] = flow and last_equation is None
        gap = False
    if not blocks:
        raise ValueError("Нет текста для конспекта")
    if alphabet is not None:
        invalid = sorted({c for block in blocks for c in block["text"] if c not in alphabet})
        if invalid:
            raise ValueError("Замени символы, которых нет в модели " + " ".join(invalid))
    if route:
        blocks[-1]["route"] = True
    plan = []
    for block in blocks:
        block.pop("flow")
        value = block["text"]
        while value:
            if block["heading"] or block["section"]:
                stop = split_at(value, 40 if block["heading"] else 56)
            else:
                stop = row_end(value, measure)
            more = stop < len(value)
            plan.append(dict(block, text=value[:stop],
                             route=block["route"] and not more, fill=more))
            block["gap"] = False
            start = stop + int(value[stop:stop+1] == " ")
            value = value[start:]
    return plan


def stable_durations(text, predict):
    """Estimate long lines in two contexts, then draw them as one continuous line.

    On long Russian strings the stock planner sometimes collapses to half the
    expected point count. Its single-sample space is a safe place to join plans.
    """
    if len(text) <= 50:
        return predict(text)
    mid = len(text) // 2
    spaces = [i for i, c in enumerate(text) if c == " " and 0 < i < len(text) - 1]
    if not spaces:
        return predict(text[:mid]) + predict(text[mid:])
    cut = min(spaces, key=lambda i: abs(i - mid))
    return predict(text[:cut]) + [1] + predict(text[cut+1:])


def line_budget(durations, spread, limit):
    """Keep the original handwriting plan unless it just exceeds the model limit."""
    def length(factor):
        return sum(max(1, round(d * factor)) for d in durations)

    count = length(spread)
    if count <= limit:
        return count, spread
    if count > 1.10 * limit:
        return float("inf"), spread
    # Reserve room for integer rounding. The spread controls the samples per
    # letter, while the reference handwriting and diffusion weights stay fixed.
    adjusted = spread * (limit - len(durations) * .5) / count
    if length(adjusted) > limit:
        return float("inf"), spread
    return count, adjusted


def load_writer(root, adapter=None):
    from . import tune

    torch.manual_seed(2026)

    class NoteWriter(tune.SiteModel):
        def _durations(self, text, semb):
            predict = super()._durations
            return stable_durations(text, lambda piece: predict(piece, semb))

    points, ref_text = read_reference(root, tune.MAX_POINTS)
    model = NoteWriter("site")
    if model.clean(ref_text) != ref_text:
        raise ValueError("Unsupported characters in ref.txt")
    ref = model.reference(points, ref_text)
    if adapter is not None:
        ckpt = load_adapter(root, adapter, tune.BASE_SHA256, ref_text)
        apply_adapter(model, ckpt)
    model.net.eval()
    return tune, model, ref


def select_ink(result, fill):
    """Among equally legible candidates, prefer the hand and a natural fit to the page."""
    best = result["cer"].min()

    def score(i):
        q = result["lines"][i]
        w, h = np.ptp(q[:, :2].cumsum(axis=0), axis=0)
        used = w * body_scale(w, h, fill) / TEXT_WIDTH
        under = max(0, .97 - used) if fill else 0
        over = max(0, w * BODY_SIZE / TEXT_WIDTH - 1.07)
        return result["cos"][i] - .35 * (under + over)

    return max(np.flatnonzero(result["cer"] == best), key=score)


def space_words(ink, text, counts):
    """Use a little more space at real pen lifts, never stretch a letter."""
    w, h = np.ptp(ink[:, :2], axis=0)
    scale = body_scale(w, h, True)
    room = .975 * TEXT_WIDTH / scale - w
    if room <= 0:
        return
    # A CTC space can be a few samples away from the actual jump between words.
    lifts = np.flatnonzero((ink[:-1, 2] > .5) & (np.diff(ink[:, 0]) > .2)) + 1
    cuts = set()
    for pos, char in zip(np.cumsum(counts), text):
        if char == " " and lifts.size:
            cut = lifts[np.argmin(abs(lifts - pos))]
            if abs(cut - pos) <= 6:
                cuts.add(cut)
    if cuts:
        offsets = np.zeros(len(ink))
        offsets[list(cuts)] = min(.16, room / len(cuts))
        ink[:, 0] += offsets.cumsum()


def generate_line(writer, row, ref, attempts, seed, retry_ref=None):
    """Retry once on a transcription mismatch. Preserve the better reading."""
    source = row["text"]
    title = row["heading"] or row["section"]

    def normalized(text):
        return re.sub(r"[\s$]", "", text.translate(str.maketrans(DASHES)))

    def variant(noise, reference):
        result = writer.write(source, reference, attempts=attempts, seed=noise)
        if result["text"] != source:
            raise ValueError("The writer would drop part of the text")
        pick = result["pick"] if title else select_ink(result, row["fill"])
        q = result["lines"][pick]
        read = writer.read(q)
        # OCR often adds TeX delimiters or normalises spaces around formulae.
        mismatch = normalized(read) != normalized(source)
        score = (mismatch, result["cer"][pick])
        return score, q, result["durations"], read, noise

    best = variant(seed, ref)
    retry = attempts > 1 and best[0][0]
    if retry:
        best = min(best, variant(seed + 1_000_003, retry_ref or ref), key=lambda v: v[0])
    return (*best[1:], retry)


def write(root, text, dest, width, attempts, seed, route, keep_lines=False, color_mode="minimal",
          adapter=None):
    root, dest = Path(root), Path(dest)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("Choose an empty output folder")
    if width not in (1.5, 2.5) or not 1 <= attempts <= 12:
        raise ValueError("Use a 1.5 or 2.5 pen and 1 to 12 attempts")
    start = time.perf_counter()
    tune, writer, ref = load_writer(root, adapter)
    advance = tune.ADVANCE * BODY_SIZE * 1.07

    def budget(value, retry=False):
        durations = writer._durations(value, ref["semb"])
        count, spread = line_budget(durations, ref["spread"], tune.MAX_POINTS)
        if retry and count <= tune.MAX_POINTS:
            # On a mismatch, move timing slightly towards the user's typical
            # character width. Keep an already compressed plan unchanged.
            ratio = CHAR_WIDTH * len(value) / (count * advance)
            return line_budget(durations, spread * min(1.04, max(.96, ratio)), tune.MAX_POINTS)
        return count, spread

    def measure(value):
        # Local Scrawler samples advance about 7% further than the global mean.
        return budget(value)[0] * advance

    plan = plan_note(text, route, measure, keep_lines, alphabet=writer.stoi, color_mode=color_mode)
    lines, meta = [], []
    while plan:
        row = plan.pop(0)
        source = row["text"]
        row_ref = dict(ref, spread=budget(source)[1])
        retry_ref = dict(ref, spread=budget(source, retry=True)[1])
        try:
            q, durations, recognised, used_seed, retried = generate_line(
                writer, row, row_ref, attempts, seed + len(lines), retry_ref)
        except ValueError as ex:
            if "too long" not in str(ex) or len(source) == 1:
                raise
            stop = split_at(source, len(source)//2)
            offset = stop + int(source[stop] == " ")
            plan[:0] = [dict(row, text=source[:stop], route=False, fill=True),
                        dict(row, text=source[offset:], gap=False)]
            continue
        title = row["heading"] or row["section"]
        colors = [PALETTE[row["role"]]] * (1 + np.count_nonzero(q[:-1, 2] > .5))
        absolute = q.copy()
        absolute[:, :2] = np.cumsum(q[:, :2], axis=0)
        if row["fill"] and not title:
            durations = tune.align(writer, ref, q, source, [writer.stoi[c] for c in source])
            space_words(absolute, source, durations)
        lines.append(dict(row, points=absolute.tolist(), colors=colors))
        item = dict(row, read=recognised, palette=dict(Counter(colors)), seed=used_seed, retried=retried)
        if not title:
            w, h = np.ptp(absolute[:, :2], axis=0)
            item["width_px"] = round(float(w * body_scale(w, h, row["fill"])), 1)
        meta.append(item)
        status = "OK" if recognised == source else "check readback.json"
        print(f"Line {len(lines)} - {status}", flush=True)
    export_note(dest, lines, width)
    report = dict(base_sha256=tune.BASE_SHA256, seed=seed, color_mode=color_mode,
                  palette=dict(zip(ROLES, PALETTE)), width=width,
                  seconds=round(time.perf_counter()-start, 2),
                  attempts=attempts, lines=meta)
    if adapter is not None:
        report["adapter_sha256"] = tune.sha(adapter)
    (dest / "readback.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dest / "note.xnote", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="UTF-8 text file")
    parser.add_argument("output", type=Path, help="New or empty destination directory")
    parser.add_argument("--data", type=Path, required=True, help="Directory with ref.npy and ref.txt")
    parser.add_argument("--adapter", type=Path, help="Optional LoRA trained with this reference")
    parser.add_argument("--pen", type=float, choices=(1.5, 2.5), default=2.5)
    parser.add_argument("--color", choices=COLOR_MODES, default="minimal",
                        help="Heading accents and explicit ink labels (default) or white ink")
    parser.add_argument("--attempts", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--route", action="store_true", help="Insert a simple route sketch")
    parser.add_argument("--keep-lines", action="store_true", help="Keep single newlines as hard breaks")
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        write(args.data, args.source.read_text(encoding="utf-8-sig"), args.output, args.pen,
              args.attempts, args.seed, args.route, args.keep_lines, args.color, args.adapter)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
