"""Prepare Scrawler-compatible reference and training data from manually labelled JSONL."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from .reference import read_reference


MAX_POINTS = 1200
STEP = 0.05


def normalize(strokes):
    """Sample each pen-down path at 1/20 of a line height, preserving taps and lifts."""
    if not isinstance(strokes, list) or not strokes:
        raise ValueError("expected at least one stroke")
    if len(strokes) > MAX_POINTS:
        raise ValueError("too many strokes for one line")
    paths = []
    for stroke in strokes:
        points = np.asarray(stroke)
        if (points.ndim != 2 or not len(points) or points.shape[1] < 2
                or points.dtype.kind not in "iuf" or not np.isfinite(points).all()):
            raise ValueError("each stroke needs a non-empty list of finite [x, y] points")
        paths.append(points[:, :2].astype(np.float64))
    height = max(path[:, 1].max() for path in paths) - min(path[:, 1].min() for path in paths)
    if not np.isfinite(height) or height <= 0:
        raise ValueError("expected a positive, finite line height")

    # Check arc lengths before allocating any resampled points for a nearly flat line.
    sampled = []
    total = 0
    for path in paths:
        path = (path - paths[0][0]) / height
        lengths = np.hypot(*np.diff(path, axis=0).T)
        distance = np.r_[0., lengths.cumsum()]
        length = distance[-1]
        if not np.isfinite(length) or length > MAX_POINTS * STEP:
            raise ValueError("stroke too long for the model")
        grid = np.r_[np.arange(0., length, STEP), length]
        total += len(grid)
        if total > MAX_POINTS:
            raise ValueError("too many pen points, divide the text into shorter lines")
        line = np.zeros((len(grid), 3))
        for axis in (0, 1):
            line[:, axis] = np.interp(grid, distance, path[:, axis])
        line[-1, 2] = 1.
        sampled.append(line)
    ink = np.concatenate(sampled)
    ink[1:, :2] = np.diff(ink[:, :2], axis=0)
    if not np.isfinite(ink).all() or np.abs(ink[:, :2]).max() > MAX_POINTS:
        raise ValueError("invalid jumps between strokes")
    return ink.astype(np.float32)


def _note_page(folder, item, notes):
    name = item["xnote"]
    if not isinstance(name, str) or Path(name).anchor or Path(name).suffix.lower() != ".xnote":
        raise ValueError("xnote must be a relative .xnote path")
    path = (folder / name).resolve()
    if not path.is_relative_to(folder):
        raise ValueError("xnote must be inside the dataset directory")
    if path not in notes:
        with zipfile.ZipFile(path) as archive:
            manifest = archive.getinfo("manifest.json")
            if manifest.flag_bits & 1:
                raise ValueError("encrypted manifests are not supported")
            if manifest.file_size > 64 * 1024**2:
                raise ValueError("manifest.json exceeds 64 MiB")
            content = archive.read(manifest)
        note = json.loads(content)
        if not isinstance(note, dict) or not isinstance(note.get("pages"), list):
            raise ValueError("invalid note pages")
        notes[path] = (hashlib.sha256(content).digest(), note["pages"])

    digest, pages = notes[path]
    page = item.get("page")
    if type(page) is not int or not 1 <= page <= len(pages):
        raise ValueError("invalid page, numbering starts at 1")
    body = pages[page - 1]
    if not isinstance(body, dict) or not isinstance(body.get("items"), list):
        raise ValueError("invalid page items")
    objects = body["items"]
    indices = item.get("indices")
    if (not isinstance(indices, list) or not indices
            or any(type(i) is not int or not 0 <= i < len(objects) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("indices must refer to distinct page items, numbering starts at 0")
    paths = []
    for i in indices:
        obj = objects[i]
        if (not isinstance(obj, dict) or obj.get("kind") != "stroke" or obj.get("straight")
                or obj.get("tool", "pen") not in {"pen", "speed", "taper", "calligraphy"}):
            raise ValueError(f"item {i} is not a freehand pen stroke")
        paths.append(obj["samples"])
    return paths, digest


def build(source: Path, dest: Path, reference_dir=None, reference_only=False):
    """Prepare a fresh private dataset without loading any weights."""
    source, dest = Path(source).resolve(), Path(dest)
    if reference_only and reference_dir is not None:
        raise ValueError("use either --reference or --reference-only")
    if dest.exists():
        raise FileExistsError(f"choose a new destination, {dest} already exists")
    splits = {"train": [], "val": []}
    arrays = {"train": {}, "val": {}}
    seen, documents, notes = {}, {}, {}
    reference = None
    if reference_dir is not None:
        reference_dir = Path(reference_dir)
        points, text = read_reference(reference_dir, MAX_POINTS)
        if not text:
            raise ValueError("invalid external reference")
        reference = (text, points)
        seen[hashlib.sha256(np.rint(points * 1000).astype("<i4").tobytes()).digest()] = "ref"

    with source.open(encoding="utf-8-sig") as file:
        for index, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("expected an object")
                split = item.get("split")
                if split not in ("train", "val", "ref"):
                    raise ValueError("split must be train, val or ref")
                if reference_only and split != "ref":
                    raise ValueError("expected only a single ref row")
                text = item.get("text")
                if not isinstance(text, str) or not text.strip() or len(text.strip()) > 200:
                    raise ValueError("text must contain 1 to 200 characters")
                text = text.strip()
                if not text.isprintable():
                    raise ValueError("text must be a single line without control characters")
                doc = item.get("document")
                if not isinstance(doc, str) or not doc.strip():
                    raise ValueError("document must be a non-empty string")
                doc = doc.strip()
                if documents.setdefault(doc, split) != split:
                    raise ValueError("the same document appears in multiple splits")
                if ("xnote" in item) == ("strokes" in item):
                    raise ValueError("supply exactly one of strokes or xnote")
                if "xnote" in item:
                    paths, note_id = _note_page(source.parent, item, notes)
                    if documents.setdefault(note_id, split) != split:
                        raise ValueError("the same note appears in multiple splits")
                else:
                    paths = item["strokes"]
                q = normalize(paths)
                if len(q) < max(8, len(text)):
                    raise ValueError("too few pen points for this text")
                signature = hashlib.sha256(np.rint(q * 1000).astype("<i4").tobytes()).digest()
                if signature in seen:
                    raise ValueError(f"duplicate handwriting of row {seen[signature]}")
                seen[signature] = index
                if split == "ref":
                    if reference is not None:
                        raise ValueError("only one reference line is allowed")
                    reference = (text, q)
                    continue
                key = f"line{index}"
                page = hashlib.sha256(doc.encode()).hexdigest()[:16]
                splits[split].append(dict(id=key, origin=key, page=page, text=text, n=len(q)))
                arrays[split][key] = q
            except (TypeError, ValueError, OverflowError, OSError, KeyError, zipfile.BadZipFile) as error:
                raise ValueError(f"row {index}: {error}") from error

    if reference is None and reference_only:
        raise ValueError("provide a single ref row")
    if reference is None or (not reference_only and not all(splits.values())):
        raise ValueError("provide a reference and non-empty train and val splits")
    dest.mkdir(parents=True, exist_ok=False)
    for split, rows in splits.items():
        if not rows:
            continue
        (dest / f"{split}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez(dest / f"{split}.npz", **arrays[split])
    text, q = reference
    (dest / "ref.txt").write_text(text, encoding="utf-8")
    if reference_dir is not None:
        # A previous adapter is bound to the exact NPY bytes, including its header.
        shutil.copyfile(reference_dir / "ref.npy", dest / "ref.npy")
    else:
        np.save(dest / "ref.npy", q, allow_pickle=False)
    return {name: len(rows) for name, rows in splits.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="UTF-8 JSONL with one labelled line per row")
    parser.add_argument("dest", type=Path, help="New private output directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reference", type=Path, help="Reuse an adapter's ref.npy and ref.txt instead of a ref row")
    group.add_argument("--reference-only", action="store_true", help="Prepare one ref row for inference only")
    args = parser.parse_args()
    try:
        counts = build(args.source, args.dest, args.reference, args.reference_only)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Prepared {counts['train']} train, {counts['val']} validation and one reference line.")


if __name__ == "__main__":
    main()
