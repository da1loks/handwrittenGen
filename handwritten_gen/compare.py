"""Paired, deterministic comparison on unseen text. All results stay local."""
import argparse
import gc
import json
from pathlib import Path
import random

import numpy as np
import torch

from .adapter import apply_adapter, load_adapter
from .blind_review import render
from .train import load_model


def category(text):
    if any(c.isdigit() for c in text):
        return "numbers"
    return "long" if len(text) > 46 else "short"


def summarise(rows):
    digits = [r for r in rows if category(r["text"]) == "numbers"]

    def numbers(value):
        return "".join(c for c in value if c.isdigit())

    return dict(lines=len(rows),
                first=sum(r["text"] == r["reads"][0] for r in rows),
                any_exact=sum(r["text"] in r["reads"] for r in rows),
                attempts=sum(len(r["reads"]) for r in rows),
                exact=sum(r["reads"].count(r["text"]) for r in rows),
                cer=sum(sum(r["edits"]) for r in rows)
                / sum(len(r["text"]) * len(r["reads"]) for r in rows),
                writer_cos=float(np.mean([v for r in rows for v in r["writer_cos"]])),
                digits_exact=sum(numbers(s) == numbers(r["text"]) for r in digits for s in r["reads"]),
                digits_total=sum(len(r["reads"]) for r in digits))


def review_indices(texts, seed):
    rng = random.Random(seed)
    selected = []
    for group in ("short", "long", "numbers"):
        ids = [i for i, t in enumerate(texts) if category(t) == group]
        selected.extend(rng.sample(ids, min(5, len(ids))))
    rng.shuffle(selected)
    return selected


def comparison_models(args):
    models = {"current": args.control, "candidate": args.adapter}
    if args.other:
        models["other"] = args.other
    if not args.skip_base:
        models["base"] = None
    return models


def evaluate(args):
    texts = [t.strip() for t in args.text.read_text(encoding="utf-8-sig").splitlines() if t.strip()]
    seen = {r["text"] for split in ("train", "val")
            for r in json.loads((args.data / f"{split}.json").read_text(encoding="utf-8"))}
    reference = (args.data / "ref.txt").read_text(encoding="utf-8-sig").strip()
    seen.add(reference)
    if not texts or len(set(texts)) != len(texts) or set(texts) & seen:
        raise ValueError("Use distinct test phrases outside both splits")
    ids = review_indices(texts, args.seed)
    args.out.mkdir(exist_ok=False, parents=True)
    reports, ink, names = {}, {}, {}
    settings = dict(steps=args.steps, attempts=args.attempts, seed=args.seed, gain=args.gain)
    for name, path in comparison_models(args).items():
        tune, model, ref, _ = load_model(args.data, args.seed)
        from ._scrawler import site_model as sm
        sm.SAMPLE_STEPS = args.steps
        if path:
            ckpt = load_adapter(args.data, path, tune.BASE_SHA256, reference)
            apply_adapter(model, ckpt, args.gain)
            rank = ckpt["rank"]
            control_name = "Исходная"
            names[name] = (control_name if name == "current" else "Новая") + f" · Rank {rank}"
        if name == "current":
            # Use separate, unseen real lines for scoring. Do not rank attempts
            # by this vector. The writer classifier differs from the training encoder.
            val = json.loads((args.data / "val.json").read_text(encoding="utf-8"))
            with np.load(args.data / "val.npz", allow_pickle=False) as arrays:
                references = [r for r in val if len(r["text"]) >= 18] or val
                embs = [model._embed(arrays[r["id"]]) for r in references]
            center = torch.stack(embs).mean(0)
            settings["references"] = len(embs)
            settings["device"] = str(tune.DEVICE)
        rows = []
        ink[name] = {}
        for i, text in enumerate(texts):
            out = model.write(text, ref, attempts=args.attempts, seed=args.seed + i)
            if out["text"] != text:
                raise ValueError(f"Unsupported test string {i}")
            reads = ["".join(model.itos[c] for c in seq if len(model.itos[c]) == 1)
                     for seq in model._read(out["lines"])]
            scores = [float(model._embed(q) @ center) for q in out["lines"]]
            edits = [round(float(cer) * len(text)) for cer in out["cer"]]
            rows.append(dict(text=text, reads=reads, writer_cos=scores, edits=edits))
            if i in ids and path:
                ink[name][i] = [s.round(5).tolist() for s in tune.to_strokes(out["lines"][0])]
            if (i+1) % 12 == 0:
                print(name, i+1, flush=True)
        stats = {"all": summarise(rows)}
        for group in ("short", "long", "numbers"):
            group_rows = [r for r in rows if category(r["text"]) == group]
            if group_rows:
                stats[group] = summarise(group_rows)
        reports[name] = stats
        tune.write_json(args.out / f"{name}.json", dict(settings=settings, summary=stats, rows=rows,
                        adapter_sha256=tune.sha(path) if path else None))
        print(name, stats["all"], flush=True)
        del model, ref
        gc.collect()
        if name in ("candidate", "other"):
            blind = dict(models=[names["current"], names[name]], rows=[dict(text=texts[i],
                         variants=[ink["current"][i], ink[name][i]]) for i in ids])
            filename = "blind" if name == "candidate" else "blind_other"
            tune.write_json(args.out / f"{filename}.json", blind)
            (args.out / f"{filename}.html").write_text(
                render(blind, seed=args.seed + (name == "other")), encoding="utf-8")
    tune.write_json(args.out / "scores.json", dict(settings=settings, models=reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "adapter", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--other", type=Path, help="Additional LoRA for a separate pairwise review")
    parser.add_argument("--control", type=Path, required=True, help="Compare against a specific previous adapter")
    parser.add_argument("--skip-base", action="store_true", help="Only run the requested adapters")
    parser.add_argument("--seed", type=int, default=724100)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--gain", type=float, default=.65)
    args = parser.parse_args()
    if args.attempts < 1 or args.steps < 2:
        parser.error("Use positive attempts and at least two steps")
    evaluate(args)
