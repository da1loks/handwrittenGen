"""Fit a separate LoRA using Scrawler's frozen Russian recogniser and style encoder."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .adapter import load_adapter, restore
from .reference import read_reference, reference_hash


def load_model(data, seed):
    from . import tune

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    model = tune.SiteModel("site")
    points, text = read_reference(data, tune.MAX_POINTS)
    if model.clean(text) != text:
        raise ValueError("Unsupported characters in ref.txt")
    ref = model.reference(points, text)
    return tune, model, ref, reference_hash(data, text)


def aligned(tune, model, ref, data, cache):
    names = ("train.json", "train.npz", "val.json", "val.npz", "ref.npy", "ref.txt")
    digest = [tune.sha(data / name) for name in names]
    if cache and cache.exists():
        result = torch.load(cache, map_location="cpu", weights_only=True)
        if result["digest"] != digest:
            raise ValueError("Data changed, choose a new alignment cache")
    else:
        result, seen = {"digest": digest}, set()
        for split in ("train", "val"):
            result[split], skipped = tune.load_split(data, split, model, ref, seen)
            if skipped:
                raise ValueError(f"Unusable {split} samples: {skipped[:5]}")
        if cache:
            torch.save(result, cache)
    return result["train"], sorted(result["val"], key=lambda row: len(row[0]))


def pen_features(xy, up, tune, scale):
    # Undo the denoiser's residual coordinate system. Both encoders start at (0,0).
    delta = torch.diff(xy, dim=0) * xy.new_tensor([tune.SCALE_X, tune.SCALE_Y])
    delta = F.pad(delta + xy.new_tensor([tune.ADVANCE, 0.]), (0, 0, 1, 0))
    height = delta[:, 1].cumsum(0)
    if scale == 50:
        height = height - height.median()
    return torch.cat((scale * delta, up[:, None], height[:, None]), dim=-1)[None]


class PerceptualLoss:
    """Score one unpadded conditional prediction per batch, retaining input gradients."""

    def __init__(self, tune, model):
        self.tune = tune
        self.ocr = model.recognisers["any"].eval().requires_grad_(False)
        self.style = model.style_net.eval().requires_grad_(False)
        # cuDNN needs training-mode RNNs to retain the backward buffers. Keep
        # both networks deterministic, including the style projection's dropout.
        for rnn in (self.ocr.rnn, self.style.gru):
            rnn.dropout = 0.
            rnn.train()
        self.null_token = model.null_token
        self.last = None

    def capture(self, module, inputs, output):
        # The final pass supersedes the optional no-grad self-conditioning pass.
        self.last = (inputs[1], inputs[2], output)

    def losses(self, rows, rng):
        times, cond, (xy, logits) = self.last
        self.last = None
        eligible = ((times < 70) & (cond["char"][:, 0] != self.null_token)).nonzero().flatten().tolist()
        if not eligible:
            return xy.new_zeros(()), xy.new_zeros(())
        i = rng.choice(eligible)
        original, plan = rows[i]
        n = len(original)
        xy = xy[i, :n].float()
        lift = logits[i, :n].float().sigmoid()
        lift = torch.cat((lift[:-1], lift.new_ones(1)))
        # Progress restarts at zero for every letter, including doubled letters.
        ids = plan[0][plan[4] == 0].to(xy.device)
        scores = self.ocr(pen_features(xy, lift, self.tune, 20))[0].log_softmax(-1)
        ctc = F.ctc_loss(scores, ids, (n,), (len(ids),), blank=0, zero_infinity=False)
        # Damp outliers: a noisy target or a doubtful transcription should not
        # overwhelm the trajectory loss. Compare to the matching genuine line.
        lens = torch.tensor([n], device=xy.device)
        pred = self.style(pen_features(xy, lift, self.tune, 50), lens)
        with torch.no_grad():
            src = original.to(xy.device)
            truth = self.style(pen_features(src[:, :2], (src[:, 2]+1)/2, self.tune, 50), lens)
        return torch.log1p(ctc), 1 - F.cosine_similarity(pred, truth).mean()


def batches(records, batch_size, rng, coverage=False):
    # Reduce the influence of long source rows with many overlapping windows.
    by_origin = Counter(r["origin"] for r in records)
    by_doc = Counter((r["page"] or "app").split("_")[0] for r in records)
    weights = []
    for r in records:
        doc = (r["page"] or "app").split("_")[0]
        special = 1.5 if any(c.isdigit() for c in r["text"]) or len(r["text"]) > 46 else 1.
        weights.append(special / (by_origin[r["origin"]] ** .38 * max(100, by_doc[doc]) ** .13))
    while True:
        # An optional full pass visits each window once before weighted sampling.
        if coverage:
            order = list(range(len(records)))
            rng.shuffle(order)
            order.extend(rng.choices(range(len(records)), weights=weights, k=-len(order) % batch_size))
            coverage = False
        else:
            order = rng.choices(range(len(records)), weights=weights, k=batch_size * 12)
        for offset in range(0, len(order), batch_size * 12):
            pool = order[offset:offset+batch_size * 12]
            pool.sort(key=lambda i: records[i]["n"])
            blocks = [pool[i:i+batch_size] for i in range(0, len(pool), batch_size)]
            rng.shuffle(blocks)
            yield from blocks


def train(args):
    if args.out.exists():
        raise FileExistsError("Choose a new adapter directory")
    tune, model, ref, ref_digest = load_model(args.data, args.seed)
    train_set, val = aligned(tune, model, ref, args.data, args.cache)
    records = json.loads((args.data / "train.json").read_text(encoding="utf-8"))
    if len(records) != len(train_set):
        raise ValueError("Invalid training index")
    params = tune.attach(model.net, args.rank)
    if args.init:
        text = (args.data / "ref.txt").read_text(encoding="utf-8-sig").strip()
        initial = load_adapter(args.data, args.init, tune.BASE_SHA256, text)
        if initial["rank"] != args.rank:
            raise ValueError("Initial adapter must match --rank")
        restore(params, initial["state"])
    args.out.mkdir(parents=True, exist_ok=False)
    scorer = PerceptualLoss(tune, model)
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=.01)
    generator = torch.Generator(device=tune.DEVICE).manual_seed(args.seed)
    rng = random.Random(args.seed)
    stream = batches(records, args.batch, random.Random(args.seed), args.coverage)
    baseline = tune.validation(model, ref, val, args.batch)
    print(f"{tune.DEVICE}, {len(train_set)} train, {len(val)} val, baseline {baseline:.6f}", flush=True)
    stats = dict(train=len(train_set), val=len(val), base_loss=baseline, checkpoints=[],
                 args={k: v.name if isinstance(v, Path) else v for k, v in vars(args).items()})
    if args.init:
        stats["initial_sha256"] = tune.sha(args.init)
    best, history, seen = math.inf, [], set()
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        block = next(stream)
        seen.update(block)
        rows = [train_set[i] for i in block]
        lr_scale = min(1., step / 10) * (.6 + .4 * math.cos(math.pi * (step-1) / args.steps))
        optimizer.param_groups[0]["lr"] = args.lr * lr_scale
        optimizer.zero_grad(set_to_none=True)
        with model.net.register_forward_hook(scorer.capture):
            geom = tune.objective(model, ref, rows, generator, rng.random() < .6, True)
        read, style = scorer.losses(rows, rng)
        loss = geom + args.ctc * read + args.style * style
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), .75, error_if_nonfinite=True)
        optimizer.step()
        history.append([float(v.detach()) for v in (geom, read, style)])
        if step == 1 or step % 25 == 0:
            print(f"{step}/{args.steps}  mean geometry, CTC, style {np.mean(history, 0).round(5)}"
                  f"  {time.monotonic()-start:.1f}s", flush=True)
        if step % args.every == 0 or step == args.steps:
            score = tune.validation(model, ref, val, args.batch)
            if not math.isfinite(score):
                raise RuntimeError("Non-finite validation loss")
            checkpoint = dict(step=step, val_loss=score, distinct=len(seen),
                              train_means=np.mean(history, 0).tolist())
            stats["checkpoints"].append(checkpoint)
            history.clear()
            print(checkpoint, flush=True)
            if score < best:
                best = score
                stats.update(best_step=step, best_loss=score)
                state = {k: v.detach().cpu() for k, v in params.items()}
                torch.save(dict(rank=args.rank, state=state, step=step, base=tune.BASE_SHA256,
                                ref=ref_digest, val_loss=best, base_loss=baseline), args.out / "best.tmp")
                (args.out / "best.tmp").replace(args.out / "best.pt")
            tune.write_json(args.out / "training.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--init", type=Path, help="Start from a compatible LoRA")
    parser.add_argument("--coverage", action="store_true", help="Make a full pass before resampling")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=540)
    parser.add_argument("--every", type=int, default=135)
    parser.add_argument("--lr", type=float, default=.00045)
    parser.add_argument("--ctc", type=float, default=.012)
    parser.add_argument("--style", type=float, default=.035)
    args = parser.parse_args()
    if min(args.steps, args.every, args.rank, args.batch, args.lr) <= 0 or min(args.ctc, args.style) < 0:
        parser.error("Expected positive settings and non-negative auxiliary weights")
    train(args)
