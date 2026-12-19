"""LoRA layers, CTC alignment, trajectory objective and validation for the site denoiser."""
import hashlib
import json

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ._scrawler.common import AMP, CKPT_SITE_TEXT, DEVICE
from ._scrawler.site_model import SiteModel, to_strokes
from ._scrawler.text_model import ADVANCE, ALPHA_BAR, MAX_POINTS, NOISE_STEPS, SCALE_X, SCALE_Y, _plan
from .weights import sha, FILES

BASE_SHA256 = FILES["ckpt_dl/u3ref/fp16/step060000_fp16.pt"][1]
FIELDS = ("char", "prev", "next", "phase", "progress", "duration")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class LowRank(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False, device=DEVICE)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=DEVICE)
        nn.init.zeros_(self.up.weight)
        self.gain = 1.0

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.gain


def attach(net, rank):
    # Train downstream of the frozen bidirectional GRU. Keep the text, reference
    # encoders and timing model unchanged, including the base prediction head.
    if type(rank) is not int or not 1 <= rank <= 256:
        raise ValueError("Expected a LoRA rank between 1 and 256")
    net.requires_grad_(False)
    net.gout = LowRank(net.gout, rank)
    for block in net.post:
        block.f1 = LowRank(block.f1, rank)
        block.f2 = LowRank(block.f2, rank)
    return {k: v for k, v in net.named_parameters() if v.requires_grad}


def rescale_durations(values, n):
    # Reserve one point for each letter, then round the cumulative lengths.
    v = np.maximum(0, np.asarray(values, np.float64) - 1)
    if not v.any():
        v += 1
    edge = np.r_[0, np.rint(np.cumsum(v) * (n - len(v)) / v.sum())]
    d = 1 + np.diff(edge).astype(int)
    assert d.sum() == n and min(d) >= 1
    return d


@torch.no_grad()
def align(model, ref, q, text, ids):
    # The frozen CTC recogniser emits sparse character peaks, usually just
    # before the corresponding letter ends. Viterbi-align peaks in reading
    # order, tempering misread and displaced letters with the duration planner.
    n = len(q)
    d = rescale_durations(model._durations(text, ref["semb"]), n)
    if len(text) == 1:
        return d
    feat = np.stack([q[:, 0] * 20, q[:, 1] * 20, q[:, 2], np.cumsum(q[:, 1])], 1)
    scores = model.recognisers["any"](torch.from_numpy(feat[None]).to(DEVICE))[0]
    lp = scores.float().log_softmax(-1)[:, ids].T.cpu().numpy()
    position = np.arange(n)
    expected = d.cumsum() - np.minimum(2, d)
    scale = np.maximum(10, .8 * np.maximum(d, np.median(d)))
    scores = np.maximum(lp, -12) - .5 * ((position[None] - expected[:, None]) / scale[:, None]) ** 2
    prev = scores[0]
    path = []
    for row in scores[1:]:
        best = np.maximum.accumulate(prev)
        where = np.maximum.accumulate(np.where(prev == best, position, 0))
        path.append(where)
        prev = row + np.r_[-np.inf, best[:-1]]
    last = prev.argmax()
    peak = [last]
    for where in path[::-1]:
        last = where[last - 1]
        peak.append(last)
    peak = np.array(peak[::-1])
    confidence = np.exp(lp[np.arange(len(ids)), peak])
    # A CTC blank can last many frames. Moderate the correction and constrain
    # unlikely widths, especially if the recogniser disagrees with the label.
    end = d.cumsum().astype(float)
    end += np.clip(peak + 2 - end, -scale, scale) * (.8 * np.sqrt(confidence))
    end[-1] = n
    for i, c in enumerate(text):
        if c == " " and 0 < i < len(ids) - 1:
            edge = np.clip(peak[i], d[:i].sum() - scale[i], d[:i].sum() + scale[i])
            end[i - 1] = edge
            end[i] = edge + 1
    d2 = np.clip(np.diff(np.r_[0, end]), np.maximum(1, .3 * d), 2.5 * d)
    return rescale_durations(d2, n)


def load_split(data, split, model, ref, seen):
    rows = json.loads((data / (split + ".json")).read_text(encoding="utf-8-sig"))
    result, rejected = [], []
    with np.load(data / (split + ".npz"), allow_pickle=False) as arrays:
        for i, row in enumerate(rows):
            key, text = str(row["id"]), row["text"].strip()
            q = np.asarray(arrays[key], np.float32)
            digest = hashlib.sha256(q.tobytes()).hexdigest()
            if digest in seen:
                reason = "duplicate"
            elif not text or len(text) > 200 or model.clean(text) != text:
                reason = "unsupported text"
            elif q.ndim != 2 or q.shape[1] != 3 or not max(8, len(text)) <= len(q) <= MAX_POINTS:
                reason = "length"
            elif not np.isfinite(q).all() or not np.isin(q[:, 2], [0, 1]).all() or q[-1, 2] != 1:
                reason = "invalid trajectory"
            else:
                reason = None
            if reason:
                rejected.append([key, reason])
                continue
            seen.add(digest)
            ids = [model.stoi[c] for c in text]
            durations = align(model, ref, q, text, ids)
            plan = _plan(ids, durations)
            # Inverse of SiteModel.write's terminal x0 -> pen-point transform.
            p = q.copy()
            p[:, :2] = np.cumsum(q[:, :2], 0)
            p[:, 0] = (p[:, 0] - ADVANCE * np.arange(len(q))) / SCALE_X
            p[:, 1] /= SCALE_Y
            p[:, 2] = 2 * p[:, 2] - 1
            result.append((torch.from_numpy(p), [torch.tensor(v, dtype=torch.long if j < 4 else torch.float32) for j, v in enumerate(plan)]))
            if (i + 1) % 100 == 0:
                print(f"{split} prepared {i + 1}/{len(rows)}", flush=True)
    if not result:
        raise ValueError(f"No usable rows in {split}, rejected {rejected[:8]}")
    print(f"{split}: {len(result)} used, {len(rejected)} skipped", flush=True)
    return result, rejected


def batch(rows):
    x = nn.utils.rnn.pad_sequence([r[0] for r in rows], batch_first=True).to(DEVICE)
    cond = {k: nn.utils.rnn.pad_sequence([r[1][j] for r in rows], batch_first=True).to(DEVICE) for j, k in enumerate(FIELDS)}
    cond["mask"] = (cond["duration"] > 0).float()
    return x, cond


def objective(model, ref, rows, generator, self_condition, train, times=None):
    x, cond = batch(rows)
    B = len(rows)
    mask = cond["mask"]
    if times is None:
        times = torch.randint(NOISE_STEPS, (B,), generator=generator, device=DEVICE)
    a = ALPHA_BAR[times, None, None]
    noise = torch.randn(x.shape, generator=generator, device=DEVICE)
    z = (torch.sqrt(a) * x + torch.sqrt(1 - a) * noise) * mask[..., None]
    if train:
        drop = torch.rand((B, 1), generator=generator, device=DEVICE) < .1
        for k in FIELDS[:3]:
            cond[k] = torch.where(drop, model.null_token, cond[k])
    style = ref["style"].expand(B, -1)
    keys = ref["keys"].expand(B, -1, -1)
    sc = torch.zeros_like(z)
    if self_condition:
        # Distinct autocast contexts so detached cached casts are not reused.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            xy0, p0 = model.net(z, times, cond, style, sc, keys)
            sc = torch.cat([xy0, torch.tanh(p0 / 2)[..., None]], -1) * mask[..., None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
        xy, p = model.net(z, times, cond, style, sc, keys)
    # Robust x0 regression, pen-lift likelihood, and a small tangent loss
    # excluding pen jumps. Normalise per sequence, not per padded mini-batch.
    err = xy.float() - x[..., :2]
    xy_loss = F.smooth_l1_loss(xy.float(), x[..., :2], reduction="none", beta=.25).mean(-1)
    lift = F.binary_cross_entropy_with_logits(p.float(), (x[..., 2] + 1) / 2, reduction="none")
    valid = (x[:, :-1, 2] < 0) * mask[:, 1:]
    tangent = (torch.diff(err, dim=1).abs() * err.new_tensor([SCALE_X, SCALE_Y])).sum(-1)
    denom = mask.sum(1)
    return (((xy_loss + .35 * lift) * mask).sum(1) / denom + 1.25 * (valid * tangent).sum(1) / denom).mean()


@torch.no_grad()
def validation(model, ref, val, bs):
    generator = torch.Generator(device=DEVICE).manual_seed(41013)
    total = 0.
    for t in (12, 38, 63, 86):
        for i in range(0, len(val), bs):
            rows = val[i:i + bs]
            times = torch.full((len(rows),), t, device=DEVICE, dtype=torch.long)
            loss = objective(model, ref, rows, generator, True, False, times)
            total += float(loss) * len(rows)
    return total / (4 * len(val))
