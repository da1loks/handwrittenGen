"""Export a site model with a fixed writer to ONNX and verify both graphs on CPU."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
import torch.nn.functional as F


STEPS = 8
GAIN = 0.65
FIELDS = ("char", "prev", "next", "phase", "progress", "duration")


def split_heads(x, attention):
    return x.reshape(x.shape[0], -1, attention.num_heads, attention.head_dim).transpose(1, 2)


def attend(q, kt, v, attention):
    scores = (q * (attention.head_dim ** -0.5)) @ kt
    result = (scores.softmax(-1) @ v).transpose(1, 2)
    return attention.out_proj(result.reshape(q.shape[0], -1, attention.embed_dim))


class Planner(nn.Module):
    """Unpadded BOS + characters + EOS to per-character point counts."""

    def __init__(self, model, ref):
        super().__init__()
        self.net = model.planner
        self.register_buffer("style", self.net.sty(ref["semb"].float())[:, None])
        self.spread = ref["spread"]

    def forward(self, tokens):
        net = self.net
        h = net.emb(tokens) + net.pos(torch.arange(tokens.size(1)))[None] + self.style
        # Explicit unmasked self-attention keeps the sequence dimension dynamic
        # in ONNX and avoids the fused PyTorch-only Transformer fast path.
        for layer in net.enc.layers:
            att = layer.self_attn
            qkv = F.linear(layer.norm1(h), att.in_proj_weight, att.in_proj_bias)
            q, k, v = (split_heads(value, att) for value in qkv.chunk(3, -1))
            h = h + attend(q, k.transpose(-1, -2), v, att)
            h = h + layer.linear2(layer.activation(layer.linear1(layer.norm2(h))))
        logits = net.out(h)[:, 1:-1, 0]
        counts = (logits.exp() - 1).clamp(min=1).round()
        return (counts * self.spread).round().clamp(min=1).long()


class Step(nn.Module):
    """One guided diffusion step. The app can cancel between successive calls."""

    def __init__(self, model, ref, text):
        super().__init__()
        net = self.net = model.net
        self.null_token = model.null_token
        self.guidance = text.GUIDANCE
        times = torch.linspace(text.NOISE_STEPS - 1, 0, STEPS).round().long()
        alpha = text.ALPHA_BAR[times]
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_next", torch.cat([alpha[1:], torch.ones(1)]))
        style = ref["style"]
        self.register_buffer("style", net.sin(style)[:, None])
        self.register_buffer("gates", F.silu(net.tm(text.time_embedding(times)) + net.sp(style)))
        # The reference never changes on the tablet. Project its keys and values
        # once and let ONNX broadcast them to both guidance branches.
        for i, att in enumerate(net.xatt):
            _, bk, bv = att.in_proj_bias.chunk(3)
            k = split_heads(F.linear(ref["keys"], att.k_proj_weight, bk), att)
            v = split_heads(F.linear(ref["keys"], att.v_proj_weight, bv), att)
            self.register_buffer(f"key{i}", k.transpose(-1, -2).contiguous())
            self.register_buffer(f"value{i}", v.contiguous())

    def cross_attention(self, i, x):
        att = self.net.xatt[i]
        normalized = self.net.xln[i](x)
        query = F.linear(normalized, att.q_proj_weight, att.in_proj_bias[:att.embed_dim])
        q = split_heads(query, att)
        return x + attend(q, getattr(self, f"key{i}"), getattr(self, f"value{i}"), att)

    def forward(self, z, sc, step, char, prev, next_char, phase, progress, duration):
        net = self.net
        pos = torch.arange(z.size(1), dtype=torch.float32, device=z.device)[None, :, None] / 600.0
        p = progress[..., None]
        angle = 2 * np.pi * p
        features = torch.cat([z, sc, p, angle.sin(), angle.cos(), duration.log1p()[..., None] / 3, pos], -1)
        dropped = torch.full_like(char, self.null_token)
        x = net.inp(features) + net.ec(torch.cat([char, dropped]))
        x = x + net.ep(torch.cat([prev, dropped])) + net.en(torch.cat([next_char, dropped]))
        x = x + net.eph(phase) + self.style
        g = self.gates.index_select(0, step)
        for block in net.pre:
            x = block(x, 1.0, g)
        # Both branches span the same length so no padding or packing is needed.
        y, _ = net.gru(net.gfilm(net.gln(x), g))
        x = self.cross_attention(0, x + net.gout(y))
        for block in net.post:
            x = block(x, 1.0, g)
        out = net.head(net.oln(self.cross_attention(1, x)))
        v = out[1:] + self.guidance * (out[:1] - out[1:])
        x0 = torch.cat([v[..., :2], torch.tanh(v[..., 2:] * 0.5)], -1)
        a = self.alpha.index_select(0, step)
        b = self.alpha_next.index_select(0, step)
        residual = (z - a.sqrt() * x0) / (1 - a).sqrt()
        return b.sqrt() * x0 + (1 - b).sqrt() * residual, x0


def export(module, path, inputs, outputs, axes):
    torch.onnx.export(
        module.eval(), tuple(inputs.values()), str(path), dynamo=False, opset_version=17,
        input_names=list(inputs), output_names=outputs, dynamic_axes=axes,
    )
    onnx.checker.check_model(str(path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    print(path.name, path.stat().st_size, [(t.name, t.shape) for t in session.get_inputs()])
    return session


def tokens_for(model, line):
    return torch.tensor([[1, *[model.stoi[c] for c in line], 2]], dtype=torch.long)


def step_inputs(text, ids, durations):
    n = sum(durations)
    if not 0 < n <= text.MAX_POINTS:
        raise ValueError(f"Unexpected number of pen points: {n}")
    noise = torch.randn(1, n, 3, generator=torch.Generator().manual_seed(44))
    inputs = dict(z=noise, sc=torch.zeros_like(noise), step=torch.tensor([0]))
    for name, values in zip(FIELDS, text._plan(ids, durations)):
        dtype = torch.float32 if name in ("progress", "duration") else torch.long
        inputs[name] = torch.tensor([values], dtype=dtype)
    return inputs


@torch.no_grad()
def fixed_writer(root, adapter):
    """Build the same CPU model for export and the single-line benchmarks."""
    os.environ["SCRAWLER_DEVICE"] = "cpu"
    from ._scrawler import text_model as text
    from . import tune
    from .adapter import apply_adapter, load_adapter
    from .reference import read_reference

    torch.set_num_threads(4)
    model = tune.SiteModel("site")
    points, label = read_reference(root, tune.MAX_POINTS)
    if model.clean(label) != label:
        raise ValueError("Unsupported characters in ref.txt")
    ckpt = load_adapter(root, adapter, tune.BASE_SHA256, label)
    apply_adapter(model, ckpt, GAIN)
    for module in list(model.net.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, tune.LowRank):
                child.base.weight.add_(child.up.weight @ child.down.weight, alpha=GAIN)
                setattr(module, name, child.base)
    return model, model.reference(points, label), text


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    if out.exists():
        parser.error("Use a new output directory")
    model, ref, text = fixed_writer(args.data, args.adapter)
    out.mkdir(parents=True, exist_ok=False)
    tokens = tokens_for(model, "Текст")
    planner = export(Planner(model, ref), out / "planner.onnx", {"tokens": tokens},
                     ["durations"], {"tokens": {1: "tokens_count"}, "durations": {1: "chars"}})
    inputs = step_inputs(text, tokens[0, 1:-1].tolist(), [10] * (tokens.shape[1] - 2))
    outputs = ["next_z", "next_sc"]
    step = Step(model, ref, text)
    session = export(step, out / "step.onnx", inputs, outputs,
                     {name: {1: "points"} for name in [*inputs, *outputs] if name != "step"})

    # Run different lengths from the trace, checking both the original planner
    # and the full eight-step trajectory before marking the files ready.
    for line in ("Я", "Сегодня изучаем движение тела."):
        ids = tokens_for(model, line)
        d = planner.run(None, {"tokens": ids.numpy()})[0][0].tolist()
        expected = [max(1, round(v * ref["spread"])) for v in model._durations(line, ref["semb"])]
        np.testing.assert_array_equal(d, expected)
        inputs = step_inputs(text, ids[0, 1:-1].tolist(), d)
        feed = {name: v.numpy() for name, v in inputs.items()}
        for i in range(STEPS):
            inputs["step"].fill_(i)
            inputs["z"], inputs["sc"] = step(*inputs.values())
            feed["z"], feed["sc"] = session.run(None, feed)
        np.testing.assert_allclose(feed["sc"], inputs["sc"].numpy(), atol=1e-3, rtol=1e-3)
        print(f"CPU check passed for {len(line)} characters and {sum(d)} pen points")

    meta = dict(version=1, stoi={s: i for s, i in model.stoi.items() if len(s) == 1},
                bos=1, eos=2, phases=text.PHASES, maxTokens=model.planner.MAX_TOKENS,
                maxPoints=text.MAX_POINTS, steps=STEPS, advance=text.ADVANCE,
                scaleX=text.SCALE_X, scaleY=text.SCALE_Y)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
