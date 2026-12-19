"""Checks shared by training, inference, evaluation and ONNX export."""

import torch

from .reference import reference_hash


def load_adapter(root, adapter, base, ref_text):
    """Match the reference and the exact base model used during training."""
    ckpt = torch.load(adapter, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("base") != base:
        raise ValueError("Adapter and checkpoint do not match")
    digest = reference_hash(root, ref_text)
    if ckpt.get("ref") != digest:
        raise ValueError("Adapter was trained with a different reference line")
    if "rank" not in ckpt or not isinstance(ckpt.get("state"), dict):
        raise ValueError("Invalid LoRA checkpoint")
    return ckpt


@torch.no_grad()
def restore(params, state):
    if params.keys() != state.keys():
        raise ValueError("Missing or unexpected adapter layers")
    for key, param in params.items():
        value = state[key]
        if (not isinstance(value, torch.Tensor) or param.shape != value.shape
                or not value.is_floating_point() or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid adapter tensor {key}")
        param.copy_(value)


def apply_adapter(model, ckpt, gain=.65):
    from . import tune
    params = tune.attach(model.net, ckpt["rank"])
    restore(params, ckpt["state"])
    for layer in model.net.modules():
        if isinstance(layer, tune.LowRank):
            layer.gain = gain
    model.net.eval()
