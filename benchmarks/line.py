"""Time the eight-step writer on CUDA or prepare its inputs for Android."""

import argparse
import json
from pathlib import Path
import statistics
import struct
import time

import numpy as np
import torch

from handwritten_gen.export_mobile import (
    STEPS, Planner, Step, fixed_writer, step_inputs, tokens_for,
)


def write_fixture(path, inputs):
    """Match the little-endian arrays read by android_step.cpp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<i", inputs["z"].size(1)))
        for key in ("z", "sc", "progress", "duration"):
            stream.write(inputs[key].numpy().astype("<f4", copy=False).tobytes())
        for key in ("char", "prev", "next", "phase"):
            stream.write(inputs[key].numpy().astype("<i8", copy=False).tobytes())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("models/rank16-v3"))
    parser.add_argument("--line", default="Сегодня изучаем движение тела.")
    parser.add_argument("--fixture", type=Path, help="Prepare Android inputs only, no GPU required")
    parser.add_argument("--compare", type=Path, help="Check CUDA output against Android result.bin")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0 or (args.compare and args.fixture):
        parser.error("Use positive runs, non-negative warmup and at most one file option")

    model, ref, text = fixed_writer(args.data, args.data / "best.pt")
    tokens = tokens_for(model, args.line)
    durations = Planner(model, ref).eval()(tokens)[0].tolist()
    inputs = step_inputs(text, tokens[0, 1:-1].tolist(), durations)
    print(f"characters={len(args.line)} points={sum(durations)} steps={STEPS}")
    if args.fixture:
        write_fixture(args.fixture, inputs)
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for timing. Use --fixture for Android inputs.")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    step_model = Step(model, ref, text).eval().to("cuda")
    z0, sc0, step, *plan = (value.to("cuda") for value in inputs.values())
    timings = []
    for run in range(args.warmup + args.runs):
        z, sc = z0, sc0
        torch.cuda.synchronize()
        started = time.perf_counter()
        for index in range(STEPS):
            step.fill_(index)
            z, sc = step_model(z, sc, step, *plan)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        if not torch.isfinite(sc).all():
            raise ValueError("Non-finite model output")
        if run >= args.warmup:
            timings.append(elapsed)

    print(json.dumps(dict(device=torch.cuda.get_device_name(0), torch=torch.__version__,
                          runs_ms=[round(value, 2) for value in timings],
                          median_ms=round(statistics.median(timings), 2),
                          mean_ms=round(statistics.mean(timings), 2))))
    if args.compare:
        android = np.fromfile(args.compare, dtype="<f4")
        cuda = sc.cpu().numpy().ravel()
        np.testing.assert_allclose(android, cuda, atol=1e-3, rtol=1e-3)
        print(f"Matched {cuda.size} values. Maximum absolute difference {np.max(abs(android - cuda)):.7f}")


if __name__ == "__main__":
    main()
