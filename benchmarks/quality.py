"""Compare first-attempt OCR to a full handwritten_gen.write report on the bundled phrases."""
import argparse
import json
from pathlib import Path

import torch

from handwritten_gen._scrawler import site_model
from handwritten_gen.write import load_writer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="readback.json from the 20-step quality run")
    args = parser.parse_args()
    data = Path("models/rank16-v3")
    phrases = Path(__file__).with_name("phrases.txt").read_text(encoding="utf-8-sig").splitlines()
    report = json.loads(args.report.read_bytes())
    rows = report["lines"]
    digest = json.loads((data / "manifest.json").read_bytes())["sha256"]["best.pt"]
    if (len(phrases) != 36 or [row["text"] for row in rows] != phrases
            or report["seed"] != 962805 or report["attempts"] != 6
            or report.get("adapter_sha256") != digest):
        parser.error("Use the bundled phrases, Rank 16 v3, seed 962805 and six attempts")

    torch.set_num_threads(4)
    _, model, ref = load_writer(data, data / "best.pt")
    site_model.SAMPLE_STEPS = 8
    first = []
    for index, phrase in enumerate(phrases):
        sample = model.write(phrase, ref, attempts=3, seed=514908 + index)
        first.append(sample["cer"][0] == 0)
    full = [row["text"] == row["read"] for row in rows]
    print("Group     8 steps (first)    20 steps (selected)")
    for name, start in zip(("Plain", "With ё", "Numbers"), (0, 12, 24)):
        print(f"{name:9} {sum(first[start:start + 12]):2}/12              {sum(full[start:start + 12]):2}/12")
    print(f"Total     {sum(first):2}/36              {sum(full):2}/36")


if __name__ == "__main__":
    main()
