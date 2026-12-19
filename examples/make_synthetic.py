"""Rebuild the tiny synthetic JSONL used for the training walkthrough."""
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import torch

from handwritten_gen import tune
from handwritten_gen.weights import sha

URL = ("https://raw.githubusercontent.com/Levos06/Scrawler-open/"
       "ed97ff135c8aee81236265cba5a3ec783ee60fab/examples/ref_hwr200.npy")
DIGEST = "ca7fb9773234c253c8e87230d607fb8d8e32a1046dd367cb2d4dde116fcb826d"
TEXTS = [
    ("ref", "Сравним две стороны треугольника."),
    ("train", "Запишем ответ."),
    ("train", "Осень наступила."),
    ("train", "Через пять минут."),
    ("train", "Угол равен нулю."),
    ("val", "Точки лежат на прямой."),
    ("val", "Обозначим центр круга."),
]


def main():
    torch.set_num_threads(4)
    torch.manual_seed(321)
    model = tune.SiteModel("site")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ref.npy"
        with urlopen(URL, timeout=30) as f:
            path.write_bytes(f.read(13197))
        if sha(path) != DIGEST:
            raise ValueError("Unexpected upstream reference")
        ref = model.reference(np.load(path, allow_pickle=False), "")
    records = []
    for i, (split, text) in enumerate(TEXTS):
        for trial in range(5):
            out = model.write(text, ref, attempts=4, seed=75300 + 10 * i + trial)
            q = out["lines"][out["pick"]]
            if model.read(q) == text:
                break
        else:
            raise ValueError(f"No exact readback for {text}")
        strokes = [s.astype(float).round(5).tolist() for s in tune.to_strokes(q)]
        records.append(json.dumps(dict(split=split, document=f"demo-{split}", text=text,
                                       strokes=strokes), ensure_ascii=False, separators=(",", ":")))
    with Path("examples/synthetic.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(records) + "\n")


if __name__ == "__main__":
    main()
