import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from handwritten_gen import weights
from handwritten_gen.adapter import load_adapter, restore
from handwritten_gen.dataset import build
from handwritten_gen.reference import read_reference


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/rank16-v3"


class DistributionTest(unittest.TestCase):
    def test_published_checkpoint_matches_reference_and_base(self):
        manifest = json.loads((MODEL / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["sha256"]), {"ref.npy", "ref.txt", "best.pt"})
        for name, digest in manifest["sha256"].items():
            self.assertEqual(weights.sha(MODEL / name), digest)
        self.assertEqual(weights.REVISION, manifest["site_revision"])
        base = weights.FILES["ckpt_dl/u3ref/fp16/step060000_fp16.pt"][1]
        self.assertEqual(base, manifest["site_sha256"])
        points, text = read_reference(MODEL, 1200)
        self.assertEqual(points.shape, (639, 3))
        ckpt = load_adapter(MODEL, MODEL / "best.pt", base, text)
        self.assertEqual(ckpt["rank"], 16)
        state = ckpt["state"]
        self.assertEqual(len(state), 18)
        self.assertEqual(sum(p.numel() for p in state.values()), manifest["trainable_parameters"])
        self.assertTrue(all(torch.isfinite(p).all() for p in state.values()))

    def test_shape_and_finite_checks_before_restoring_lora(self):
        params = {"test": torch.zeros(2, 3)}
        for corrupt in [torch.ones(1, 3), torch.full((2, 3), float("nan")), 7]:
            with self.assertRaises(ValueError):
                restore(params, {"test": corrupt})
        restore(params, {"test": torch.ones(2, 3)})
        self.assertEqual(params["test"].sum().item(), 6)

    def test_synthetic_dataset_can_be_prepared_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            counts = build(ROOT / "examples/synthetic.jsonl", Path(tmp) / "data")
            self.assertEqual(counts, {"train": 4, "val": 2})

    def test_editable_note(self):
        with zipfile.ZipFile(ROOT / "examples/note.xnote") as z:
            self.assertIsNone(z.testzip())
            doc = json.loads(z.read("manifest.json"))
        items = doc["pages"][0]["items"]
        self.assertTrue(len(items) > 10)
        self.assertTrue(all(i["kind"] == "stroke" and i["tool"] == "pen" for i in items))

    def test_download_verifies_before_install_and_cleans_up(self):
        spec = (4, hashlib.sha256(b"true").hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.pt"
            for bad in (b"nope", b"x", b"too long"):
                with patch.object(weights, "urlopen", return_value=BytesIO(bad)):
                    with self.assertRaises(ValueError):
                        weights.download("sample.pt", spec, path)
                self.assertEqual(list(path.parent.iterdir()), [])
            with patch.object(weights, "urlopen", return_value=BytesIO(b"true")):
                weights.download("sample.pt", spec, path)
            self.assertTrue(weights.verified(path, spec))
