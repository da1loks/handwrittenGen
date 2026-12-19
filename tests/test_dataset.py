import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from handwritten_gen.dataset import build, normalize


class DatasetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.source = self.base / "data.jsonl"
        self.dest = self.base / "prepared"
        self.rows = [
            dict(split="ref", document="r", text="Л", strokes=[[[0, 1], [1, 0], [2, 1]]]),
            dict(split="train", document="t", text="Г", strokes=[[[0, 1], [0, 0], [1, 0]]]),
            dict(split="val", document="v", text="Т", strokes=[[[0, 0], [2, 0]], [[1, 0], [1, 1]]]),
        ]

    def prepare(self):
        self.source.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in self.rows),
                               encoding="utf-8-sig")
        return build(self.source, self.dest)

    def test_reference_only_and_continue_with_identical_reference(self):
        self.source.write_text(json.dumps(self.rows[0]), encoding="utf-8")
        build(self.source, self.dest, reference_only=True)
        self.assertEqual({p.name for p in self.dest.iterdir()}, {"ref.txt", "ref.npy"})
        self.source.write_text("\n".join(map(json.dumps, self.rows[1:])), encoding="utf-8")
        data = self.base / "extended"
        build(self.source, data, reference_dir=self.dest)
        for name in ("ref.npy", "ref.txt"):
            self.assertEqual((self.dest / name).read_bytes(), (data / name).read_bytes())
        with self.assertRaisesRegex(ValueError, "only a single ref"):
            build(self.source, self.base / "invalid", reference_only=True)

    def test_roundtrip(self):
        self.assertEqual(self.prepare(), {"train": 1, "val": 1})
        self.assertEqual((self.dest / "ref.txt").read_text(encoding="utf-8"), "Л")
        ref = np.load(self.dest / "ref.npy", allow_pickle=False)
        self.assertEqual(ref.dtype, np.float32)
        np.testing.assert_array_equal(ref, normalize(self.rows[0]["strokes"]))
        for split, expected in zip(("train", "val"), self.rows[1:]):
            meta, = json.loads((self.dest / f"{split}.json").read_text(encoding="utf-8"))
            with np.load(self.dest / f"{split}.npz", allow_pickle=False) as archive:
                self.assertEqual(archive.files, [meta["id"]])
                array = archive[meta["id"]]
            self.assertEqual(meta["text"], expected["text"])
            self.assertEqual(array.shape, (meta["n"], 3))
            self.assertEqual(array[-1, 2], 1)
            np.testing.assert_array_equal(array, normalize(expected["strokes"]))
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_rejects_bad_strokes_before_allocating_large_grids(self):
        cases = [None, [], [[]], [[[1, "2"]]], [[[0, 0], [1, 0]]],
                 [[[0, 0], [1, 1e-12]]], [[[0, 0], [1, float("inf")]]],
                 [[[0, 0], [1, float("nan")]]], [[[0, 0], [40, 1]]] * 2]
        for strokes in cases:
            with self.subTest(strokes=strokes), self.assertRaises(ValueError):
                normalize(strokes)

    def test_rejects_document_leaks_and_rescaled_handwriting(self):
        val = self.rows[2]
        for bad in (dict(val, document="t"), dict(val, document="r"),
                    dict(val, strokes=[[[2, 9], [2, 7], [4, 7]]])):
            self.rows[2] = bad
            with self.assertRaisesRegex(ValueError, "row 3: (the same document|duplicate handwriting)"):
                self.prepare()
            self.assertFalse(self.dest.exists())

    def test_bad_labels_and_missing_files_report_the_input_row(self):
        for change in (dict(text=""), dict(text="А\nБ"), dict(document=" "), dict(split="test")):
            saved = self.rows[1]
            self.rows[1] = dict(saved, **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "row 2:"):
                self.prepare()
            self.rows[1] = saved
        self.rows[1] = dict(split="train", document="t", text="Г", xnote="missing.xnote",
                            page=1, indices=[0])
        with self.assertRaisesRegex(ValueError, "row 2:"):
            self.prepare()

    def test_requires_exactly_one_reference_and_nonempty_splits(self):
        all_rows = self.rows
        for split in ("ref", "train", "val"):
            self.rows = [row for row in all_rows if row["split"] != split]
            with self.assertRaisesRegex(ValueError, "non-empty"):
                self.prepare()
        self.rows = all_rows + [dict(split="ref", document="r", text="О", strokes=[[[0, 1], [1, 1], [0, 0]]])]
        with self.assertRaisesRegex(ValueError, "only one reference"):
            self.prepare()

    def note(self):
        items = [dict(kind="image"),
                 dict(kind="stroke", tool="pen", samples=[[2, 1, .6], [2, 5, .2]]),
                 dict(kind="stroke", tool="pen", samples=[[2, 0, .1]]),
                 dict(kind="stroke", tool="eraser", samples=[[1, 0], [0, 1]])]
        with zipfile.ZipFile(self.base / "line.xnote", "w") as archive:
            archive.writestr("manifest.json", json.dumps(dict(pages=[dict(items=items)])))
        self.rows[1] = dict(split="train", document="t", text="i", xnote="line.xnote", page=1, indices=[2, 1])

    def test_note_respects_item_order_taps_and_pen_up(self):
        self.note()
        self.prepare()
        with np.load(self.dest / "train.npz", allow_pickle=False) as data:
            array = data[data.files[0]]
        self.assertEqual(array[0].tolist(), [0., 0., 1.])
        self.assertEqual(array[:, 2].sum(), 2)
        np.testing.assert_allclose(array[1], [0., .2, 0.])
        np.testing.assert_allclose(array[:, :2].sum(0), [0., 1.], atol=1e-6)

    def test_note_rejects_traversal_out_of_range_duplicate_and_non_pen_items(self):
        self.note()
        for change in (dict(xnote="../line.xnote"), dict(xnote=str(self.base / "line.xnote")),
                       dict(page=0), dict(page=2), dict(page=True), dict(indices=[]),
                       dict(indices=[-1]), dict(indices=[False]), dict(indices=[1, 1]),
                       dict(indices=[4]), dict(indices=[0]), dict(indices=[3]), dict(strokes=[])):
            self.note()
            self.rows[1].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "row 2:"):
                self.prepare()
            self.assertFalse(self.dest.exists())

    def test_note_is_held_out_even_if_document_name_changes(self):
        self.note()
        self.rows[2] = dict(self.rows[1], document="v", split="val", indices=[1])
        with self.assertRaisesRegex(ValueError, "same note"):
            self.prepare()
