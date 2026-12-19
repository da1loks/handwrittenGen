import base64
import json
import re
import unittest

from handwritten_gen.blind_review import render


def example(count=7):
    return {
        "models": ["Контрольная версия", "Обученная версия"],
        "rows": [
            {"text": f"Текст {i}", "variants": [
                [[[-2.5, 0.1], [1.5, 1.1]], [[-2.5, -0.5]]],
                [[[0, 0], [1, 0.2]]],
            ]}
            for i in range(count)
        ],
    }


def unpack(page):
    payload = json.loads(page.split('id="data">', 1)[1].split("</script>", 1)[0])
    return payload["rows"], json.loads(base64.b64decode(payload["key"]))


class BlindReviewTest(unittest.TestCase):
    def test_blind_balanced_reproducible_assignment_and_key(self):
        for n in (1, 7, 30):
            data = example(n)
            page = render(data)
            self.assertEqual(page, render(data, seed=20261219))
            for name in data["models"]:
                self.assertNotIn(name, page)
            rows, key = unpack(page)
            self.assertEqual(key["models"], data["models"])
            self.assertEqual(len(rows), n)
            self.assertLessEqual(abs(key["order"].count(0) - key["order"].count(1)), 1)
            for i, first in enumerate(key["order"]):
                row = rows[i]
                self.assertEqual(row["text"], data["rows"][i]["text"])
                self.assertEqual(row["drawings"][first]["path"], "M0 600 4000 1600M0 0h1")
                self.assertEqual(row["drawings"][1-first]["path"], "M0 0 1000 200")
                for draw in row["drawings"]:
                    self.assertEqual(draw["box"].split()[2:], ["4240", "1840"])

    def test_text_cannot_break_out_of_json(self):
        data = example(1)
        data["rows"][0]["text"] = '</script><img src="bad">" & ÷'
        data["models"][0] = "</script>@@DATA@@"
        page = render(data)
        self.assertNotIn("<img", page)
        rows, key = unpack(page)
        self.assertEqual(rows[0]["text"], data["rows"][0]["text"])
        self.assertEqual(key["models"], data["models"])

    def test_saved_votes_are_bound_to_this_review(self):
        def storage_id(page):
            return re.search(r"handwrittenGen-review-([0-9a-f]+)", page).group(1)

        data = example(30)
        initial = storage_id(render(data))
        self.assertNotEqual(initial, storage_id(render(data, seed=2)))
        data["rows"][0]["variants"][0][0][0][0] = 9
        self.assertNotEqual(initial, storage_id(render(data)))

    def test_rejects_ambiguous_pairs_and_invalid_ink(self):
        for invalid in ([], [[]], [[[1, 2, 3]]], [[[0, float("nan")]]], [[["x", 1]]]):
            data = example(1)
            data["rows"][0]["variants"][1] = invalid
            with self.assertRaises(ValueError):
                render(data)
        for data in (example(0), dict(example(), models=["а", "а"]),
                     dict(example(), rows=[{"text": "а", "variants": []}])):
            with self.assertRaises(ValueError):
                render(data)


if __name__ == "__main__":
    unittest.main()
