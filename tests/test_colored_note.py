import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from handwritten_gen.colored_note import export_note


def line(**overrides):
    return {
        "text": "Текст",
        "points": [[0, 0, 0], [0.2, 0.6, 0], [0.4, 0, 1], [1, 0, 0]],
        "colors": ["#FFC740", "#58C4FF"],
        **overrides,
    }


class ColoredNoteTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name) / "output"

    def render(self, lines, width=2.5):
        folder = Path(tempfile.mkdtemp(dir=self.folder.parent))
        export_note(folder, lines, width)
        with zipfile.ZipFile(folder / "note.xnote") as z:
            doc = json.loads(z.read("manifest.json"))
        ink = json.loads((folder / "ink.json").read_text("utf-8"))
        svg = ET.parse(folder / "note.svg").getroot()
        self.assertEqual(len(doc["pages"]), len(ink))
        paths = iter(svg.findall(".//{*}path"))
        for page, strokes in zip(doc["pages"], ink, strict=True):
            for item, (color, points) in zip(page["items"], strokes, strict=True):
                self.assertEqual("stroke", item["kind"])
                self.assertEqual("pen", item["tool"])
                self.assertEqual(0, item["smooth_scale"])
                self.assertEqual(width, item["config"]["base_width"])
                self.assertEqual([*bytes.fromhex(color[1:]), 255], item["config"]["rgba"])
                self.assertEqual([[x, y, 1] for x, y in points], item["samples"])
                self.assertEqual(color, next(paths).get("stroke"))
                for x, y in points:
                    self.assertTrue(0 < x < page["width"] and 0 < y < page["height"])
        self.assertIsNone(next(paths, None))
        return doc, ink, svg

    def test_colours_survive_smoothing_and_final_tap(self):
        for width in (1.5, 2.5):
            doc, ink, svg = self.render([line(), line(colors=["#FFFFFF", "#FF5C5C"])], width)
            self.assertEqual(["#FFC740", "#58C4FF", "#FFFFFF", "#FF5C5C"], [c for c, p in ink[0]])
            self.assertGreater(len(ink[0][0][1]), 3)
            # The low loop would cross the bottom of the box at the nominal baseline.
            self.assertEqual([[121.0, 69.4]], ink[0][1][1])
            self.assertEqual([[121.0, 129.4]], ink[0][3][1])
            self.assertEqual([0, 0, 0, 255], doc["style"]["page_color"])
            self.assertEqual("dots", doc["style"]["pattern"])
            self.assertEqual(150, doc["dpi"])
            self.assertAlmostEqual(210, doc["pages"][0]["width"] * 25.4 / 150)
            self.assertAlmostEqual(297, doc["pages"][0]["height"] * 25.4 / 150)
            self.assertEqual("297mm", svg.get("height"))

    def test_centred_title_rule_and_editable_route(self):
        doc, ink, _ = self.render([line(heading=True), line(route=True), line(section=True, gap=True)])
        self.assertEqual(3 + 2 + 8 + 3, len(ink[0]))
        rule, title = ink[0][2], ink[0][0]
        self.assertEqual(title[0], rule[0])
        self.assertAlmostEqual(doc["pages"][0]["width"], rule[1][0][0] + rule[1][-1][0], delta=0.01)
        for color, stroke in ink[0][5:13]:
            self.assertEqual("#FFFFFF", color)
            self.assertTrue(all(212 < y < 368 for x, y in stroke))
        self.assertGreater(ink[0][13][1][0][1], 368 + 20)

    def test_accent_only_changes_colour_of_the_underline(self):
        plain = line(section=True, colors=["#FFFFFF", "#FFFFFF"])
        _, before, _ = self.render([plain])
        _, after, _ = self.render([dict(plain, underline="#FF5C5C")])
        self.assertEqual(before[0][:-1], after[0][:-1])
        self.assertEqual(before[0][-1][1], after[0][-1][1])
        self.assertEqual("#FF5C5C", after[0][-1][0])

    def test_section_stays_with_body_on_second_page(self):
        _, ink, svg = self.render([line()] * 26 + [line(section=True), line()])
        self.assertEqual([52, 5], list(map(len, ink)))
        self.assertEqual("594mm", svg.get("height"))
        self.assertEqual(71.6, ink[1][0][1][0][1])

    def test_long_lines_reach_margin_without_overlap_and_page_holds_27(self):
        long = line(points=[[0, 0, 0], [22, 1, 1]], colors=["#FFFFFF"], fill=True)
        doc, ink, _ = self.render([long] * 28)
        self.assertEqual([27, 1], list(map(len, ink)))
        for page in ink:
            for _, path in page:
                self.assertEqual(65, path[0][0])
                self.assertAlmostEqual(doc["pages"][0]["width"] - 40, path[-1][0], delta=.01)
                self.assertAlmostEqual(path[-1][0] - 65, 22 * (path[-1][1] - path[0][1]), delta=.25)
            for a, b in zip(page, page[1:]):
                self.assertGreater(b[1][0][1] - a[1][-1][1], 2.5)

    def test_section_stays_with_illustrated_line(self):
        _, ink, _ = self.render([line()] * 24 + [line(section=True), line(route=True)])
        self.assertEqual([48, 13], list(map(len, ink)))

    def test_title_and_subtitle_stay_with_first_line(self):
        _, ink, _ = self.render([line()] * 24 + [line(heading=True), line(section=True), line()])
        self.assertEqual([48, 8], list(map(len, ink)))

    def test_nonempty_destination_is_unchanged(self):
        self.folder.mkdir()
        original = self.folder / "note.xnote"
        original.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "empty"):
            export_note(self.folder, [line()])
        self.assertEqual(original.read_bytes(), b"keep")
        self.assertEqual([original], list(self.folder.iterdir()))

    def test_invalid_input_rejected_before_writing(self):
        for data in ([], [line(colors=["#FFC740"])], [line(colors=["red", "#58C4FF"])],
                     [line(underline="red")], [line(points=[])], [line(points=[[float("nan"), 0, 1]])]):
            with self.assertRaises(ValueError):
                export_note(self.folder, data)
        self.assertFalse(self.folder.exists())


if __name__ == "__main__":
    unittest.main()
