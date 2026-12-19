import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from handwritten_gen.ink_roles import PALETTE
from handwritten_gen.write import (
    generate_line, line_budget, load_adapter, plan_note, select_ink, space_words,
    stable_durations, write,
)


class NotePlanningTest(unittest.TestCase):
    def test_dash_variants_use_ascii_hyphens(self):
        rows = plan_note("\u2013 Первый пункт\n\u2014 Второй пункт\nЧисла 2\u20135")
        self.assertEqual([row["text"] for row in rows], ["- Первый пункт", "- Второй пункт", "Числа 2-5"])

    def test_manual_colours_stop_at_a_newline(self):
        rows = plan_note("# Глава\n[пример] Вычислим.\nДальше.\n[важно] Проверь ответ.\n\n"
                         "[формула] x\n[определение] Понятие\n[текст] Итог.")
        self.assertEqual([0, 2, 0, 3, 1, 1, 0], [r["role"] for r in rows])
        self.assertTrue(all("[" not in row["text"] for row in rows))
        self.assertTrue(rows[4]["gap"])

    def test_unsupported_text_is_not_silently_removed(self):
        with self.assertRaisesRegex(ValueError, "♥"):
            plan_note("АБ♥", alphabet=set("АБ"))
        with self.assertRaises(ValueError):
            plan_note(" \n ")
        with self.assertRaises(ValueError):
            plan_note("Пример", color_mode="unknown")

    def test_minimal_only_colours_rules_under_standalone_labels(self):
        source = ("# Тема\nОпределение\nСкорость \u2014 это отношение пути ко времени.\n"
                  "## Формула\nv = s / t\nПример:\nВозьмём два числа.\n"
                  "Важно!\nВажно! Не путай единицы.\n\n## Итоги\nРезультат.")
        rows = plan_note(source)
        self.assertTrue(all(r["role"] == 0 for r in rows))
        self.assertEqual({"Определение": PALETTE[1], "Формула": PALETTE[1],
                          "Пример:": PALETTE[2], "Важно!": PALETTE[3]},
                         {r["text"]: r["underline"] for r in rows if "underline" in r})

    def test_white_disables_even_manual_accents_preserving_wrap_and_structure(self):
        source = "Пример\n[важно] Проверь ответ.\n## [текст] Важно\nПроверка.\n\nФормула\ns = vt"
        minimal = plan_note(source, route=True)
        white = plan_note(source, route=True, color_mode="white")
        self.assertEqual(3, minimal[1]["role"])
        self.assertNotIn("underline", minimal[2])
        self.assertTrue(all(r["role"] == 0 and "underline" not in r for r in white))
        for key in ("text", "route", "section", "heading", "gap", "fill"):
            self.assertEqual([r[key] for r in minimal], [r[key] for r in white])

    def test_wrap_keeps_text_and_formula_together(self):
        value = "Для определения скорости используем выражение v = s / t + 5 и подставим значения."
        rows = plan_note("Пример\n" + value, measure=lambda s: len(s) * 22)[1:]
        self.assertEqual(value, " ".join(row["text"] for row in rows))
        self.assertTrue(rows[1]["text"].startswith("v = s / t + 5"))

    def test_soft_wrap_reflows_prose_and_preserves_structural_breaks(self):
        text = "# Тема\nСначала текст.\nВажно! Проверь ответ.\n\nИтог."
        rows = plan_note(text, route=True)
        self.assertEqual(["Тема", "Сначала текст. Важно! Проверь ответ.", "Итог."],
                         [r["text"] for r in rows])
        self.assertTrue(rows[1]["route"])
        self.assertTrue(rows[-1]["gap"])
        self.assertEqual(4, len(plan_note(text, keep_lines=True)))

    def test_uses_measured_width_and_keeps_structural_breaks(self):
        text = "Вот формула v = s / t\nЗдесь s означает путь.\n- Первый\n- Второй\n1. Третий\nx = y\nОтвет."
        self.assertEqual(text.splitlines(), [r["text"] for r in plan_note(text)])
        source = "Широкая строка. " * 5
        wide = plan_note(source, measure=lambda s: len(s) * 28)
        narrow = plan_note(source, measure=lambda s: len(s) * 14)
        self.assertEqual(1, len(narrow))
        self.assertGreater(len(wide), 1)
        self.assertTrue(wide[0]["fill"])
        self.assertFalse(wide[-1]["fill"])
        self.assertEqual(source.strip(), " ".join(r["text"] for r in wide))

    def test_first_list_item_equation_and_prose_are_not_headings(self):
        for value in ("1. Первый пункт\n2. Второй пункт", "v = s / t\nЗдесь s - путь."):
            rows = plan_note(value)
            self.assertFalse(rows[0]["section"])
            self.assertEqual(value.splitlines(), [row["text"] for row in rows])
        rows = plan_note("Для расчёта используем\nвыражение скорости.")
        self.assertEqual(["Для расчёта используем выражение скорости."], [row["text"] for row in rows])

    def test_long_duration_plans_preserve_characters(self):
        def predict(s):
            return [ord(c) if c != " " else 1 for c in s]
        for value in ("слово " * 10, "а" * 75, "короткая строка"):
            self.assertEqual(predict(value), stable_durations(value, predict))

    def test_timing_is_adjusted_only_for_slight_overflow(self):
        self.assertEqual((1140, 1.), line_budget([19]*60, 1., 1200))
        count, spread = line_budget([18]*72, 1., 1200)
        self.assertEqual(count, 1296)
        self.assertLessEqual(round(18 * spread)*72, 1200)
        self.assertGreater(spread, .88)
        self.assertEqual((float("inf"), 1.), line_budget([20]*75, 1., 1200))

    def test_retry_for_letters_but_not_for_math_spacing(self):
        writer = Mock()
        row = dict(text="Путь \u2014 это s = vt", heading=False, section=False, fill=False)
        writer.write.return_value = dict(text=row["text"], lines=[np.array([[0.,0,0],[1,.6,1]])],
                                        cos=np.array([.92]), cer=np.array([.1]), durations=[2])
        writer.read.side_effect = ["Путь - ето s = vt", "Путь - это $s=vt$", row["text"]]
        _, _, read, seed, retried = generate_line(writer, row, {}, 2, 44)
        self.assertTrue(retried)
        self.assertEqual("Путь - это $s=vt$", read)
        self.assertNotEqual(44, seed)
        self.assertFalse(generate_line(writer, row, {}, 2, 44)[-1])
        self.assertEqual(3, writer.write.call_count)

    def test_spacing_only_moves_whole_strokes(self):
        ink = np.array([[0., 0, 0], [7, 0, 1], [7.4, 0, 0], [15, 0, 1]])
        original = ink.copy()
        space_words(ink, "я я", [2, 1, 1])
        np.testing.assert_equal(ink[:2], original[:2])
        np.testing.assert_allclose(ink[2:, 0], original[2:, 0] + .16)
        np.testing.assert_equal(ink[:, 1:], original[:, 1:])
        original[1, 2] = 0
        untouched = original.copy()
        space_words(original, "я я", [2, 1, 1])
        np.testing.assert_equal(original, untouched)

    def test_extra_width_never_beats_lower_error_rate(self):
        result = dict(lines=[np.array([[0.,0,0],[width,.6,1]]) for width in (10,18,19)],
                      cos=np.array([.92,.91,.94]), cer=np.array([0.,0.,.1]))
        self.assertEqual(1, select_ink(result, True))
        self.assertEqual(0, select_ink(result, False))

    def test_unspaced_word_is_not_truncated(self):
        word = "а" * 123
        rows = plan_note("[важно] " + word)
        self.assertEqual(word, "".join(row["text"] for row in rows))
        self.assertTrue(all(row["role"] == 3 for row in rows))


class WriterTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dest = self.root / "output"

    def test_adapter_requires_matching_reference_and_base(self):
        (self.root / "ref.npy").write_bytes(b"ink")
        text = "Опорная строка"
        digest = hashlib.sha256(b"ink" + text.encode()).hexdigest()
        path = self.root / "chosen.pt"
        torch.save(dict(base="base", ref=digest, rank=16, state={}), path)
        self.assertEqual(16, load_adapter(self.root, path, "base", text)["rank"])
        with self.assertRaisesRegex(ValueError, "reference"):
            load_adapter(self.root, path, "base", text + "!")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            load_adapter(self.root, path, "other", text)

    @patch("handwritten_gen.write.load_writer")
    def test_nonempty_destination_is_refused_before_model_loading(self, load):
        self.dest.mkdir()
        (self.dest / "keep").touch()
        with self.assertRaisesRegex(ValueError, "empty"):
            write(self.root, "Текст", self.dest, 2.5, 1, 44, False)
        load.assert_not_called()

    @patch("handwritten_gen.write.load_writer")
    def test_end_to_end_export_with_a_mock_denoiser(self, load):
        fake = Mock()
        fake.stoi = {c: i for i, c in enumerate("АБВ")}
        fake._durations.side_effect = lambda text, ref: [5] * len(text)
        q = np.array([[0., 0., 0.], [1., 1., 1.], [.5, 0., 1.]])
        fake.write.side_effect = lambda source, *a, **k: dict(
            text=source, lines=[q], pick=0, cos=np.array([.92]), cer=np.array([0.]), durations=[3])
        fake.read.side_effect = ["А", "БВ"]
        tune = SimpleNamespace(ADVANCE=.02, MAX_POINTS=100, BASE_SHA256="demo")
        load.return_value = (tune, fake, dict(semb=None, spread=1.))
        write(self.root, "# А\n[важно] БВ", self.dest, 1.5, 1, 44, False)
        load.assert_called_once_with(self.root, None)
        self.assertEqual({"note.xnote", "note.svg", "ink.json", "readback.json"},
                         {file.name for file in self.dest.iterdir()})
        report = json.loads((self.dest / "readback.json").read_text(encoding="utf-8"))
        self.assertNotIn("adapter_sha256", report)
        self.assertEqual(["А", "БВ"], [r["read"] for r in report["lines"]])
        self.assertEqual({PALETTE[3]: 2}, report["lines"][1]["palette"])


if __name__ == "__main__":
    unittest.main()
