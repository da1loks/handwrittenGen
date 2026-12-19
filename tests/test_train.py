from collections import Counter
from pathlib import Path
import random
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from handwritten_gen.train import pen_features, PerceptualLoss, batches
from handwritten_gen.compare import summarise, review_indices, category, comparison_models


class SamplerTest(unittest.TestCase):
    def test_sampler_reproducible(self):
        records = [dict(origin=f"r{i//3}", page="00_01", text=str(i), n=i+50) for i in range(90)]
        first, second = [batches(records, 8, random.Random(12)) for _ in range(2)]
        for _ in range(20):
            block = next(first)
            self.assertEqual(block, next(second))
            self.assertEqual(8, len(block))

    def test_full_pass_covers_even_the_last_partial_batch(self):
        records = [dict(origin=f"r{i//3}", page="00_01", text=str(i), n=i+50) for i in range(119)]
        batches_iter = batches(records, 8, random.Random(12), coverage=True)
        used = [i for _ in range(15) for i in next(batches_iter)]
        self.assertEqual(set(used), set(range(119)))
        self.assertEqual(len(used), 120)


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(4, 5, batch_first=True)
        self.rnn = self.gru

    def forward(self, x, lengths=None):
        output = self.gru(x)[0]
        return output if lengths is None else output.mean(dim=1)


class TrainingTest(unittest.TestCase):
    tune = SimpleNamespace(SCALE_X=.6, SCALE_Y=.25, ADVANCE=.017)

    def test_compare_two_explicit_adapters(self):
        args = SimpleNamespace(root=Path("data"), adapter=Path("new.pt"), other=None,
                               control=Path("previous.pt"), skip_base=True)
        self.assertEqual(comparison_models(args), {"current": args.control, "candidate": args.adapter})
        args.skip_base, args.other = False, Path("other.pt")
        self.assertEqual(comparison_models(args), {
            "current": args.control, "candidate": args.adapter,
            "other": args.other, "base": None,
        })

    def test_restore_deltas_and_style_center(self):
        xy = torch.tensor([[0., 0.], [.05, .2], [.1, .6]])
        up = torch.tensor([0., 1., 1.])
        ctc = pen_features(xy, up, self.tune, 20)[0]
        torch.testing.assert_close(ctc, torch.tensor([[0., 0., 0., 0.], [.94, 1., 1., .05], [.94, 2., 1., .15]]))
        style = pen_features(xy, up, self.tune, 50)
        self.assertAlmostEqual(float(style[0, :, -1].median()), 0.)

    def test_auxiliary_gradients_reach_ink_but_not_scorers(self):
        torch.manual_seed(4)
        mock = SimpleNamespace(null_token=5, recognisers={"any": ToyEncoder()}, style_net=ToyEncoder())
        scorer = PerceptualLoss(self.tune, mock)
        xy = torch.randn(1, 9, 2, requires_grad=True)
        lift = torch.randn(1, 9, requires_grad=True)
        plan = [torch.tensor([1]*4 + [1]*4), None, None, None, torch.tensor([0., .2, .5, .8]*2)]
        scorer.last = (torch.tensor([40]), {"char": plan[0][None]}, (xy, lift))
        losses = scorer.losses([(torch.randn(8, 3), plan)], random.Random(1))
        for loss in losses:
            for grad in torch.autograd.grad(loss, (xy, lift), retain_graph=True):
                self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
                self.assertEqual(0, grad[:, 8].abs().sum())
        for module in (scorer.style, scorer.ocr):
            self.assertTrue(all(not p.requires_grad for p in module.parameters()))

    def test_exact_and_numeric_checks_are_separate(self):
        rows = [dict(text="12 м", reads=["12м", "12 м", "13 м"], writer_cos=[.4, .5, .6], edits=[1, 0, 1])]
        stats = summarise(rows)
        self.assertEqual((stats["first"], stats["any_exact"], stats["exact"]), (0, 1, 1))
        self.assertEqual((stats["digits_exact"], stats["digits_total"]), (2, 3))
        self.assertAlmostEqual(stats["cer"], 2/12)

    def test_review_selection_balanced_and_fixed(self):
        phrases = (["А"] * 9 + ["Б"*52] * 9 + ["45"] * 9)
        chosen = review_indices(phrases, 10)
        self.assertEqual(chosen, review_indices(phrases, 10))
        self.assertEqual(len(set(chosen)), 15)
        self.assertEqual(Counter(category(phrases[i]) for i in chosen), {"numbers": 5, "short": 5, "long": 5})
