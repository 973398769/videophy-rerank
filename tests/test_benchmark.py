import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from videophy.__main__ import ablate_generators, benchmark
from videophy.data import assign_folds, join, load, materialize
from videophy.figure import chart
from videophy.rank import evaluate, logistic_pairs, summarize, top1


def examples():
    return assign_folds(
        [
            dict(
                clip_id=f"{i}_{m}",
                prompt=f"p{i}",
                generator=m,
                sa=sa,
                pc=pc,
                passed=y,
                exact=True,
            )
            for i in range(10)
            for m, sa, pc, y in [
                ("A", 0.9, 0.6, 1),
                ("B", 0.7, 0.8, 0),
                ("C", 0.2, 0.4, 0),
            ]
        ]
    )


class TestInputs(unittest.TestCase):
    def setUp(self):
        self.h = dict(
            video_url="u1", caption="c", source="m", majority_sa="1", majority_pc="0"
        )
        self.a = dict(video_url="u1", caption="c", sa="0.7", pc="0.6")

    def test_join_is_url_based_and_flags_caption_mismatch(self):
        rows, audit = join(
            [self.h], [dict(self.a, caption="different"), dict(self.a, video_url="u2")]
        )
        self.assertEqual(
            (audit["auto_only"], audit["exact"], audit["caption_mismatch"]), (1, 0, 1)
        )
        self.assertEqual(rows[0]["passed"], 0)
        self.assertFalse(rows[0]["exact"])

    def test_reject_duplicates(self):
        with self.assertRaises(ValueError):
            join([self.h], [self.a, self.a])
        with self.assertRaises(ValueError):
            join(
                [self.h, dict(self.h, video_url="u2")],
                [self.a, dict(self.a, video_url="u2")],
            )

    def test_invalid_inputs(self):
        for v in ["nan", "-0.1", "1.1"]:
            with self.assertRaises(ValueError):
                join([self.h], [dict(self.a, pc=v)])

    def test_invalid_cached_file(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "auto.csv").write_text("corrupt")
            with self.assertRaises(ValueError):
                load(d, "auto", True)

    def test_filtered_reads(self):
        with tempfile.TemporaryDirectory() as d:
            x = examples()
            x[-1]["exact"] = False
            lance, parquet, n = materialize(x, d)
            self.assertEqual(lance, parquet)
            self.assertEqual(n, 10)
            self.assertEqual(len(parquet), len(x))


class TestMethods(unittest.TestCase):
    def test_tie_credit(self):
        self.assertEqual(top1(np.array([1.0, 1.0, 0.5]), np.array([0, 1, 1])), 0.5)

    def test_split_guard(self):
        x = examples()
        x[0]["fold"] += 1
        with self.assertRaises(ValueError):
            evaluate(x)

    def test_pair_direction_and_equal_prompt_weight(self):
        a = (np.array([[1.0, 0], [0, 1.0]]), np.array([1, 0]))
        b = (a[0][::-1], a[1])
        beta, _, _ = logistic_pairs([a])
        self.assertGreater(beta[0], 0)
        self.assertLess(beta[1], 0)
        doubled = (np.vstack([b[0], b[0]]), np.tile(b[1], 2))
        np.testing.assert_allclose(logistic_pairs([a, doubled])[0], [0, 0], atol=1e-10)

    def test_oof_invariant(self):
        x = examples()
        original, fit = evaluate(x)
        for r in x:
            if r["fold"] == 0:
                r["passed"] = 1 - r["passed"]
        changed, fit2 = evaluate(x)
        self.assertEqual(fit[0], fit2[0])
        for a, b in zip(original, changed):
            if a["fold"] == 0:
                for k in ("learned", "generator", "joint", "identity", "product"):
                    self.assertAlmostEqual(a[k] + b[k], 1.0)

    def test_input_order_invariance(self):
        x = examples()
        self.assertEqual(evaluate(x), evaluate(x[::-1]))

    def test_paired_bootstrap(self):
        res, _ = evaluate(examples())
        s = summarize(res, draws=50)
        self.assertEqual(
            s["contrasts"]["joint - identity"], dict(mean=0.0, lo=0.0, hi=0.0)
        )
        self.assertAlmostEqual(s["metrics"]["random"]["mean"], 1 / 3)

    def test_omission_preserves_prompts(self):
        rows = examples()
        extra = dict(rows[0], prompt="one-source-only", generator="!solo")
        with self.assertRaisesRegex(ValueError, "remove a prompt"):
            ablate_generators(rows + [extra])

    def test_figure_uses_computed_metrics(self):
        results, _ = evaluate(examples())
        data = summarize(results, draws=50)
        text = "".join(ET.fromstring(chart(data)).itertext())
        self.assertIn("33.33%", text)
        self.assertIn("+0.00 pp", text)

    @unittest.skipUnless(
        "VIDEOPHY_CACHE" in os.environ, "Set VIDEOPHY_CACHE to replay the pinned data"
    )
    def test_release(self):
        with tempfile.TemporaryDirectory() as root:
            s = benchmark(os.environ["VIDEOPHY_CACHE"], Path(root), offline=True)
        self.assertEqual(
            s["switches"], dict(changed=14, helped=2, hurt=3, unchanged_outcome=9)
        )
        self.assertEqual(s["join"]["exact"], 3353)
        self.assertEqual(s["primary"]["prompts"], 344)
        self.assertEqual(s["complete_pools"]["prompts"], 267)
        omitted = s["excluded_generators"]
        self.assertEqual(len(omitted), 10)
        self.assertTrue(all(r["prompts"] == 344 for r in omitted.values()))
        reduced = omitted["CogVideoX-5B"]
        self.assertEqual(reduced["candidates"], 3017)
        self.assertAlmostEqual(reduced["identity"], 51 / 344)
        self.assertAlmostEqual(reduced["joint"], 77 / 344)
        self.assertEqual(reduced["switches"]["changed"], 182)
        for key, total in [
            ("product", 94),
            ("generator", 133),
            ("identity", 133),
            ("joint", 132),
        ]:
            self.assertAlmostEqual(s["primary"]["metrics"][key]["mean"], total / 344)
