import json
import tempfile
import unittest
from pathlib import Path

from page_macro import export, summarize


def row(page, gt, pred, tp):
    return dict(page=page, group="simple", counts=dict(
        gt=gt, pred=pred, tp=tp, tp75=tp, sum_iou=tp))


class PageMacroTest(unittest.TestCase):
    def test_equal_weights(self):
        stats, _ = summarize([row("a", 100, 100, 90), row("b", 10, 10, 5)])
        self.assertAlmostEqual(stats[0]["f1_50"], .7)
        self.assertEqual(stats[1]["group"], "simple")

    def test_undefined(self):
        stats, _ = summarize([row("a", 0, 0, 0), row("b", 2, 0, 0), row("c", 0, 1, 0)])
        self.assertEqual(stats[0]["n_f1_75"], 2)
        self.assertEqual(stats[0]["f1_75"], 0)
        self.assertEqual(stats[0]["n_precision_50"], 1)
        self.assertIsNone(stats[0]["mean_iou"])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            summarize([row("a", 1, 1, 1)] * 2)

    def test_legacy_and_export(self):
        m = dict(tp=2, fp=0, fn=0, gt_count=2, pred_count=2, ious=[.5, .75])
        data = [dict(page="p", gt_objects=2, pred_objects=2, metrics=dict(text=m))]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "page_results.json").write_text(json.dumps(data))
            out = root / "report"
            self.assertEqual(export(root, out)["runs"], 1)
            self.assertEqual(json.loads((out / "pages.jsonl").read_text())["f1_75"], .5)
            with self.assertRaises(FileExistsError):
                export(root, out)
            (root / "metrics.json").write_text('{"micro_average":{"TP":3}}')
            self.assertIn("differs", export(root, root / "second")["skipped"]["."])
