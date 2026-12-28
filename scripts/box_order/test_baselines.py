import tempfile
import unittest
from pathlib import Path

from baselines import calibrate, comparison, filtered, summarize


class TestBaselines(unittest.TestCase):
    def test_validation_threshold_and_b5_metrics(self):
        obj = dict(category="text", bbox=[0, 0, 100, 100])
        pages = {"p": {"objects": [obj]}}
        candidates = {"p": [dict(obj, confidence=.8), dict(obj, confidence=.1)]}
        conf, _ = calibrate(pages, candidates)
        self.assertEqual(conf, .11)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "yolo/val"
            folder.mkdir(parents=True)
            result = summarize(pages, filtered(candidates, conf), folder)
            self.assertEqual(result["all"]["f1_75"], 1)
            self.assertEqual(result["all"]["duplicates"], 0)
            comparison(root)
            self.assertIn("|yolo|100.00|100.00|", (root / "comparison.md").read_text())
            with self.assertRaises(ValueError):
                summarize(pages, {}, folder)
