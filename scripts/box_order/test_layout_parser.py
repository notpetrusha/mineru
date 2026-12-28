import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layout_parser import parse_prediction


class LayoutParserTests(unittest.TestCase):
    def test_multiline_and_compact(self):
        names = "text title text table text page_number".split()
        coords = ["136 070 932 341", "199 356 446 374", "136 381 932 653",
                  "239 663 833 750", "136 768 932 939", "523 955 549 970"]
        boxes = [f"<|box_start|>{b}<|box_end|><|ref_start|>{c}<|ref_end|><|rotate_up|>"
                 for b, c in zip(coords, names)]
        for separator in ("\n", "\r\n", "", "  "):
            result = parse_prediction(separator.join(boxes) + "<|im_end|>")
            self.assertEqual([o["category"] for o in result], names)
            self.assertEqual(result[0]["bbox"], [136, 70, 932, 341])

    def test_mapping_and_filter(self):
        text = "\n".join(f"<|box_start|>1 2 3 4<|box_end|><|ref_start|>{c}<|ref_end|>"
                         for c in ("image_caption", "ref_text", "text"))
        self.assertEqual([o["category"] for o in parse_prediction(text)], ["caption", "text"])
