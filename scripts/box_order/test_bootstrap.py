import unittest
from collections import Counter
from itertools import product

from bootstrap import document, interval, micro, samples, evaluate, SEEDS


class TestBootstrap(unittest.TestCase):
    def test_weights(self):
        ordered = Counter(tuple(sorted(x)) for x in product(range(4), repeat=4))
        self.assertEqual(dict(samples(4)), ordered)

    def test_quantiles(self):
        self.assertEqual(interval([(2, 1), (0, 1), (1, 38)], 40), [0, 1])
        self.assertEqual(interval([(3, 81)], 81), [3, 3])

    def test_document(self):
        self.assertEqual(document("000011_1209140_-_223073_page_37"), "1209140_-_223073")
        with self.assertRaises(ValueError):
            document("unknown")

    def test_micro_and_pairing(self):
        self.assertAlmostEqual(micro([(2, 2), (0, 8)], (0, 1, 1)), 2 / 18)
        data = {(s, m): [(0, 2), (2, 2)] for s in SEEDS for m in ("original", "reading", "xy", "yx")}
        data[42, "xy"] = [(2, 2), (2, 2)]
        data[43, "xy"] = [(0, 2), (0, 2)]
        result = evaluate(data, 2)
        self.assertEqual(result["yx − original"]["ci95"], [0, 0])
        xy = result["xy − original"]
        self.assertEqual(xy["delta"], 0)
        self.assertEqual(xy["ci95"], [-1/3, 1/3])
        self.assertEqual(xy["seed_sd"], .5)
