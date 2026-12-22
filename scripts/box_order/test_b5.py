import json
import tempfile
import unittest
from pathlib import Path

from orders import MODES, orders, target
from report import report, score
from run import BASE, prepare, records


def obj(x, y):
    return dict(category="text", bbox=[x, y, x+10, y+10])


class TestB5(unittest.TestCase):
    def test_orders(self):
        row = dict(image="p", objects=[obj(0, 0), obj(15, 0), obj(0, 50), obj(15, 50)])
        modes = orders(row, 42)
        self.assertEqual(modes["reading"], [0, 2, 1, 3])
        self.assertEqual(modes["xy"], [0, 1, 2, 3])
        self.assertEqual(modes, orders(row, 42))
        for objects in ([], [obj(0, 0)] * 3, row["objects"]):
            for ids in orders(dict(row, objects=objects), 42).values():
                self.assertEqual(sorted(ids), list(range(len(objects))))

    def test_duplicates(self):
        stats = score([obj(0, 0), obj(30, 0)], [obj(2, 0)]*2)
        self.assertEqual((stats["tp"], stats["duplicates"], stats["tp75"]), (1, 1, 0))

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            root = data / "out"
            objects = [obj(0, 50), obj(0, 0)]
            row = dict(image="p.png", objects=objects, target=target(objects))
            for split in ("train", "val"):
                folder = data / split
                folder.mkdir()
                (folder / "p.png").touch()
                (folder / "annotations.jsonl").write_text(json.dumps(row))
            prepare(root, BASE, 42, data)
            for mode in MODES:
                r, = records(root / f"{mode}.jsonl")
                self.assertEqual(r["target"], target(r["objects"]))
                self.assertCountEqual(r["objects"], objects)
                self.assertTrue((root / r["image"]).is_file())
            path = root / "xy/evaluation/best/predictions.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps([dict(page="p", predictions=objects)]))
            report(root, [row], "best")
            summary = json.loads((root / "summary_best.json").read_text())
            self.assertEqual(summary["xy"]["all"]["f1_75"], 1)
            path.write_text("[]")
            with self.assertRaises(ValueError):
                report(root, [row], "best")
