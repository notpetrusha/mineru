import json
import tempfile
import unittest
from unittest.mock import patch, call

import yaml
import run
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

    def test_isolated_test_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "s43"
            (root / "configs").mkdir(parents=True)
            cfg = root / "configs/xy.yaml"
            cfg.write_text(yaml.safe_dump(dict(output=dict(root=str(root)),
                                               experiment=dict(name="xy"))))
            manifest = dict(seed=43, train_pages=1, different_pages={"reading/xy": 0},
                            sha256={str(cfg): run.digest(cfg), "missing_train": "unused"})
            (root / "manifest.json").write_text(json.dumps(manifest))
            data = Path(tmp) / "test.jsonl"
            objects = [obj(0, 0)]
            data.write_text(json.dumps(dict(image="p.png", objects=objects)))
            (data.parent / "p.png").touch()
            (root / "report_final.md").write_text("validation")
            folder = root / "test/xy/evaluation/final"
            folder.mkdir(parents=True)
            (folder / "predictions.json").write_text(json.dumps([
                dict(page="p", predictions=objects)]))
            argv = ["run.py", "evaluate", "--root", str(root), "--modes", "xy",
                    "--split", "test", "--test-data", str(data)]
            with patch("sys.argv", argv), patch.object(run, "launch") as launch:
                run.main()
                launch.assert_called_once_with(root, "xy", "evaluate", "final", None,
                                               test_data=data)
            self.assertEqual((root / "report_final.md").read_text(), "validation")
            self.assertTrue((folder / "b5_pages.json").exists())
            summary = json.loads((root / "test/summary_final.json").read_text())
            self.assertEqual(summary["xy"]["all"]["f1_75"], 1)
            data.write_text(data.read_text() + " ")
            with patch("sys.argv", argv), self.assertRaises(ValueError):
                run.main()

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
            other = data / "s43"
            prepare(other, BASE, 43, data, order_seed=42)
            for mode in MODES:
                cfg = yaml.safe_load((other / "configs" / f"{mode}.yaml").read_text())
                self.assertEqual(cfg["training"]["seed"], 43)
                val, = records(Path(cfg["data"]["val"]))
                train, = records(Path(cfg["data"]["train"]))
                self.assertEqual(val["target"], train["target"])
                self.assertEqual(val["objects"], objects)
                self.assertEqual((other / val["image"]).resolve(), (data / "val/p.png").resolve())
                if mode == "yx":
                    self.assertEqual(val["target"], target(reversed(objects)))
                r, = records(root / f"{mode}.jsonl")
                self.assertEqual(r["target"], train["target"])
                self.assertEqual(r["target"], target(r["objects"]))
                self.assertCountEqual(r["objects"], objects)
                self.assertTrue((root / r["image"]).is_file())
            argv = ["run.py", "run", "--root", str(other), "--modes", "xy"]
            with patch("sys.argv", argv), patch.object(run, "launch") as launch:
                run.main()
                self.assertEqual(launch.call_args_list, [
                    call(other, "xy", "train", None, None),
                    call(other, "xy", "evaluate", "best", None),
                    call(other, "xy", "evaluate", "final", None),
                ])
            path = root / "xy/evaluation/best/predictions.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps([dict(page="p", predictions=objects)]))
            report(root, [row], "best")
            summary = json.loads((root / "summary_best.json").read_text())
            self.assertEqual(summary["xy"]["all"]["f1_75"], 1)
            path.write_text("[]")
            with self.assertRaises(ValueError):
                report(root, [row], "best")
