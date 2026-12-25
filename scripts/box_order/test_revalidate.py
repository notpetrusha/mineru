import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from revalidate import plan, select


class RevalidateTests(unittest.TestCase):
    def test_select_and_missing_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = (Path(tmp) / s for s in ("s42", "s42_matched"))
            for root in (src, dst):
                (root / "configs").mkdir(parents=True)
                manifest = dict(seed=42, base_sha256="b", val="val", validation_order="matched",
                                sha256={"val": "v", str(root / "xy.jsonl"): "t"})
                (root / "manifest.json").write_text(json.dumps(manifest))
            (dst / "configs/xy.yaml").write_text("training: {epochs: 3}")
            history = [dict(epoch=i, val_loss=i) for i in range(1, 4)]
            for name in ("best", "final", "checkpoints/epoch-2"):
                folder = src / "xy" / name
                folder.mkdir(parents=True)
                for f in ("adapter_config.json", "adapter_model.safetensors", "vision_trainable.pt"):
                    (folder / f).write_text(name)
            old = src / "xy/training_history.json"
            old.write_text(json.dumps(history))
            with patch("revalidate.loss_function", return_value=lambda p: 0.1 if p.name == "epoch-2" else 0.5):
                select(dst, "xy", *plan(src, dst, "xy"))
            self.assertEqual((dst / "xy/best/vision_trainable.pt").read_text(), "checkpoints/epoch-2")
            self.assertEqual(json.loads(old.read_text()), history)
            with self.assertRaises(FileExistsError):
                select(dst, "xy", *plan(src, dst, "xy"))
            (src / "xy/checkpoints/epoch-2/vision_trainable.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                plan(src, dst, "xy")
