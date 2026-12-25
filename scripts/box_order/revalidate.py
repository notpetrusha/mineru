"""Rescore frozen B5 checkpoints on matched validation targets."""
import json
import math
import shutil
import sys
from pathlib import Path

import yaml


def plan(source, root, mode):
    if source.resolve() == root.resolve():
        raise ValueError("Prepare a separate destination with matched validation")
    old, new = [json.loads((p / "manifest.json").read_text()) for p in (source, root)]
    if (new.get("validation_order") != "matched"
            or old["seed"] != new["seed"]
            or old["base_sha256"] != new["base_sha256"]
            or old["sha256"][old["val"]] != new["sha256"][new["val"]]
            or old["sha256"][str(source / f"{mode}.jsonl")] != new["sha256"][str(root / f"{mode}.jsonl")]):
        raise ValueError(f"{mode}: source and destination experiments differ")
    cfg = yaml.safe_load((root / "configs" / f"{mode}.yaml").read_text())
    folder = source / mode
    history = json.loads((folder / "training_history.json").read_text())
    if [r["epoch"] for r in history] != list(range(1, cfg["training"]["epochs"] + 1)):
        raise ValueError(f"Incomplete history: {folder}")
    old_best = min(history, key=lambda r: r["val_loss"])["epoch"]
    paths = {}
    for row in history:
        epoch = row["epoch"]
        if mode == "original" and epoch != old_best:
            continue
        choices = [folder / "checkpoints" / f"epoch-{epoch}"]
        if epoch == old_best:
            choices.append(folder / "best")
        if epoch == len(history):
            choices.append(folder / "final")
        for path in choices:
            if ((path / "adapter_config.json").is_file()
                    and any((path / f"adapter_model.{ext}").is_file() for ext in ("bin", "safetensors"))
                    and (path / "vision_trainable.pt").is_file()):
                paths[epoch] = path
                break
        else:
            raise FileNotFoundError(f"Missing LoRA or ViT weights for {mode}, epoch {epoch}: {choices}")
    return cfg, history, paths


def loss_function(cfg):
    # Reuse the training CE path, including fp32 master weights for selected blocks.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import train_lora as train

    val = Path(cfg["data"]["val"])
    rows = train.load_records(val)
    model_path = cfg["model"]["path"]
    processor = train.AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    def loss(path):
        base = train.Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=train.torch.bfloat16, device_map={"": 0},
            trust_remote_code=True)
        base.config.use_cache = False
        vision = cfg["vision"]
        _, ids = train.configure_vision(base, vision["unfreeze_last_n_blocks"])
        model = train.PeftModel.from_pretrained(base, path, is_trainable=True)
        if vision.get("fp32"):
            for p in model.parameters():
                if id(p) in ids:
                    p.data = p.data.float()
        train.load_vision_weights(model, ids, path)
        return train.evaluate(model, rows, val.parent, processor, train.torch.device("cuda:0"))

    return loss


def select(root, mode, cfg, history, paths):
    folder = root / mode
    folder.mkdir(exist_ok=True)
    if (folder / "best").exists() or (folder / "training_history.json").exists():
        raise FileExistsError(f"Already selected or trained: {folder}")
    if mode != "original":
        loss = loss_function(cfg)
        for row in history:
            path = paths[row["epoch"]]
            value = loss(path)
            if not math.isfinite(value):
                raise ValueError(f"Invalid loss for {path}")
            row["previous_val_loss"] = row["val_loss"]
            row["val_loss"] = value
            print(f"{path}: matched val_loss={value:.8f}", flush=True)
    winner = min(history, key=lambda r: r["val_loss"])
    path = paths[winner["epoch"]]
    print(f"{mode}: selected {path}", flush=True)
    best = folder / "best"
    best.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
                 "vision_trainable.pt"):
        if (path / name).is_file():
            shutil.copy2(path / name, best / name)
    (folder / "training_history.json").write_text(json.dumps(history, indent=2))
    (folder / "selection.json").write_text(json.dumps(dict(
        source=str(path), epoch=winner["epoch"], val_loss=winner["val_loss"],
        reused_original_loss=mode == "original"), indent=2))
