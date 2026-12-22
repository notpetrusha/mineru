"""Run from the repository root."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import yaml

from orders import MODES, orders, target
from report import report

BASE = Path("configs/exp008_lora_r32_vit_last4_epoches12_fp32.yaml")


def records(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, base, seed, data):
    cfg = yaml.safe_load(base.read_text())
    if data:
        cfg["data"] = {s: str(data / s / "annotations.jsonl") for s in ("train", "val")}
    train, val = (Path(cfg["data"][s]) for s in ("train", "val"))
    rows = records(train)
    validation = records(val)
    permutations = []
    for row in rows:
        if target(row["objects"]) != row["target"]:
            raise ValueError(f"Unexpected serialization in {row['image']}")
        permutations.append(orders(row, seed))
    if len({Path(r["image"]).stem for r in validation}) != len(validation):
        raise ValueError("Duplicate validation page IDs")
    for path, split in [(train, rows), (val, validation)]:
        for r in split:
            image = path.parent / r["image"]
            if not image.is_file():
                raise FileNotFoundError(image)
    root.mkdir(parents=True, exist_ok=False)
    (root / "configs").mkdir()
    (root / "logs").mkdir()
    cfg["output"]["root"] = str(root)
    cfg["training"]["seed"] = seed
    cfg["evaluation"].update(limit=0, iou_threshold=.5)
    files = [val]
    for mode in MODES:
        dataset = root / f"{mode}.jsonl"
        with dataset.open("w") as out:
            for row, perm in zip(rows, permutations):
                objects = [row["objects"][i] for i in perm[mode]]
                image = os.path.relpath(train.parent / row["image"], dataset.parent)
                out.write(json.dumps(dict(row, image=image, objects=objects,
                                          target=target(objects)), ensure_ascii=False) + "\n")
        cfg["experiment"] = dict(name=mode, description=f"B5 {mode}, seed {seed}")
        cfg["data"]["train"] = str(dataset)
        config = root / "configs" / f"{mode}.yaml"
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        files.extend([dataset, config])
    differences = {f"{a}/{b}": sum(p[a] != p[b] for p in permutations)
                   for a, b in combinations(MODES, 2)}
    manifest = dict(base=str(base), base_sha256=digest(base), seed=seed,
                    train=str(train), train_sha256=digest(train), val=str(val),
                    train_pages=len(rows), val_pages=len(validation),
                    different_pages=differences, examples=permutations[:3],
                    sha256={str(path): digest(path) for path in files})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(root, len(rows), "train pages", differences)


def launch(root, mode, stage, checkpoint, resume):
    script = Path(f"scripts/{stage}_lora.py")
    cmd = [sys.executable, "-u", str(script), "--config", str(root / "configs" / f"{mode}.yaml")]
    if stage == "evaluate":
        cmd.extend(["--checkpoint", checkpoint, "--limit", "0"])
    elif resume:
        cmd.extend(["--resume", resume])
    log = root / "logs" / f"{mode}_{stage}_{time.time_ns()}.log"
    start = time.monotonic()

    def event(status):
        info = dict(time=datetime.now(timezone.utc).isoformat(), mode=mode, stage=stage,
                    status=status, command=cmd, script_sha256=digest(script), log=str(log),
                    seconds=round(time.monotonic()-start, 2))
        with (root / "events.jsonl").open("a") as out:
            out.write(json.dumps(info) + "\n")

    event("started")
    try:
        with log.open("x") as out, subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                out.write(line)
                out.flush()
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
    except BaseException:
        event("failed")
        raise
    event("done")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "train", "evaluate", "report", "run"])
    parser.add_argument("--root", type=Path, default=Path("outputs/box_order/s42"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--checkpoint", choices=["best", "final"], default="best")
    parser.add_argument("--resume")
    args = parser.parse_args()
    root = args.root
    if args.stage == "prepare":
        return prepare(root, args.base, 42 if args.seed is None else args.seed, args.data)
    if args.seed is not None or args.data or args.base != BASE:
        parser.error("--seed, --data and --base apply only to prepare")
    if args.resume and (args.stage != "train" or len(args.modes) != 1):
        parser.error("--resume requires train with one mode")
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed input: {name}")
    if args.stage != "report":
        for mode in args.modes:
            if args.stage in ("train", "run"):
                launch(root, mode, "train", args.checkpoint, args.resume)
            if args.stage in ("evaluate", "run"):
                launch(root, mode, "evaluate", args.checkpoint, None)
                report(root, records(Path(manifest["val"])), args.checkpoint)
    else:
        report(root, records(Path(manifest["val"])), args.checkpoint)


if __name__ == "__main__":
    main()
