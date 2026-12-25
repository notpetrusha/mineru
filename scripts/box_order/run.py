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


def permutations_for(rows, order_seed):
    result = []
    for row in rows:
        if target(row["objects"]) != row["target"]:
            raise ValueError(f"Unexpected serialization in {row['image']}")
        result.append(orders(row, order_seed))
    return result


def write_split(path, source, rows, permutations, mode, *, preserve_gt=False):
    with path.open("w") as out:
        for row, perm in zip(rows, permutations):
            objects = [row["objects"][i] for i in perm[mode]]
            image = os.path.relpath(source.parent / row["image"], path.parent)
            # Keep GT in its original order for identical detection matching on val.
            record = dict(row, image=image, target=target(objects))
            if not preserve_gt:
                record["objects"] = objects
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare(root, base, seed, data, order_seed=42):
    cfg = yaml.safe_load(base.read_text())
    if data:
        cfg["data"] = {s: str(data / s / "annotations.jsonl") for s in ("train", "val")}
    train, val = (Path(cfg["data"][s]) for s in ("train", "val"))
    rows = records(train)
    validation = records(val)
    permutations = permutations_for(rows, order_seed)
    val_permutations = permutations_for(validation, order_seed)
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
        val_dataset = root / f"{mode}.val.jsonl"
        write_split(dataset, train, rows, permutations, mode)
        write_split(val_dataset, val, validation, val_permutations, mode, preserve_gt=True)
        cfg["data"]["val"] = str(val_dataset)
        cfg["experiment"] = dict(name=mode, description=f"B5 {mode}, seed {seed}")
        cfg["box_order"] = dict(mode=mode, order_seed=order_seed, validation_order=mode)
        cfg["data"]["train"] = str(dataset)
        config = root / "configs" / f"{mode}.yaml"
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        files.extend([dataset, val_dataset, config])
    differences = {f"{a}/{b}": sum(p[a] != p[b] for p in permutations)
                   for a, b in combinations(MODES, 2)}
    manifest = dict(base=str(base), base_sha256=digest(base), seed=seed,
                    order_seed=order_seed, validation_order="matched",
                    train=str(train), train_sha256=digest(train), val=str(val),
                    train_pages=len(rows), val_pages=len(validation),
                    different_pages=differences, examples=permutations[:3],
                    sha256={str(path): digest(path) for path in files})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(root, len(rows), "train pages", differences)


def launch(root, mode, stage, checkpoint, resume, *, test_data=None):
    script = Path(f"scripts/{stage}_lora.py")
    cmd = [sys.executable, "-u", str(script), "--config", str(root / "configs" / f"{mode}.yaml")]
    if stage == "evaluate":
        cmd.extend(["--checkpoint", checkpoint, "--limit", "0"])
    elif resume:
        cmd.extend(["--resume", resume])
    output = root
    if test_data:
        cmd.extend(["--test-data", str(test_data)])
        output = root / "test"
    (output / "logs").mkdir(parents=True, exist_ok=True)
    log = output / "logs" / f"{mode}_{stage}_{time.time_ns()}.log"
    start = time.monotonic()

    def event(status):
        info = dict(time=datetime.now(timezone.utc).isoformat(), mode=mode, stage=stage,
                    status=status, command=cmd, script_sha256=digest(script), log=str(log),
                    seconds=round(time.monotonic()-start, 2))
        with (output / "events.jsonl").open("a") as out:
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


def test_split(root, manifest, path, modes, checkpoints, *, report_only):
    pages = records(path)
    if len({Path(r["image"]).stem for r in pages}) != len(pages):
        raise ValueError("Duplicate test page IDs")
    output = root / "test"
    metadata = output / "dataset.json"
    info = dict(annotations=str(path), sha256=digest(path), pages=len(pages),
                boxes=sum(len(r["objects"]) for r in pages))
    if metadata.exists() and json.loads(metadata.read_text())["sha256"] != info["sha256"]:
        raise ValueError(f"Different test annotations already registered in {output}")
    if not report_only:
        for page in pages:
            image = path.parent / page["image"]
            if not image.is_file():
                raise FileNotFoundError(image)
        for mode in modes:
            config = root / "configs" / f"{mode}.yaml"
            cfg = yaml.safe_load(config.read_text())
            if (Path(cfg["output"]["root"]).resolve() != root.resolve()
                    or cfg["experiment"]["name"] != mode
                    or digest(config) != manifest["sha256"][str(config)]):
                raise ValueError(f"Unexpected experiment config: {config}")
    elif not metadata.exists():
        raise FileNotFoundError(metadata)
    output.mkdir(exist_ok=True)
    if not metadata.exists():
        metadata.write_text(json.dumps(info, indent=2))
    for checkpoint in checkpoints:
        if not report_only:
            for mode in modes:
                launch(root, mode, "evaluate", checkpoint, None, test_data=path)
                report(root, pages, checkpoint, split="test")
        else:
            report(root, pages, checkpoint, split="test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "revalidate", "train", "evaluate", "report", "run"])
    parser.add_argument("--root", type=Path, default=Path("outputs/box_order/s42"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--training-seed", "--seed", dest="seed", type=int)
    parser.add_argument("--order-seed", type=int)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--checkpoint", choices=["best", "final", "both"])
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--test-data", type=Path)
    parser.add_argument("--source", type=Path, help="Original series for revalidate")
    parser.add_argument("--resume")
    args = parser.parse_args()
    root = args.root
    if (args.stage == "revalidate") != (args.source is not None):
        parser.error("--source is required only for revalidate")
    if args.stage == "revalidate" and args.checkpoint not in (None, "best"):
        parser.error("revalidate selects best only")
    if args.test_data and args.split != "test":
        parser.error("--test-data requires --split test")
    if args.split == "test" and args.stage not in ("evaluate", "report"):
        parser.error("Use --split test only with evaluate or report")
    if args.stage == "prepare":
        return prepare(root, args.base, 42 if args.seed is None else args.seed, args.data,
                       42 if args.order_seed is None else args.order_seed)
    if any(x is not None for x in (args.seed, args.order_seed, args.data)) or args.base != BASE:
        parser.error("Seed, data and base options apply only to prepare")
    if args.resume and (args.stage != "train" or len(args.modes) != 1):
        parser.error("--resume requires train with one mode")
    manifest = json.loads((root / "manifest.json").read_text())
    selection = args.checkpoint or ("both" if args.stage in ("run", "evaluate") else "best")
    if args.split == "test" and not args.checkpoint:
        selection = "final"
    checkpoints = ("best", "final") if selection == "both" else (selection,)
    if args.split == "test":
        path = args.test_data or Path("data/processed/mineru_layout/test/annotations.jsonl")
        return test_split(root, manifest, path, args.modes, checkpoints,
                          report_only=args.stage == "report")
    for name, expected in manifest["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed input: {name}")
    if args.stage == "revalidate":
        from revalidate import plan, select

        plans = {m: plan(args.source, root, m) for m in args.modes}
        for mode, inputs in plans.items():
            select(root, mode, *inputs)
            launch(root, mode, "evaluate", "best", None)
            report(root, records(Path(manifest["val"])), "best")
        return
    if args.stage != "report":
        for mode in args.modes:
            if args.stage in ("train", "run"):
                launch(root, mode, "train", args.checkpoint, args.resume)
            if args.stage in ("evaluate", "run"):
                for checkpoint in checkpoints:
                    launch(root, mode, "evaluate", checkpoint, None)
                    report(root, records(Path(manifest["val"])), checkpoint)
    else:
        for checkpoint in checkpoints:
            report(root, records(Path(manifest["val"])), checkpoint)



if __name__ == "__main__":
    main()
