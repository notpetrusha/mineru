"""Evaluate unadapted MinerU or fine-tuned DocLayout-YOLO against B5 ground truth."""
import argparse
from collections import Counter
import hashlib
import json
import statistics
import sys
from pathlib import Path

from orders import MODES, complex_page
from report import aggregate, score

REFERENCE = Path("outputs/box_order/s43")
OUTPUT = Path("outputs/box_order/baselines")
CATEGORIES = ("caption", "equation", "list_item", "page_number", "image",
              "paragraph_title", "table", "text", "title", "doc_title")
YOLO_NAMES = ("Caption", "Formula", "List-item", "Page-footer", "Picture",
              "Section-header", "Table", "Text", "Title", "Titile-Page-Text")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def dataset(path, split):
    meta = json.loads((REFERENCE / ("manifest.json" if split == "val" else "test/dataset.json")).read_text())
    expected = meta["sha256"][meta["val"]] if split == "val" else meta["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path} differs from B5 {split} annotations")
    pages = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        page = Path(row["image"]).stem
        if page in pages or any(o["category"] not in CATEGORIES for o in row["objects"]):
            raise ValueError(f"Duplicate page or unknown class: {page}")
        pages[page] = row
    return pages, expected


def image_paths(pages, annotations, split, yolo):
    if yolo:
        source = Path("data/splits") / f"{split}.txt"
        paths = [Path(s.strip()) for s in source.read_text().splitlines() if s.strip()]
        images = {p.stem: p for p in paths}
        if len(images) != len(paths) or set(images) != set(pages):
            raise ValueError(f"Page IDs in {source} differ from B5")
    else:
        images = {p: annotations.parent / r["image"] for p, r in pages.items()}
    for path in images.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return images


def yolo_predictor(weights, device):
    import torch
    from doclayout_yolo import YOLOv10
    from doclayout_yolo.nn.tasks import YOLOv10DetectionModel

    torch.serialization.add_safe_globals([YOLOv10DetectionModel])
    model = YOLOv10(str(weights))
    names = tuple(model.names[i] for i in range(len(model.names)))
    if names != YOLO_NAMES:
        raise ValueError(f"Expected fine-tuned 10-class YOLO checkpoint, got {names}")

    def predict(path):
        result = model.predict(source=str(path), imgsz=1120, conf=.001, iou=.7,
                               device=device, verbose=False)[0]
        boxes = result.boxes
        predictions = []
        for coords, cls, conf in zip(boxes.xyxyn.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
            bbox = [max(0, min(1000, round(x * 1000))) for x in coords]
            predictions.append(dict(category=CATEGORIES[int(cls)], bbox=bbox, confidence=conf))
        return predictions, None

    return predict


def mineru_predictor(weights):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evaluate_lora import load_base_model, prepare_image, generate_prediction, parse_prediction

    model, processor = load_base_model(weights)
    model.eval()

    def predict(path):
        text = generate_prediction(model, processor, prepare_image(path, 1036))
        return parse_prediction(text), text

    return predict


def filtered(predictions, threshold):
    return {p: [o for o in objects if o["confidence"] >= threshold]
            for p, objects in predictions.items()}


def calibrate(pages, predictions):
    grid = []
    for threshold in [.001] + [i / 100 for i in range(1, 100)]:
        selected = filtered(predictions, threshold)
        rows = [dict(counts=score(r["objects"], selected[p])) for p, r in pages.items()]
        grid.append(dict(conf=threshold, f1_75=aggregate(rows)["f1_75"]))
    return max(grid, key=lambda x: x["f1_75"])["conf"], grid


def summarize(pages, predictions, folder):
    if pages.keys() != predictions.keys():
        raise ValueError("Incomplete predictions")
    rows = [dict(page=p, group="complex" if complex_page(r["objects"]) else "simple",
                 counts=score(r["objects"], predictions[p])) for p, r in pages.items()]
    save(folder / "predictions.json", [dict(page=p, predictions=v) for p, v in predictions.items()])
    save(folder / "b5_pages.json", rows)
    summary = {"all": aggregate(rows)}
    for group in ("simple", "complex"):
        subset = [r for r in rows if r["group"] == group]
        if subset:
            summary[group] = aggregate(subset)
    classes = {}
    for category in CATEGORIES:
        classes[category] = aggregate([dict(counts=score(
            [x for x in r["objects"] if x["category"] == category],
            [x for x in predictions[p] if x["category"] == category]))
            for p, r in pages.items()])
    save(folder / "by_class.json", classes)
    save(folder / "summary.json", summary)
    print(folder, summary["all"], flush=True)
    return summary


def reparse(output, annotations):
    """Reuse the original raw answers, keeping old metrics for comparison."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from layout_parser import LAYOUT_PATTERN, parse_prediction

    root = output / "mineru_reparsed"
    jobs = {}
    for split, path in annotations.items():
        pages, sha = dataset(path, split)
        source = output / "mineru" / split
        protocol = json.loads((source / "protocol.json").read_text())
        if protocol["annotations_sha256"] != sha or protocol["split"] != split:
            raise ValueError(f"Annotation mismatch: {source}")
        raw = {p.stem: p for p in source.glob("*.txt")}
        if raw.keys() != pages.keys():
            raise ValueError(f"{source}: expected {len(pages)} raw answers, "
                             f"missing={len(pages.keys()-raw.keys())}, extra={len(raw.keys()-pages.keys())}")
        jobs[split] = pages, raw, protocol
    for split, (pages, raw, protocol) in jobs.items():
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        predictions = {}
        matched, kept = Counter(), Counter()
        starts = 0
        for page in pages:
            text = raw[page].read_text()
            starts += text.count("<|box_start|>")
            matched.update(m.group(5).lower() for m in LAYOUT_PATTERN.finditer(text))
            predictions[page] = parse_prediction(text)
            kept.update(obj["raw_category"] for obj in predictions[page])
        audit = dict(box_starts=starts, matched=matched, kept=kept,
                     dropped_by_class_or_geometry=matched-kept,
                     unmatched=starts-sum(matched.values()))
        print(split, audit)
        save(folder / "audit.json", audit)
        save(folder / "protocol.json", dict(protocol, parser="independent_boxes"))
        summarize(pages, predictions, folder)
    comparison(output, reparsed=True)


def comparison(output, reparsed=False):
    lines = ["# Сравнение моделей с Б5", "",
             "Для Б5 приведены средние по сидам 42–44 на эпохе 12. "
             "Базовые модели оценены однократно. FN, FP и дубли рассчитаны при IoU ≥ 0.50."]
    for split in ("val", "test"):
        lines += ["", f"## {split}", "",
                  "|Модель|F1@50, %|F1@75, %|FN|FP|Дубли|IoU TP|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        results = {}
        for name in ("mineru_reparsed" if reparsed else "mineru", "yolo"):
            path = output / name / split / "summary.json"
            if path.exists():
                results[name] = [json.loads(path.read_text())["all"]]
        for seed in (42, 43, 44):
            path = REFERENCE.parent / f"s{seed}"
            if split == "test":
                path /= "test"
            summary = json.loads((path / "summary_final.json").read_text())
            for mode in MODES:
                results.setdefault(f"Б5 {mode}", []).append(summary[mode]["all"])
        for name, runs in results.items():
            cells = []
            for key, scale, precision in (("f1_50", 100, 2), ("f1_75", 100, 2),
                                           ("fn", 1, 1), ("fp", 1, 1),
                                           ("duplicates", 1, 1), ("mean_iou", 1, 4)):
                values = [r[key] for r in runs if r[key] is not None]
                cells.append(f"{statistics.mean(values)*scale:.{precision}f}" if values else "—")
            lines.append("|" + "|".join([name, *cells]) + "|")
    (output / ("comparison_reparsed.md" if reparsed else "comparison.md")).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["mineru", "yolo", "reparse"])
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="0", help="YOLO device")
    parser.add_argument("--val", type=Path, default=Path("data/mineru_layout/val/annotations.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/mineru_layout/test/annotations.jsonl"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.model == "reparse":
        return reparse(args.output, {"val": args.val, "test": args.test})
    yolo = args.model == "yolo"
    if yolo and not args.weights:
        parser.error("Pass --weights pointing to the fine-tuned YOLO best.pt")
    weights = args.weights or Path("models/MinerU2.5-Pro-2605-1.2B")
    if not weights.exists():
        raise FileNotFoundError(weights)
    root = args.output / args.model
    datasets = {}
    for split, path in (("val", args.val), ("test", args.test)):
        pages, sha = dataset(path, split)
        images = image_paths(pages, path, split, yolo)
        datasets[split] = pages, images, sha
    if root.exists():
        raise FileExistsError(f"Use a new --output to preserve {root}")
    predict = yolo_predictor(weights, args.device) if yolo else mineru_predictor(weights)
    threshold = None
    for split, (pages, images, sha) in datasets.items():
        folder = root / split
        folder.mkdir(parents=True)
        predictions = {}
        for i, (page, path) in enumerate(images.items(), 1):
            print(split, i, "/", len(images), page, flush=True)
            predictions[page], raw = predict(path)
            if raw is not None:
                (folder / f"{page}.txt").write_text(raw)
        if yolo:
            save(folder / "candidates.json", predictions)
            if split == "val":
                threshold, grid = calibrate(pages, predictions)
                save(root / "calibration.json", dict(conf=threshold, grid=grid))
            predictions = filtered(predictions, threshold)
        save(folder / "protocol.json", dict(model=args.model, weights=str(weights), split=split,
             annotations_sha256=sha, confidence=threshold, image_size=1120 if yolo else 1036))
        summarize(pages, predictions, folder)
    comparison(args.output)


if __name__ == "__main__":
    main()
