"""Geometry and error analysis of generated layouts (new script).

Reads raw model outputs (<image stem>.txt) and ground truth from `objects`
in the val JSONL. Matching is greedy one-to-one by IoU, so numbers can
differ slightly from evaluate_lora_vit.py.

Reason labels for unmatched boxes:
  GT misses:  inside_larger = merged into a larger prediction,
              contains_smaller = split into fragments.
  Predictions: inside_larger = fragment of a larger GT box,
              contains_smaller = merges several GT boxes.

Usage (repo root):
    python scripts/aux_head/analyze_predictions.py \
        --config configs/exp008_lora_r32_vit_last4_epoches12_fp32.yaml \
        [--pred-dir <dir with .txt files>]
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

BOX_RE = re.compile(
    r"<\|box_start\|>(\d+) (\d+) (\d+) (\d+)<\|box_end\|>"
    r"<\|ref_start\|>(\w+)<\|ref_end\|>"
)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def parse_prediction(text):
    return [
        {
            "bbox": [int(v) for v in match.groups()[:4]],
            "category": match.group(5),
        }
        for match in BOX_RE.finditer(text)
    ]


def area(box):
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def inter(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(width, 0) * max(height, 0)


def iou(a, b):
    shared = inter(a, b)
    union = area(a) + area(b) - shared
    return shared / union if union else 0.0


def match(gts, preds, threshold, class_aware):
    """Greedy one-to-one matching, returns [(gt_idx, pred_idx, iou)]."""
    pairs = sorted(
        (
            (iou(g["bbox"], p["bbox"]), gi, pi)
            for gi, g in enumerate(gts)
            for pi, p in enumerate(preds)
            if not class_aware or g["category"] == p["category"]
        ),
        reverse=True,
    )
    used_g, used_p, matched = set(), set(), []
    for value, gi, pi in pairs:
        if value < threshold:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((gi, pi, value))
    return matched


def explain(box, others, threshold=0.5):
    """Why `box` has no match among `others` (boxes of the other side)."""
    box_area = max(area(box["bbox"]), 1)
    best, best_iou = None, 0.0
    inside = contains = False
    for other in others:
        value = iou(box["bbox"], other["bbox"])
        if value > best_iou:
            best, best_iou = other, value
        shared = inter(box["bbox"], other["bbox"])
        inside = inside or shared / box_area >= 0.8
        contains = contains or (
            shared / max(area(other["bbox"]), 1) >= 0.8
        )
    if best_iou >= threshold:
        if best["category"] != box["category"]:
            return f"class_confusion->{best['category']}"
        return "duplicate"
    if inside:
        return "inside_larger"
    if contains:
        return "contains_smaller"
    return "partial_overlap" if best_iou >= 0.1 else "isolated"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pred-dir", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    pred_dir = Path(args.pred_dir) if args.pred_dir else (
        Path(config["output"]["root"]) / config["experiment"]["name"]
        / "evaluation" / "best"
    )

    train = load_jsonl(config["data"]["train"])
    val = load_jsonl(config["data"]["val"])

    # Size bins: terciles of GT box area in train (0-1000 units squared).
    areas = [area(o["bbox"]) for r in train for o in r["objects"]]
    low, high = np.quantile(areas, [1 / 3, 2 / 3])
    print(f"Size bins (area): small < {low:.0f} <= medium < {high:.0f} "
          f"<= large")

    def size_bin(box):
        value = area(box)
        return "small" if value < low else (
            "medium" if value < high else "large")

    pages, stems, missing = [], [], 0
    for record in val:
        path = pred_dir / f"{Path(record['image']).stem}.txt"
        if not path.exists():
            missing += 1
            continue
        text = path.read_text(encoding="utf-8")
        pages.append((record["objects"], parse_prediction(text)))
        stems.append(path.stem)
    print(f"Pages: {len(pages)} (missing prediction files: {missing})")

    n_gt = sum(len(g) for g, _ in pages)
    n_pred = sum(len(p) for _, p in pages)
    print(f"GT boxes: {n_gt}, predicted boxes: {n_pred}\n")

    print("Micro metrics (P / R / F1):")
    for aware in (True, False):
        for threshold in (0.5, 0.75):
            tp = sum(
                len(match(g, p, threshold, aware)) for g, p in pages
            )
            prec, rec = tp / max(n_pred, 1), tp / max(n_gt, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            kind = "class-aware" if aware else "class-agnostic"
            print(f"  {kind:14s} IoU>={threshold}: "
                  f"{prec:.4f} / {rec:.4f} / {f1:.4f}")

    stats = defaultdict(
        lambda: {"gt": 0, "hit50": 0, "hit75": 0, "ious": [], "errs": []}
    )
    for gts, preds in pages:
        for g in gts:
            stats[size_bin(g["bbox"])]["gt"] += 1
        for gi, pi, value in match(gts, preds, 0.5, False):
            s = stats[size_bin(gts[gi]["bbox"])]
            s["hit50"] += 1
            s["ious"].append(value)
            diff = np.array(gts[gi]["bbox"]) - np.array(preds[pi]["bbox"])
            s["errs"].append(np.abs(diff).mean())
        for gi, _, _ in match(gts, preds, 0.75, False):
            stats[size_bin(gts[gi]["bbox"])]["hit75"] += 1

    print("\nBy GT size (class-agnostic): recall@0.5, recall@0.75, "
          "mean IoU and mean |coord error| (0-1000 units) of matches:")
    for name in ("small", "medium", "large"):
        s = stats[name]
        print(f"  {name:6s} n={s['gt']:4d}  "
              f"R@0.5 {s['hit50'] / max(s['gt'], 1):.3f}  "
              f"R@0.75 {s['hit75'] / max(s['gt'], 1):.3f}  "
              f"IoU {np.mean(s['ious']):.3f}  "
              f"err {np.mean(s['errs']):.2f}")

    fn, fp, fragments = Counter(), Counter(), Counter()
    for stem, (gts, preds) in zip(stems, pages):
        matched = match(gts, preds, 0.5, True)
        matched_g = {gi for gi, _, _ in matched}
        matched_p = {pi for _, pi, _ in matched}
        for gi, g in enumerate(gts):
            if gi not in matched_g:
                fn[(g["category"], explain(g, preds))] += 1
        for pi, p in enumerate(preds):
            if pi not in matched_p:
                reason = explain(p, gts)
                fp[(p["category"], reason)] += 1
                if reason == "inside_larger":
                    fragments[stem] += 1

    print("\nPages with most inside_larger FP:", fragments.most_common(5))
    for title, counter in (("Missed GT boxes (FN)", fn),
                           ("Unmatched predictions (FP)", fp)):
        print(f"\n{title}: {sum(counter.values())}")
        for (category, reason), count in counter.most_common(12):
            print(f"  {count:4d}  {category:16s} {reason}")


if __name__ == "__main__":
    main()