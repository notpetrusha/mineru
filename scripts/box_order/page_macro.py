"""Recompute page averages from saved evaluation counts without model dependencies."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path


def counts(row):
    if "counts" in row:
        c = row["counts"]
        return c["gt"], c["pred"], c["tp"], c["tp75"], c["sum_iou"]

    # evaluate_lora saves class matches at the configured threshold.
    gt = pred = tp = 0
    overlaps = []
    for m in row["metrics"].values():
        if (len(m["ious"]) != m["tp"] or m["tp"] + m["fn"] != m["gt_count"]
                or m["tp"] + m["fp"] != m["pred_count"]
                or any(not .5 <= x <= 1 for x in m["ious"])):
            raise ValueError("Invalid class counts or IoU outside [0.5, 1]")
        gt += m["gt_count"]
        pred += m["pred_count"]
        tp += m["tp"]
        overlaps.extend(m["ious"])
    if (gt, pred) != (row["gt_objects"], row["pred_objects"]):
        raise ValueError("Class totals differ from page counts")
    return gt, pred, tp, sum(x >= .75 for x in overlaps), math.fsum(overlaps)


def page_metrics(row):
    gt, pred, tp, tp75, overlap = counts(row)
    if (any(type(x) is not int for x in (gt, pred, tp, tp75))
            or not 0 <= tp75 <= tp <= min(gt, pred)
            or not .5 * tp + .25 * tp75 <= overlap <= tp):
        raise ValueError(f"Invalid counts on {row['page']}")
    result = {}
    for threshold, hits in (("50", tp), ("75", tp75)):
        result[f"precision_{threshold}"] = hits / pred if pred else None
        result[f"recall_{threshold}"] = hits / gt if gt else None
        result[f"f1_{threshold}"] = 2 * hits / (gt + pred) if gt + pred else None
    result["mean_iou"] = overlap / tp if tp else None
    result["share75"] = tp75 / tp if tp else None
    return result


def summarize(rows):
    if not rows:
        raise ValueError("Empty evaluation")
    pages = {}
    for row in rows:
        page = row["page"]
        if not isinstance(page, str) or not page or page in pages:
            raise ValueError(f"Missing or duplicate page ID {page!r}")
        pages[page] = page_metrics(row)
    groups = {"all": list(pages)}
    for row in rows:
        if "group" in row:
            if row["group"] not in ("simple", "complex"):
                raise ValueError("Unknown group")
            groups.setdefault(row["group"], []).append(row["page"])
    summaries = []
    for group, ids in groups.items():
        digest = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()
        stats = dict(group=group, pages=len(ids), page_ids_sha256=digest)
        for key in pages[ids[0]]:
            values = [pages[p][key] for p in ids if pages[p][key] is not None]
            stats[key] = statistics.mean(values) if values else None
            stats[f"n_{key}"] = len(values)
        summaries.append(stats)
    return summaries, pages


def export(root, out):
    names = ("b5_pages.json", "page_results.json", "metrics.json", "predictions.json")
    folders = sorted({p.parent for p in root.rglob("*.json") if p.name in names})
    if not folders:
        raise ValueError(f"No evaluation files under {root}")
    out.mkdir(parents=True, exist_ok=False)
    skipped = {}
    runs = 0
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as summary,             (out / "pages.jsonl").open("w", encoding="utf-8") as details:
        for folder in folders:
            run = folder.relative_to(root).as_posix()
            source = next((folder / n for n in names[:2] if (folder / n).is_file()), None)
            if source is None:
                skipped[run] = "Missing b5_pages.json or page_results.json"
                continue
            try:
                raw = source.read_bytes()
                rows = json.loads(raw)
                stats, pages = summarize(rows)
                reference = folder / "metrics.json"
                if source.name == "page_results.json" and reference.is_file():
                    micro = json.loads(reference.read_bytes())["micro_average"]
                    for key in ("tp", "fp", "fn"):
                        total = sum(m[key] for r in rows for m in r["metrics"].values())
                        if total != micro[key.upper()]:
                            raise ValueError(f"{key} differs from metrics.json")
            except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
                skipped[run] = f"{source.name}: {exc}"
                continue
            meta = dict(run=run, source=source.name, sha256=hashlib.sha256(raw).hexdigest())
            if not runs:
                writer = csv.DictWriter(summary, fieldnames=[*meta, *stats[0]])
                writer.writeheader()
            for group in stats:
                writer.writerow({**meta, **group})
            for page, metrics in pages.items():
                details.write(json.dumps(dict(run=run, page=page, **metrics)) + "\n")
            runs += 1
    manifest = dict(root=str(root.resolve()), runs=runs, skipped=skipped,
                    assumed_page_results_iou_threshold=0.5)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{out}: {runs} runs, {len(skipped)} skipped (see manifest.json)")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, default=Path("reports/page_macro") /
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    args = parser.parse_args()
    if not export(args.root, args.out)["runs"]:
        raise SystemExit(1)
