import json
from pathlib import Path
from orders import MODES, complex_page


def iou(a, b):
    x, y, r, t = a
    u, v, s, w = b
    intersection = max(0, min(r, s)-max(x, u)) * max(0, min(t, w)-max(y, v))
    return intersection / max(1, (r-x)*(t-y)+(s-u)*(w-v)-intersection)


def score(gt, pred):
    pairs = sorted(((iou(a["bbox"], b["bbox"]), i, j)
                    for i, a in enumerate(gt) for j, b in enumerate(pred)
                    if a["category"] == b["category"]), reverse=True)
    used, found = set(), set()
    matches = []
    for overlap, i, j in pairs:
        if overlap < .5:
            break
        if i not in used and j not in found:
            used.add(i)
            found.add(j)
            matches.append(overlap)
    duplicates = {j for overlap, i, j in pairs if overlap >= .5 and j not in found}
    return dict(gt=len(gt), pred=len(pred), tp=len(matches),
                tp75=sum(x >= .75 for x in matches), duplicates=len(duplicates),
                sum_iou=sum(matches))


def aggregate(rows):
    totals = {k: sum(row["counts"][k] for row in rows) for k in rows[0]["counts"]}
    n = totals["gt"] + totals["pred"]
    tp = totals["tp"]
    return dict(**totals, pages=len(rows), fn=totals["gt"]-tp, fp=totals["pred"]-tp,
                f1_50=2*tp/n if n else None, f1_75=2*totals["tp75"]/n if n else None,
                mean_iou=totals["sum_iou"]/tp if tp else None,
                share75=totals["tp75"]/tp if tp else None)


def report(root, val, checkpoint, *, split="val"):
    output = root / "test" if split == "test" else root
    truth = {Path(r["image"]).stem: r["objects"] for r in val}
    if len(truth) != len(val):
        raise ValueError("Duplicate page IDs")
    summary = {}
    lines = [f"# Б5 · {root.name} · {split} · {checkpoint}", "",
             "|Порядок|Срез|Стр.|GT|Pred|F1@50|F1@75|FN|FP|Дубли|IoU TP|≥75 среди TP|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    manifest = json.loads((root / "manifest.json").read_text())
    n = manifest["train_pages"]
    diff = manifest["different_pages"]["reading/xy"]
    lines[1:1] = ["", f"Seed {manifest['seed']}, train {n}, {split} {len(val)}. "
                  f"Reading и XY различаются на {diff}/{n} страниц ({diff/n:.1%})."]
    if manifest.get("validation_order") == "matched":
        lines[3:3] = [f"Seed перестановок {manifest['order_seed']}. "
                      "Для best минимизируется CE на val с порядком соответствующего train.", ""]
    for mode in MODES:
        folder = output / mode / "evaluation" / checkpoint
        path = folder / "predictions.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if len(data) != len(truth) or {d["page"] for d in data} != set(truth):
            raise ValueError(f"Incomplete or mismatched pages in {path}")
        rows = []
        for d in data:
            gt = truth[d["page"]]
            rows.append(dict(page=d["page"], group="complex" if complex_page(gt) else "simple",
                             counts=score(gt, d["predictions"])))
        (folder / "b5_pages.json").write_text(json.dumps(rows, indent=2))
        summary[mode] = {}
        for group in ("all", "simple", "complex"):
            subset = [r for r in rows if group == "all" or r["group"] == group]
            if not subset:
                continue
            stats = aggregate(subset)
            summary[mode][group] = stats
            values = [stats[k] for k in ("pages", "gt", "pred", "f1_50", "f1_75",
                                          "fn", "fp", "duplicates", "mean_iou", "share75")]
            cells = ["—" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)
                     for v in values]
            lines.append("|" + "|".join([mode, group] + cells) + "|")
    lines += ["", "## Обучение", "", "|Порядок|Эпох пройдено|Лучшая эпоха|Min val CE|",
              "|---|---:|---:|---:|"]
    for mode in summary:
        history = root / mode / "training_history.json"
        if history.exists():
            epochs = json.loads(history.read_text())
            if epochs:
                best = min(epochs, key=lambda e: e["val_loss"])
                lines.append(f"|{mode}|{epochs[-1]['epoch']}|{best['epoch']}|{best['val_loss']:.5f}|")
    missing = [m for m in MODES if m not in summary]
    lines += ["", "Нет результатов для " + ", ".join(missing) if missing else "Все пять режимов оценены.",
              "", "Дубли входят в FP. IoU и доля ≥75 рассчитаны на TP@0.50.",
              "Сложность определена эвристически. Один сид даёт предварительный результат."]
    (output / f"summary_{checkpoint}.json").write_text(json.dumps(summary, indent=2))
    (output / f"report_{checkpoint}.md").write_text("\n".join(lines) + "\n")
