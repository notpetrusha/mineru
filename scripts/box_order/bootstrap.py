"""Exact paired document bootstrap for the B5 test set."""
import argparse
import json
import logging
import math
import re
import statistics
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

PAIRS = (
    ("original", "yx"),
    ("original", "reading"),
    ("original", "xy"),
    ("yx", "xy"),
    ("random", "yx"),
    ("random", "reading"),
    ("random", "xy"),
    ("reading", "xy"),
)
SEEDS = (42, 43, 44)
LOG = logging.getLogger("box_order.bootstrap")


def document(page):
    match = re.fullmatch(r"[0-9]{6}_(.+)_page_[0-9]+", page)
    if not match:
        raise ValueError(f"Unknown test page format: {page}")
    return match[1]


def load(root, checkpoint, matched=False):
    reference = dataset = None
    data = {}
    for seed in SEEDS:
        folder = root / ("s42_matched" if matched and seed == 42 else f"s{seed}")
        if matched and json.loads((folder / "manifest.json").read_text()).get("validation_order") != "matched":
            raise ValueError(f"Expected matched validation in {folder}")
        if json.loads((folder / "manifest.json").read_text())["seed"] != seed:
            raise ValueError(f"Training seed mismatch in {folder}")
        folder /= "test"
        meta = json.loads((folder / "dataset.json").read_text())
        signature = (meta["sha256"], meta["pages"], meta["boxes"])
        if dataset is not None and dataset != signature:
            raise ValueError(f"Different test dataset in {folder}")
        dataset = signature
        for mode in sorted(set(m for pair in PAIRS for m in pair)):
            path = folder / mode / "evaluation" / checkpoint / "b5_pages.json"
            truth = {}
            totals = {}
            for row in json.loads(path.read_text()):
                page, counts = row["page"], row["counts"]
                gt, pred, tp = (counts[k] for k in ("gt", "pred", "tp75"))
                if (page in truth or any(type(x) is not int for x in (gt, pred, tp))
                        or not 0 <= tp <= min(gt, pred)):
                    raise ValueError(f"Duplicate page or invalid counts: {path} {page}")
                truth[page] = gt
                doc = document(page)
                num, den = totals.get(doc, (0, 0))
                totals[doc] = num + 2 * tp, den + gt + pred
            if (len(truth) != meta["pages"] or sum(truth.values()) != meta["boxes"]
                    or (reference is not None and reference != truth)):
                raise ValueError(f"Page IDs or GT mismatch: {path}")
            reference = truth
            if any(den == 0 for _, den in totals.values()):
                raise ValueError(f"Undefined F1 for some bootstrap samples: {path}")
            data[seed, mode] = [totals[d] for d in sorted(totals)]
            LOG.info("%s pages=%d micro_F1@0.75=%.8f", path, len(truth),
                     micro(data[seed, mode], range(len(totals))))
    sizes = Counter(map(document, reference))
    if len(sizes) != 9:
        raise ValueError(f"Expected nine B5 test documents, got {sizes}")
    return data, dict(sorted(sizes.items())), dataset[0]


def micro(totals, draw):
    numerator = denominator = 0
    for i in draw:
        num, den = totals[i]
        numerator += num
        denominator += den
    return numerator / denominator


def samples(n):
    # Each sorted draw represents n! / product(k_i!) ordered draws.
    for draw in combinations_with_replacement(range(n), n):
        divisor = math.prod(math.factorial(k) for k in Counter(draw).values())
        yield draw, math.factorial(n) // divisor


def interval(weighted, total):
    cumulative = 0
    bounds = []
    for value, weight in sorted(weighted):
        cumulative += weight
        # Inverse empirical CDF at 1/40 and 39/40, without rank rounding.
        while len(bounds) < 2 and 40 * cumulative >= (1, 39)[len(bounds)] * total:
            bounds.append(value)
    if cumulative != total:
        raise ValueError("Incomplete bootstrap distribution")
    return bounds


def estimates(data, draw):
    scores = {key: micro(rows, draw) for key, rows in data.items()}
    for a, b in PAIRS:
        yield [scores[s, b] - scores[s, a] for s in SEEDS]


def evaluate(data, n):
    observed = list(estimates(data, range(n)))
    distributions = [[] for _ in PAIRS]
    for draw, weight in samples(n):
        for dist, deltas in zip(distributions, estimates(data, draw)):
            dist.append((math.fsum(deltas) / len(SEEDS), weight))
    results = {}
    for (a, b), values, dist in zip(PAIRS, observed, distributions):
        name = f"{b} − {a}"
        results[name] = dict(by_seed=dict(zip(SEEDS, values)), delta=statistics.mean(values),
                             seed_sd=statistics.stdev(values), ci95=interval(dist, n**n))
        LOG.info("%s %s", name, results[name])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/box_order"))
    parser.add_argument("--checkpoint", choices=("final", "best"), default="final")
    parser.add_argument("--matched", action="store_true", help="Use s42_matched for best")
    args = parser.parse_args()
    if args.matched and args.checkpoint != "best":
        parser.error("--matched requires --checkpoint best")
    label = args.checkpoint + ("_matched" if args.matched else "")
    base = args.root / f"bootstrap_{label}"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(base.with_suffix(".log"))])
    try:
        LOG.info("Starting paired document bootstrap: %s", args)
        data, sizes, sha = load(args.root, args.checkpoint, args.matched)
        n = len(sizes)
        LOG.info("Documents=%s ordered draws=%d", sizes, n**n)
        results = evaluate(data, n)
        record = dict(checkpoint=args.checkpoint, dataset_sha256=sha, pages_by_document=sizes,
                      metric="micro F1@0.75", method="paired document percentile, fixed seed mean",
                      ordered_draws=n**n, multisets=math.comb(2*n-1, n), comparisons=results)
        if args.matched:
            record["series"] = ["s42_matched", "s43", "s44"]
        lines = [f"# Б5 · test · {label} · Δ micro F1@0.75", "",
                 "Разности в процентных пунктах. Плюс означает преимущество первого в строке.", "",
                 "|Разность|s42|s43|s44|Среднее|SD по сидам|95% ДИ среднего эффекта|",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for name, row in results.items():
            individual = "|".join(f"{100*x:+.3f}" for x in row["by_seed"].values())
            lo, hi = row["ci95"]
            lines.append(f"|{name}|{individual}|{100*row['delta']:+.3f}|{100*row['seed_sd']:.3f}|"
                         f"[{100*lo:+.3f}, {100*hi:+.3f}]|")
        lines += ["", f"Страниц по документам в порядке ID — {list(sizes.values())}.",
                  "Парный процентильный bootstrap по 9 документам при фиксированных моделях. "
                  "Мало документов, размеры неравны, поэтому границы могут быть нестабильны "
                  "и фактическое покрытие может отличаться от 95%. Интервалы без поправки "
                  "на множественные сравнения. SD разностей отражает вариацию обучения "
                  "и не доказывает значимость на новых документах."]
        base.with_suffix(".json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        base.with_suffix(".md").write_text("\n".join(lines) + "\n")
        LOG.info("Saved %s.md and .json", base)
    except Exception:
        LOG.exception("Bootstrap failed")
        raise


if __name__ == "__main__":
    main()
