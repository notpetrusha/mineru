"""Permute complete MinerU object tokens without touching coordinates."""
import random

MODES = ("original", "random", "yx", "reading", "xy")


def target(objects):
    return "".join(
        "<|box_start|>" + " ".join(map(str, obj["bbox"])) +
        "<|box_end|><|ref_start|>" + obj["category"] + "<|ref_end|><|rotate_up|>"
        for obj in objects
    )


def orders(record, seed):
    boxes = [o["bbox"] for o in record["objects"]]
    indices = list(range(len(boxes)))

    def yx(i):
        x, y, right, bottom = boxes[i]
        return y, x, bottom, right

    def cuts(ids, axis):
        ordered = sorted(ids, key=lambda i: boxes[i][axis])
        end = boxes[ordered[0]][axis + 2]
        for k, i in enumerate(ordered[1:], 1):
            gap = boxes[i][axis] - end
            if gap > 0:
                yield gap, ordered[:k], ordered[k:]
            end = max(end, boxes[i][axis + 2])

    def walk(ids, reading):
        if len(ids) < 2:
            return ids
        # Reading proxy prefers complete columns. XY chooses the widest gutter.
        choices = [(int(reading and axis == 0), gap, left, right)
                   for axis in (0, 1) for gap, left, right in cuts(ids, axis)]
        if not choices:
            return sorted(ids, key=yx)
        _, _, left, right = max(choices, key=lambda c: c[:2])
        return walk(left, reading) + walk(right, reading)

    shuffled = indices.copy()
    random.Random(f"{seed}/{record['image']}").shuffle(shuffled)
    return dict(original=indices, random=shuffled, yx=sorted(indices, key=yx),
                reading=walk(indices, True), xy=walk(indices, False))


def complex_page(objects):
    # Side-by-side blocks with substantial vertical overlap.
    boxes = [o["bbox"] for o in objects]
    for i, (x, y, r, b) in enumerate(boxes):
        for u, v, s, t in boxes[:i]:
            if (r < u or s < x) and min(b, t) - max(y, v) >= min(b-y, t-v) / 2:
                return True
    return False
