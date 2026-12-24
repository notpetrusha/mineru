import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "mineru_layout"

# Class IDs after removing Figure, Footnote and Page-header.
CLASS_MAP = {
    0: "caption",
    1: "equation",
    2: "list_item",
    3: "page_number",
    4: "image",
    5: "paragraph_title",
    6: "table",
    7: "text",
    8: "title",
    9: "doc_title",
}

COLORS = [
    (230, 70, 70),
    (70, 130, 230),
    (70, 180, 100),
    (220, 150, 40),
    (160, 90, 210),
    (40, 170, 180),
    (210, 90, 150),
    (120, 150, 60),
    (100, 100, 220),
    (180, 120, 60),
]

IMAGE_SIZE = (1036, 1036)


def read_annotations(label_path):
    objects = []

    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue

        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO line in {label_path}:{line_number}: {line}")

        class_id = int(parts[0])
        if class_id not in CLASS_MAP:
            raise ValueError(f"Unknown class ID {class_id} in {label_path}")

        xc, yc, width, height = map(float, parts[1:])

        # YOLO normalized center coordinates -> MinerU [0, 1000].
        x1 = round((xc - width / 2) * 1000)
        y1 = round((yc - height / 2) * 1000)
        x2 = round((xc + width / 2) * 1000)
        y2 = round((yc + height / 2) * 1000)

        bbox = [
            max(0, min(1000, x1)),
            max(0, min(1000, y1)),
            max(0, min(1000, x2)),
            max(0, min(1000, y2)),
        ]

        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"Invalid bbox in {label_path}:{line_number}: {bbox}")

        objects.append(
            {
                "class_id": class_id,
                "category": CLASS_MAP[class_id],
                "bbox": bbox,
            }
        )

    return objects


def make_target(objects):
    records = []

    for obj in objects:
        x1, y1, x2, y2 = obj["bbox"]
        category = obj["category"]

        records.append(
            f"<|box_start|>{x1} {y1} {x2} {y2}<|box_end|>"
            f"<|ref_start|>{category}<|ref_end|>"
            f"<|rotate_up|>"
        )

    return "".join(records)


def select_pages(paths, limit, labels_dir=None):
    """Greedy selection to cover as many classes as possible."""
    if limit <= 0 or limit >= len(paths):
        return paths

    candidates = []

    for image_path in paths:
        label_path = image_path.with_suffix(".txt")
        if labels_dir is not None:
            label_path = labels_dir / label_path.name
        objects = read_annotations(label_path)
        classes = {obj["class_id"] for obj in objects}
        candidates.append((image_path, classes, len(objects)))

    selected = []
    covered_classes = set()
    remaining = candidates.copy()

    while remaining and len(selected) < limit:
        best = max(
            remaining,
            key=lambda item: (
                len(item[1] - covered_classes),
                len(item[1]),
                item[2],
            ),
        )

        selected.append(best[0])
        covered_classes.update(best[1])
        remaining.remove(best)

    return selected


def process_split(split_name, limit, labels_dir=None):
    split_file = SPLITS_DIR / f"{split_name}.txt"

    paths = [
        Path(line.strip())
        for line in split_file.read_text().splitlines()
        if line.strip()
    ]

    # Split paths are relative to the project root.
    paths = [path if path.is_absolute() else PROJECT_ROOT / path for path in paths]

    selected_paths = select_pages(paths, limit, labels_dir)

    split_output = OUTPUT_DIR / split_name
    images_dir = split_output / "images"
    overlays_dir = split_output / "overlays"

    images_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = split_output / "annotations.jsonl"
    total_objects = 0
    all_classes = set()

    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        for image_path in selected_paths:
            label_path = image_path.with_suffix(".txt")
            if labels_dir is not None:
                label_path = labels_dir / label_path.name

            with Image.open(image_path) as source:
                original_width, original_height = source.size
                resized = source.convert("RGB").resize(
                    IMAGE_SIZE, Image.Resampling.BICUBIC
                )

            objects = read_annotations(label_path)
            target = make_target(objects)

            image_name = image_path.name
            resized_path = images_dir / image_name
            overlay_path = overlays_dir / image_name

            resized.save(resized_path)

            # Draw boxes on the same 1036x1036 image used for the target.
            overlay = resized.copy()
            draw = ImageDraw.Draw(overlay)

            for obj in objects:
                x1, y1, x2, y2 = obj["bbox"]
                category = obj["category"]
                color = COLORS[obj["class_id"]]

                # Convert MinerU coordinates back to image pixels.
                pixel_box = [
                    round(x1 * IMAGE_SIZE[0] / 1000),
                    round(y1 * IMAGE_SIZE[1] / 1000),
                    round(x2 * IMAGE_SIZE[0] / 1000),
                    round(y2 * IMAGE_SIZE[1] / 1000),
                ]

                draw.rectangle(pixel_box, outline=color, width=2)
                draw.text(
                    (pixel_box[0] + 2, pixel_box[1] + 2),
                    category,
                    fill=color,
                )

            overlay.save(overlay_path)

            record = {
                "image": str(resized_path.relative_to(split_output)),
                "prompt": "Layout Detection:",
                "target": target,
                "objects": objects,
                "original_size": [original_width, original_height],
            }

            jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")

            total_objects += len(objects)
            all_classes.update(obj["class_id"] for obj in objects)

            print(
                f"{image_name}: {len(objects)} objects, "
                f"classes={sorted({obj['category'] for obj in objects})}"
            )

    print(f"\n{split_name.upper()}:")
    print(f"  Pages: {len(selected_paths)}")
    print(f"  Objects: {total_objects}")
    print(f"  Classes: {sorted(CLASS_MAP[c] for c in all_classes)}")
    print(f"  JSONL: {jsonl_path}")
    print(f"  Images: {images_dir}")
    print(f"  Overlays: {overlays_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["train", "val", "both"],
        default="both",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Pages per split; use 0 to process all pages.",
    )
    args = parser.parse_args()

    splits = ["train", "val"] if args.split == "both" else [args.split]

    for split_name in splits:
        process_split(split_name, args.limit)


if __name__ == "__main__":
    main()
