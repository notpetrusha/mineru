"""Decode complete MinerU boxes independently of separators between them."""
import re

CATEGORIES = [
    "caption",
    "equation",
    "list_item",
    "page_number",
    "image",
    "paragraph_title",
    "table",
    "text",
    "title",
    "doc_title",
]

CATEGORY_MAPPING = {
    "image_caption": "caption",
    "table_caption": "caption",
    "caption": "caption",
}

LAYOUT_PATTERN = re.compile(
    r"<\|box_start\|>(\d+)\s+(\d+)\s+(\d+)\s+(\d+)"
    r"<\|box_end\|><\|ref_start\|>(\w+?)<\|ref_end\|>"
    r"(?:(<\|rotate_(?:up|right|down|left)\|>))?"
)


def parse_prediction(raw_text):
    predictions = []

    for match in LAYOUT_PATTERN.finditer(raw_text):
        x1, y1, x2, y2 = map(
            int,
            match.group(1, 2, 3, 4),
        )

        raw_category = match.group(5).lower()
        rotation = match.group(6)

        category = CATEGORY_MAPPING.get(
            raw_category,
            raw_category,
        )

        if category == "unknown":
            category = "image"

        if category == "inline_formula":
            continue

        if category not in CATEGORIES:
            continue

        if any(
            coord < 0 or coord > 1000
            for coord in (x1, y1, x2, y2)
        ):
            continue

        # Normalize coordinate order.
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))

        if x1 == x2 or y1 == y2:
            continue

        predictions.append({
            "bbox": [x1, y1, x2, y2],
            "category": category,
            "raw_category": raw_category,
            "rotation": rotation,
        })

    return predictions
