from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "data/raw/800_img_docs_yolo/obj_train_data/"
    / "yolo_fixed_for_cvat/obj_Train_data"
)

NAMES_FILE = PROJECT_ROOT / "data/raw/800_img_docs_yolo/obj.names"
OUTPUT_DIR = PROJECT_ROOT / "data/splits"

VAL_FRAC = 0.20
N_VAL_DOCS = 2

# Load class names
class_names = [
    line.strip() for line in NAMES_FILE.read_text().splitlines() if line.strip()
]

# Collect images and annotations by document
docs = defaultdict(list)
pattern = re.compile(r"^(\d+)_vlm_response__page_")

for image_path in sorted(DATA_DIR.glob("*.png")):
    match = pattern.match(image_path.stem)

    if not match:
        raise ValueError(f"Cannot extract document ID: {image_path.name}")

    doc_id = match.group(1)
    label_path = image_path.with_suffix(".txt")

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    docs[doc_id].append((image_path, label_path))

# Collect statistics
doc_objects = {}
doc_class_images = {}

for doc_id, pairs in docs.items():
    object_counts = Counter()
    image_counts = Counter()

    for image_path, label_path in pairs:
        present_classes = set()

        for line in label_path.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue

            class_id = int(parts[0])

            if not 0 <= class_id < len(class_names):
                raise ValueError(f"Invalid class ID {class_id}: {label_path}")

            object_counts[class_id] += 1
            present_classes.add(class_id)

        for class_id in present_classes:
            image_counts[class_id] += 1

    doc_objects[doc_id] = object_counts
    doc_class_images[doc_id] = image_counts

total_images = sum(len(pairs) for pairs in docs.values())

total_objects = Counter()
for counts in doc_objects.values():
    total_objects.update(counts)

# Classes present in at least two documents
classes_in_multiple_docs = [
    c
    for c in range(len(class_names))
    if sum(doc_class_images[d][c] > 0 for d in docs) >= 2
]

# Search all combinations of validation documents
candidates = []

for val_docs in combinations(sorted(docs), N_VAL_DOCS):
    val_images = sum(len(docs[d]) for d in val_docs)
    page_fraction = val_images / total_images

    class_errors = []

    for c in classes_in_multiple_docs:
        total = total_objects[c]

        if total == 0:
            continue

        val_count = sum(doc_objects[d][c] for d in val_docs)
        class_fraction = val_count / total

        class_errors.append(abs(class_fraction - VAL_FRAC))

    class_error = sum(class_errors) / len(class_errors) if class_errors else 0

    # Balance page count and class distribution
    score = abs(page_fraction - VAL_FRAC) + class_error

    candidates.append((score, val_docs, page_fraction))

score, val_docs, page_fraction = min(candidates)

train_docs = set(docs) - set(val_docs)

# Print document statistics
print(f"Documents: {len(docs)}")
print(f"Images: {total_images}")
print(f"Classes: {len(class_names)}")

print("\nPages per document:")
for doc_id in sorted(docs):
    split = "VAL" if doc_id in val_docs else "TRAIN"
    print(f"{doc_id}: {len(docs[doc_id]):4d} [{split}]")

print("\nSelected validation documents:", ", ".join(val_docs))
print(f"Train pages: {total_images - sum(len(docs[d]) for d in val_docs)}")
print(f"Val pages: {sum(len(docs[d]) for d in val_docs)}")
print(f"Actual validation fraction: {page_fraction:.1%}")

# Class distribution
print("\nClass distribution:")
print(f"{'Class':<22}{'Total':>8}{'Train':>8}{'Val':>8}")

for c, name in enumerate(class_names):
    val_count = sum(doc_objects[d][c] for d in val_docs)
    train_count = sum(doc_objects[d][c] for d in train_docs)

    print(f"{name:<22}{total_objects[c]:>8}" f"{train_count:>8}{val_count:>8}")

# Save split files
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_pairs = sorted(pair for d in train_docs for pair in docs[d])

val_pairs = sorted(pair for d in val_docs for pair in docs[d])

for filename, pairs in [
    ("train.txt", train_pairs),
    ("val.txt", val_pairs),
]:
    lines = [str(image.relative_to(PROJECT_ROOT)) for image, _ in pairs]

    (OUTPUT_DIR / filename).write_text("\n".join(lines) + "\n")

print(f"\nSaved splits to: {OUTPUT_DIR}")
