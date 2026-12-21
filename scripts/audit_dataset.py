from pathlib import Path
from collections import Counter

ROOT = Path("data/raw/800_img_docs_yolo")

images = {p.stem: p for p in ROOT.rglob("*") if p.suffix.lower() == ".png"}

labels = {p.stem: p for p in ROOT.rglob("*.txt")}

image_stems = set(images)
label_stems = set(labels)

print(f"Images: {len(images)}")
print(f"Labels: {len(labels)}")

print(f"\nImages without labels: {len(image_stems - label_stems)}")
for stem in sorted(image_stems - label_stems)[:20]:
    print(" ", images[stem])

print(f"\nLabels without images: {len(label_stems - image_stems)}")
for stem in sorted(label_stems - image_stems)[:20]:
    print(" ", labels[stem])

matched = image_stems & label_stems
empty_labels = [stem for stem in matched if not labels[stem].read_text().strip()]

print(f"\nMatched pairs: {len(matched)}")
print(f"Empty annotations: {len(empty_labels)}")
