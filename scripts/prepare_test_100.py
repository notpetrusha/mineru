"""Run python3 scripts/prepare_test_100.py from the repository with Pillow installed."""
from pathlib import Path
from zipfile import ZipFile

from convert_yolo_to_mineru import PROJECT_ROOT, SPLITS_DIR, process_split

NAMES = ("Caption", "Formula", "List-item", "Page-footer", "Picture",
         "Section-header", "Table", "Text", "Title", "Titile-Page-Text")


def main():
    root = PROJECT_ROOT / "data/test_100"
    images = root / "images"
    labels = root / "labels"
    paths = []
    removed = total = 0
    with ZipFile(PROJECT_ROOT / "test_100.zip") as archive:
        names = archive.read("obj.names").decode().splitlines()
        members = [line.removeprefix("data/") for line in
                   archive.read("train.txt").decode().splitlines()]
        if len(members) != 100 or len({Path(m).name for m in members}) != 100:
            raise ValueError("Expected 100 unique pages")
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for member in members:
            image = images / Path(member).name
            rows = []
            for line in archive.read(str(Path(member).with_suffix(".txt"))).decode().splitlines():
                index, coords = line.split(maxsplit=1)
                name = names[int(index)]
                if name == "Listing":
                    removed += 1
                    continue
                rows.append(f"{NAMES.index(name)} {coords}\n")
            total += len(rows)
            image.write_bytes(archive.read(member))
            (labels / image.with_suffix(".txt").name).write_text("".join(rows))
            paths.append(image.relative_to(PROJECT_ROOT))

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    (SPLITS_DIR / "test.txt").write_text("".join(f"{p}\n" for p in paths))
    # YOLO resolves ./ entries relative to the list file.
    (root / "test.txt").write_text("".join(f"./images/{p.name}\n" for p in paths))
    (root / "data.yaml").write_text(
        "train: null\nval: test.txt\ntest: test.txt\nnames:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
    )
    print(f"Removed {removed} Listing boxes, kept {total} boxes")
    process_split("test", 0, labels_dir=labels)


if __name__ == "__main__":
    main()
