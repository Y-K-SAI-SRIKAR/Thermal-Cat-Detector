
from pathlib import Path
from collections import Counter
import shutil
import yaml
import math

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "raw" / "animal_detection_thermal"
OUTPUT = ROOT / "dataset" / "processed" / "yolo_v1"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ["train", "valid", "test"]

print("\n========== THERMAL ANIMAL DATASET PREPARATION ==========\n")

if not DATASET.exists():
    raise FileNotFoundError("Roboflow dataset not found!")

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}\n"
        "Back it up or rename it before running preparation again."
    )

# 1. Load Roboflow configuration
yaml_file = DATASET / "data.yaml"

if not yaml_file.exists():
    raise FileNotFoundError("data.yaml not found!")

with open(yaml_file, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config.get("names", [])

if isinstance(names, list):
    CLASS_NAMES = dict(enumerate(names))
elif isinstance(names, dict):
    CLASS_NAMES = {int(k): v for k, v in names.items()}
else:
    raise ValueError("Invalid class names in data.yaml")

print("Classes:", CLASS_NAMES)

# 2. Validate and collect source data before creating output
prepared_data = {}
class_counts = {split: Counter() for split in SPLITS}
image_counts = Counter()
annotation_counts = Counter()

for split in SPLITS:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(
            f"Missing images or labels directory for {split}"
        )

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    labels = {
        p.stem: p
        for p in label_dir.glob("*.txt")
        if p.is_file()
    }

    image_stems = {p.stem for p in images}

    missing_labels = image_stems - set(labels)
    extra_labels = set(labels) - image_stems

    if missing_labels or extra_labels:
        raise ValueError(
            f"{split}: Missing labels={len(missing_labels)}, "
            f"unmatched labels={len(extra_labels)}"
        )

    prepared_data[split] = []

    print(f"\nChecking {split} split...")

    for image_path in images:

        label_path = labels[image_path.stem]
        valid_lines = []

        with open(label_path, "r", encoding="utf-8") as f:
            rows = [line.strip() for line in f if line.strip()]

        for row in rows:

            values = row.split()

            if len(values) != 5:
                raise ValueError(
                    f"Invalid annotation row in {label_path.name}: {row}"
                )

            try:
                class_id = int(values[0])
                xc, yc, width, height = map(float, values[1:])
            except ValueError:
                raise ValueError(
                    f"Invalid annotation values in {label_path.name}"
                )

            if class_id not in CLASS_NAMES:
                raise ValueError(
                    f"Invalid class ID {class_id} in {label_path.name}"
                )

            coordinates = [xc, yc, width, height]

            if (
                not all(math.isfinite(v) for v in coordinates)
                or not all(0 <= v <= 1 for v in coordinates)
                or width <= 0
                or height <= 0
                or xc - width / 2 < 0
                or yc - height / 2 < 0
                or xc + width / 2 > 1
                or yc + height / 2 > 1
            ):
                raise ValueError(
                    f"Invalid bounding box in {label_path.name}: {row}"
                )

            valid_lines.append(
                f"{class_id} {xc:.6f} {yc:.6f} "
                f"{width:.6f} {height:.6f}"
            )

            class_counts[split][class_id] += 1
            annotation_counts[split] += 1

        prepared_data[split].append(
            (image_path, valid_lines)
        )

    print("Images checked:", len(images))
    print("Annotations checked:", annotation_counts[split])

# 3. Create processed dataset only after validation passes
OUTPUT.mkdir(parents=True, exist_ok=True)

for split in SPLITS:

    output_image_dir = OUTPUT / "images" / split
    output_label_dir = OUTPUT / "labels" / split

    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)

    for image_path, valid_lines in prepared_data[split]:

        shutil.copy2(
            image_path,
            output_image_dir / image_path.name
        )

        (output_label_dir / f"{image_path.stem}.txt").write_text(
            "\n".join(valid_lines),
            encoding="utf-8"
        )

        image_counts[split] += 1

# 4. Generate processed data.yaml
yaml_content = {
    "path": OUTPUT.resolve().as_posix(),
    "train": "images/train",
    "val": "images/valid",
    "test": "images/test",
    "nc": len(CLASS_NAMES),
    "names": [CLASS_NAMES[i] for i in sorted(CLASS_NAMES)]
}

output_yaml = OUTPUT / "data.yaml"

with open(output_yaml, "w", encoding="utf-8") as f:
    yaml.safe_dump(yaml_content, f, sort_keys=False)

# 5. Final report
print("\n========== CLASS DISTRIBUTION ==========\n")

for split in SPLITS:

    print(f"\n{split.upper()}")

    for class_id, class_name in CLASS_NAMES.items():
        print(
            f"{class_name}: {class_counts[split][class_id]}"
        )

print("\n========== PREPARATION SUMMARY ==========\n")

for split in SPLITS:
    print(
        f"{split}: images={image_counts[split]}, "
        f"annotations={annotation_counts[split]}"
    )

print("Total images:", sum(image_counts.values()))
print("Total annotations:", sum(annotation_counts.values()))
print("Output directory:", OUTPUT)
print("Dataset YAML:", output_yaml)

print("\nDataset preparation completed successfully!")
