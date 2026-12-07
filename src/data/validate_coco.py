
from pathlib import Path
from collections import Counter
from PIL import Image
import yaml
import math

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset" / "raw" / "animal_detection_thermal"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ["train", "valid", "test"]

print("\n========== THERMAL ANIMAL DATASET VALIDATION ==========\n")

if not DATASET.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET}")

# 1. Load data.yaml
yaml_file = DATASET / "data.yaml"

if not yaml_file.exists():
    raise FileNotFoundError("data.yaml not found in dataset root!")

with open(yaml_file, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config.get("names", [])

if isinstance(names, list):
    CLASS_NAMES = dict(enumerate(names))
elif isinstance(names, dict):
    CLASS_NAMES = {int(k): v for k, v in names.items()}
else:
    raise ValueError("Invalid class names in data.yaml")

print("Dataset:", DATASET)
print("Classes:", CLASS_NAMES)

# 2. Initialize statistics
total_images = 0
total_labels = 0
total_annotations = 0
valid_annotations = 0

missing_labels = 0
missing_images = 0
invalid_rows = 0
invalid_boxes = 0
invalid_classes = 0
unreadable_images = 0
empty_label_files = 0

class_counts = Counter()
image_dimensions = Counter()

# 3. Validate each split
for split in SPLITS:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    print(f"\n========== {split.upper()} SPLIT ==========\n")

    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")

    if not label_dir.exists():
        raise FileNotFoundError(f"Missing label directory: {label_dir}")

    images = {
        p.stem: p
        for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }

    labels = {
        p.stem: p
        for p in label_dir.glob("*.txt")
        if p.is_file()
    }

    total_images += len(images)
    total_labels += len(labels)

    matched = set(images) & set(labels)
    missing = set(images) - set(labels)
    extra = set(labels) - set(images)

    missing_labels += len(missing)
    missing_images += len(extra)

    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Matched pairs:", len(matched))
    print("Images without labels:", len(missing))
    print("Labels without images:", len(extra))

    # 4. Check image readability and dimensions
    for image_path in images.values():
        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                image_dimensions[img.size] += 1

        except Exception:
            unreadable_images += 1
            print("Unreadable image:", image_path.name)

    # 5. Validate YOLO annotations
    split_annotations = 0

    for label_path in labels.values():

        with open(label_path, "r", encoding="utf-8") as f:
            rows = [line.strip() for line in f if line.strip()]

        if not rows:
            empty_label_files += 1
            continue

        for row in rows:

            values = row.split()

            if len(values) != 5:
                invalid_rows += 1
                continue

            try:
                class_id = int(values[0])
                xc, yc, width, height = map(float, values[1:])

            except ValueError:
                invalid_rows += 1
                continue

            total_annotations += 1
            split_annotations += 1

            if class_id not in CLASS_NAMES:
                invalid_classes += 1
                continue

            class_counts[class_id] += 1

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
                invalid_boxes += 1
                continue

            valid_annotations += 1

    print("Annotations:", split_annotations)

# 6. Final report
print("\n========== IMAGE VALIDATION ==========\n")

print("Total images:", total_images)
print("Total label files:", total_labels)
print("Images without labels:", missing_labels)
print("Labels without images:", missing_images)
print("Unreadable images:", unreadable_images)
print("Image dimensions:", dict(image_dimensions))
print("Empty label files:", empty_label_files)

print("\n========== ANNOTATION VALIDATION ==========\n")

print("Total annotations:", total_annotations)
print("Valid annotations:", valid_annotations)
print("Invalid rows:", invalid_rows)
print("Invalid bounding boxes:", invalid_boxes)
print("Invalid class IDs:", invalid_classes)

print("\n========== CLASS DISTRIBUTION ==========\n")

for class_id, class_name in CLASS_NAMES.items():
    print(f"{class_id} - {class_name}: {class_counts[class_id]}")

# 7. Final status
print("\n========== FINAL RESULT ==========\n")

issues = (
    missing_labels
    + missing_images
    + invalid_rows
    + invalid_boxes
    + invalid_classes
    + unreadable_images
)

if total_images > 0 and issues == 0:
    print("SUCCESS: Dataset validation passed.")
else:
    print("WARNING: Dataset validation issues detected.")

print("\n========== VALIDATION COMPLETED ==========\n")
