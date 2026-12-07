
from pathlib import Path
from collections import Counter
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "raw" / "animal_detection_thermal"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ["train", "valid", "test"]

print("\n========== THERMAL ANIMAL DATASET INSPECTION ==========\n")

if not DATASET.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET}")

# 1. Dataset directory structure
print("DATASET LOCATION:")
print(DATASET)

print("\n========== DIRECTORY STRUCTURE ==========\n")

for path in sorted(DATASET.iterdir()):
    print("[DIR]" if path.is_dir() else "[FILE]", path.name)

# 2. Dataset configuration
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

print("\n========== DATASET CONFIGURATION ==========\n")

print("Number of classes:", len(CLASS_NAMES))

for class_id, class_name in CLASS_NAMES.items():
    print(f"{class_id}: {class_name}")

print("Original YAML configuration:")
print(config)

# 3. Split-wise dataset inspection
total_images = 0
total_labels = 0
total_annotations = 0

image_dimensions = Counter()
class_counts = Counter()

for split in SPLITS:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    print(f"\n========== {split.upper()} SPLIT ==========\n")

    if not image_dir.exists() or not label_dir.exists():
        print("Split directories missing!")
        continue

    images = [
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    labels = list(label_dir.glob("*.txt"))

    split_annotations = 0

    print("Image directory:", image_dir)
    print("Label directory:", label_dir)

    print("Images:", len(images))
    print("Label files:", len(labels))

    total_images += len(images)
    total_labels += len(labels)

    # 4. Image dimensions
    for image_path in images:

        try:
            with Image.open(image_path) as img:
                image_dimensions[img.size] += 1
        except Exception:
            print("Unreadable image:", image_path.name)

    # 5. Annotation and class information
    for label_path in labels:

        with open(label_path, "r", encoding="utf-8") as f:

            for line in f:

                row = line.strip().split()

                if len(row) != 5:
                    continue

                try:
                    class_id = int(row[0])
                except ValueError:
                    continue

                class_counts[class_id] += 1
                split_annotations += 1

    total_annotations += split_annotations

    print("Annotations:", split_annotations)

    print("\nSample images:")

    for image_path in images[:5]:
        print(" ", image_path.name)

    print("\nSample label files:")

    for label_path in labels[:5]:
        print(" ", label_path.name)

# 6. Image information
print("\n========== IMAGE INFORMATION ==========\n")

print("Total images:", total_images)
print("Total label files:", total_labels)
print("Image dimensions:", dict(image_dimensions))

# 7. Class distribution
print("\n========== CLASS DISTRIBUTION ==========\n")

for class_id, class_name in CLASS_NAMES.items():
    print(f"{class_id} - {class_name}: {class_counts[class_id]}")

print("Total annotations:", total_annotations)

# 8. Final summary
print("\n========== INSPECTION SUMMARY ==========\n")

for split in SPLITS:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    if image_dir.exists() and label_dir.exists():
        image_count = sum(
            1 for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        label_count = sum(1 for p in label_dir.glob("*.txt"))

        print(
            f"{split}: "
            f"{image_count} images, "
            f"{label_count} label files"
        )

print("\nTotal images:", total_images)
print("Total annotations:", total_annotations)

print("\n========== INSPECTION COMPLETED ==========\n")
