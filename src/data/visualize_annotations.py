
from pathlib import Path
from collections import defaultdict
import random
import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "raw" / "animal_detection_thermal"
OUTPUT_DIR = ROOT / "outputs" / "annotation_samples"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

SAMPLES_PER_CLASS = 5
RANDOM_SEED = 42

print("\n========== THERMAL ANIMAL ANNOTATION VISUALIZATION ==========\n")

if not DATASET.exists():
    raise FileNotFoundError("Roboflow dataset not found!")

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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(RANDOM_SEED)

print("Classes:", CLASS_NAMES)

# 1. Collect annotated images
samples = defaultdict(list)

for split in ["train", "valid", "test"]:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(f"Missing directories for {split}")

    images = {
        p.stem: p
        for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }

    for label_path in label_dir.glob("*.txt"):

        image_path = images.get(label_path.stem)

        if image_path is None:
            continue

        annotations = []

        with open(label_path, "r", encoding="utf-8") as f:

            for line in f:

                row = line.strip().split()

                if len(row) != 5:
                    continue

                try:
                    class_id = int(row[0])
                    xc, yc, width, height = map(float, row[1:])
                except ValueError:
                    continue

                if class_id not in CLASS_NAMES:
                    continue

                annotations.append(
                    (class_id, xc, yc, width, height)
                )

        if annotations:
            for class_id in set(a[0] for a in annotations):
                samples[class_id].append(
                    (split, image_path, annotations)
                )

# 2. Visualize samples
total_saved = 0

for class_id, class_name in CLASS_NAMES.items():

    candidates = samples.get(class_id, [])

    selected = random.sample(
        candidates,
        min(SAMPLES_PER_CLASS, len(candidates))
    )

    print(f"\n{class_name}: {len(candidates)} candidate images")

    for split, image_path, annotations in selected:

        image = cv2.imread(str(image_path))

        if image is None:
            print("Unreadable image:", image_path)
            continue

        image_height, image_width = image.shape[:2]

        for obj_class, xc, yc, width, height in annotations:

            x1 = int((xc - width / 2) * image_width)
            y1 = int((yc - height / 2) * image_height)
            x2 = int((xc + width / 2) * image_width)
            y2 = int((yc + height / 2) * image_height)

            x1 = max(0, min(x1, image_width - 1))
            y1 = max(0, min(y1, image_height - 1))
            x2 = max(0, min(x2, image_width - 1))
            y2 = max(0, min(y2, image_height - 1))

            name = CLASS_NAMES[obj_class]

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                name,
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        output_name = f"{class_name}_{split}_{image_path.stem}.jpg"
        output_path = OUTPUT_DIR / output_name

        cv2.imwrite(str(output_path), image)

        total_saved += 1
        print("Saved:", output_path)

# 3. Final report
print("\n========== VISUALIZATION SUMMARY ==========\n")

for class_id, class_name in CLASS_NAMES.items():
    print(
        f"{class_name}: "
        f"{len(samples.get(class_id, []))} candidate images"
    )

print("Total visualized images:", total_saved)
print("Output directory:", OUTPUT_DIR)

print("\n========== VISUALIZATION COMPLETED ==========\n")
