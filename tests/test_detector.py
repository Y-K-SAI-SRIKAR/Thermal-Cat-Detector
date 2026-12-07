
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.detector import ThermalAnimalDetector


def main():

    print("Initializing Thermal Animal Detector...")

    detector = ThermalAnimalDetector(confidence=0.25, device=0)

    test_dir = (
        PROJECT_ROOT
        / "dataset"
        / "processed"
        / "yolo_v1"
        / "images"
        / "test"
    )

    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    images = sorted([
        path for path in test_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    ])

    if not images:
        raise FileNotFoundError(f"No test images found in: {test_dir}")

    image_path = images[0]

    print("\nTesting image:", image_path.name)

    result = detector.predict_image(image_path)

    print("\n========== DETECTION RESULTS ==========")

    print("Image:", result["image"])
    print("Total detections:", result["total_detections"])

    for detection in result["detections"]:
        print(detection)

    print("\nAnnotated image:", result["output_image"])

    print("\nInference test completed successfully!")


if __name__ == "__main__":
    main()
