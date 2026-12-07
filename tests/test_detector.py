
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.detector import ThermalAnimalDetector


def main():

    # Initialize detector
    detector = ThermalAnimalDetector(confidence=0.25)

    # Select one image from the test dataset
    test_dir = PROJECT_ROOT / "dataset" / "processed" / "yolo_v1" / "images" / "test"

    images = list(test_dir.glob("*.jpg"))

    if not images:
        raise FileNotFoundError(f"No test images found in: {test_dir}")

    image_path = images[0]

    print("\nTesting image:", image_path.name)

    # Perform detection
    result = detector.predict_image(image_path)

    print("\n========== DETECTION RESULTS ==========")
    print("Image:", result["image"])
    print("Total detections:", result["total_detections"])

    for detection in result["detections"]:
        print(detection)

    print("\nAnnotated image:", result["output_image"])


if __name__ == "__main__":
    main()
