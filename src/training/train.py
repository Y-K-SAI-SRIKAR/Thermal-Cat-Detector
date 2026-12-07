
from pathlib import Path
from shutil import copy2
from multiprocessing import freeze_support

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "processed" / "yolo_v1" / "data.yaml"
PRETRAINED_MODEL = "yolov8m.pt"

OUTPUT_DIR = ROOT / "outputs" / "training"
MODEL_DIR = ROOT / "models"

RUN_NAME = "yolov8m_cat"


def main():

    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset configuration not found: {DATASET}")

    print("Loading YOLOv8m pretrained model...")

    model = YOLO(PRETRAINED_MODEL)

    print("Starting YOLOv8m training...")
    print(f"Dataset: {DATASET}")
    print("Device: NVIDIA GPU")
    print("Classes: cat")

    model.train(
        data=str(DATASET),
        epochs=20,
        imgsz=640,
        batch=5,
        device=0,
        workers=0,
        patience=8,
        pretrained=True,
        optimizer="auto",
        amp=True,
        cache=False,
        seed=42,
        deterministic=True,
        close_mosaic=10,
        save=True,
        plots=True,
        val=True,
        project=str(OUTPUT_DIR),
        name=RUN_NAME,
        exist_ok=True
    )

    print("\nTraining completed!")

    best_weights = OUTPUT_DIR / RUN_NAME / "weights" / "best.pt"

    if not best_weights.exists():
        raise FileNotFoundError("Best model weights were not generated.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    final_model = MODEL_DIR / "thermal_cat_yolov8m.pt"

    copy2(best_weights, final_model)

    print(f"\nBest model saved at: {final_model}")


if __name__ == "__main__":
    freeze_support()
    main()
