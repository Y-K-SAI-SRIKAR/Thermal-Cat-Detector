
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "processed" / "yolo_v1" / "data.yaml"
MODEL = ROOT / "models" / "thermal_cat_yolov8m.pt"

OUTPUT_DIR = ROOT / "outputs" / "evaluation"
RUN_NAME = "yolov8m_cat_test"


def main():

    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset configuration not found: {DATASET}")

    if not MODEL.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL}. Run train.py first.")

    print("Loading trained YOLOv8m model...")

    model = YOLO(str(MODEL))

    print("Starting model evaluation on test dataset...")

    results = model.val(
        data=str(DATASET),
        split="test",
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        plots=True,
        save_json=True,
        project=str(OUTPUT_DIR),
        name=RUN_NAME,
        exist_ok=True
    )

    print("\n========== MODEL EVALUATION RESULTS ==========")

    print(f"mAP50:       {results.box.map50:.4f}")
    print(f"mAP50-95:    {results.box.map:.4f}")
    print(f"Precision:   {results.box.mp:.4f}")
    print(f"Recall:      {results.box.mr:.4f}")

    print("\n========== EVALUATION PLOTS ==========")

    result_dir = OUTPUT_DIR / RUN_NAME

    plots = [
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxPR_curve.png",
        "BoxF1_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png"
    ]

    for plot in plots:
        plot_path = result_dir / plot

        if plot_path.exists():
            print(f"[SAVED] {plot}")
        else:
            print(f"[NOT FOUND] {plot}")

    print("\nEvaluation completed!")
    print(f"Results saved at: {result_dir}")


if __name__ == "__main__":
    main()
