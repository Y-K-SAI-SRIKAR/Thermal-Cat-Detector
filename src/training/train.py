
from ultralytics import YOLO
from multiprocessing import freeze_support


def main():
    print("Loading YOLOv8m pretrained model...")

    model = YOLO("yolov8m.pt")

    print("Starting full training...")

    results = model.train(
        data="dataset/processed/yolo_v1/data.yaml",
        epochs=25,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        patience=8,
        save=True,
        plots=True,
        project=r"E:\PROJ CONTRIB - VISWAKARMA AWARDS\ThermalAnimal Detector\outputs\training",
        name="yolov8m_full",
        exist_ok=True
    )

    print("Full training completed!")


if __name__ == "__main__":
    freeze_support()
    main()
