
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT_DIR / "models" / "thermal_cat_yolov8m.pt"

OUTPUT_DIR = ROOT_DIR / "outputs" / "predictions"


class ThermalAnimalDetector:

    def __init__(self, confidence=0.25, device=None):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        self.model = YOLO(str(MODEL_PATH))
        self.confidence = confidence
        self.device = device

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        print("Thermal Animal Detector loaded successfully!")
        print(f"Model: {MODEL_PATH.name}")
        print(f"Classes: {self.model.names}")

    def get_detections(self, result):

        detections = []

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            coordinates = box.xyxy[0].tolist()

            detections.append({
                "class": self.model.names[class_id],
                "confidence": round(confidence, 4),
                "bounding_box": [round(x, 2) for x in coordinates]
            })

        return detections

    def predict_image(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        results = self.model.predict(
            source=str(image_path),
            conf=self.confidence,
            device=self.device,
            verbose=False
        )

        result = results[0]

        output_path = OUTPUT_DIR / f"{image_path.stem}_detected.jpg"

        success = cv2.imwrite(str(output_path), result.plot())

        if not success:
            raise IOError(f"Unable to save prediction image: {output_path}")

        return {
            "image": image_path.name,
            "detections": self.get_detections(result),
            "total_detections": len(result.boxes),
            "output_image": str(output_path)
        }

    def predict_batch(self, image_directory):

        image_directory = Path(image_directory)

        if not image_directory.is_dir():
            raise NotADirectoryError(image_directory)

        extensions = {
            ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
        }

        images = sorted([
            path for path in image_directory.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
        ])

        results = []

        for image in images:
            results.append(self.predict_image(image))

        return results

    def predict_video(self, video_path):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise ValueError("Unable to open video")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25

        output_path = OUTPUT_DIR / f"{video_path.stem}_detected.mp4"

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            capture.release()
            raise ValueError("Unable to create output video")

        frame_count = 0
        total_detections = 0

        try:
            while True:

                success, frame = capture.read()

                if not success:
                    break

                result = self.model.predict(
                    source=frame,
                    conf=self.confidence,
                    device=self.device,
                    verbose=False
                )[0]

                annotated_frame = result.plot()

                writer.write(annotated_frame)

                frame_count += 1
                total_detections += len(result.boxes)

        finally:
            capture.release()
            writer.release()

        return {
            "video": video_path.name,
            "frames_processed": frame_count,
            "total_detections": total_detections,
            "output_video": str(output_path)
        }
