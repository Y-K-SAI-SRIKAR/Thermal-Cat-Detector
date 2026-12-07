
import sys
import shutil
import uuid
from typing import List
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi.openapi.utils import get_openapi
from fastapi.responses import StreamingResponse
import cv2

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.detector import ThermalAnimalDetector

from api.schemas import (
    Detection,
    PredictionResponse,
    HealthResponse,
    ModelInfoResponse
)


detector = None

TEMP_DIR = PROJECT_ROOT / "outputs" / "api_uploads"
TEMP_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector

    detector = ThermalAnimalDetector(confidence=0.25)
    yield
    detector = None


app = FastAPI(
    title="Thermal Animal Detector API",
    description="YOLOv8m-based thermal wildlife detection system",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "message": "Thermal Animal Detector API",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "healthy" if detector else "unavailable",
        "model_loaded": detector is not None,
        "model_name": "YOLOv8m"
    }


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "model_name": "Thermal Animal Detector",
        "architecture": "YOLOv8m",
        "classes": list(detector.model.names.values()),
        "confidence_threshold": detector.confidence
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):

    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(status_code=400, detail="Unsupported image format")

    temp_path = TEMP_DIR / f"{uuid.uuid4().hex}{extension}"

    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = detector.predict_image(temp_path)

        return {
            "filename": file.filename,
            "total_detections": result["total_detections"],
            "detections": [
                {
                    "class_name": item["class"],
                    "confidence": item["confidence"],
                    "bounding_box": item["bounding_box"]
                }
                for item in result["detections"]
            ],
            "output_image": result["output_image"]
        }

    finally:
        temp_path.unlink(missing_ok=True)



@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):

    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = []
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    for file in files:

        extension = Path(file.filename or "").suffix.lower()

        if extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format: {file.filename}"
            )

        temp_path = TEMP_DIR / f"{uuid.uuid4().hex}{extension}"

        try:
            with temp_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            result = detector.predict_image(temp_path)

            results.append({
                "filename": file.filename,
                "total_detections": result["total_detections"],
                "detections": [
                    {
                        "class_name": item["class"],
                        "confidence": item["confidence"],
                        "bounding_box": item["bounding_box"]
                    }
                    for item in result["detections"]
                ],
                "output_image": result["output_image"]
            })

        finally:
            temp_path.unlink(missing_ok=True)
            await file.close()

    return {
        "total_images": len(results),
        "results": results
    }



@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):

    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    extension = Path(file.filename or "").suffix.lower()

    if extension not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    temp_path = TEMP_DIR / f"{uuid.uuid4().hex}{extension}"

    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = detector.predict_video(temp_path)

        return {
            "filename": file.filename,
            "frames_processed": result["frames_processed"],
            "total_detections": result["total_detections"],
            "output_video": result["output_video"]
        }

    finally:
        temp_path.unlink(missing_ok=True)


@app.get("/predictions/{filename}")
def get_prediction(filename: str):

    output_path = (PROJECT_ROOT / "outputs" / "predictions" / filename).resolve()
    predictions_dir = (PROJECT_ROOT / "outputs" / "predictions").resolve()

    if predictions_dir not in output_path.parents or not output_path.is_file():
        raise HTTPException(status_code=404, detail="Prediction not found")

    return FileResponse(output_path)


def custom_openapi():

    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes
    )

    # Use OpenAPI 3.0 format for Swagger file uploads
    schema["openapi"] = "3.0.3"

    components = schema.get("components", {}).get("schemas", {})

    for component in components.values():

        properties = component.get("properties", {})

        for prop in properties.values():

            # Fix single-file uploads
            if prop.get("contentMediaType") == "application/octet-stream":
                prop.pop("contentMediaType", None)
                prop["format"] = "binary"

            # Fix multiple-file uploads
            items = prop.get("items", {})

            if items.get("contentMediaType") == "application/octet-stream":
                items.pop("contentMediaType", None)
                items["format"] = "binary"

    app.openapi_schema = schema

    return app.openapi_schema


app.openapi = custom_openapi
@app.get("/predict/webcam")
def predict_webcam():
    def generate_frames():
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if not camera.isOpened():
            raise RuntimeError("Unable to access webcam")

        try:
            while True:
                success, frame = camera.read()

                if not success:
                    break

                result = detector.model.predict(
                    source=frame,
                    conf=detector.confidence,
                    verbose=False
                )[0]

                annotated_frame = result.plot()

                success, buffer = cv2.imencode(".jpg", annotated_frame)

                if not success:
                    continue

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )
        finally:
            camera.release()

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )