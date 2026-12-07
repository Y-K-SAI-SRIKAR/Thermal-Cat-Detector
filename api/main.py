
import sys
import shutil
import uuid

from typing import List
from pathlib import Path
from contextlib import asynccontextmanager

import cv2

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse, StreamingResponse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.detector import ThermalAnimalDetector

from api.schemas import (
    Detection,
    PredictionResponse,
    BatchPredictionResponse,
    VideoPredictionResponse,
    HealthResponse,
    ModelInfoResponse
)


detector = None

TEMP_DIR = PROJECT_ROOT / "outputs" / "api_uploads"
PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"

TEMP_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}


@asynccontextmanager
async def lifespan(app: FastAPI):

    global detector

    detector = ThermalAnimalDetector(confidence=0.25)

    yield

    detector = None


app = FastAPI(
    title="Thermal Cat Detector API",
    description="YOLOv8m-based thermal cat detection system",
    version="2.0.0",
    lifespan=lifespan
)


def get_detector():

    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Detection model is not loaded"
        )

    return detector


def format_detections(items):

    return [
        {
            "class_name": item["class"],
            "confidence": item["confidence"],
            "bounding_box": item["bounding_box"]
        }
        for item in items
    ]


def save_upload(file: UploadFile, extension: str):

    temp_path = TEMP_DIR / f"{uuid.uuid4().hex}{extension}"

    with temp_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return temp_path


@app.get("/")
def home():

    return {
        "message": "Thermal Cat Detector API",
        "model": "YOLOv8m",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
def health():

    return {
        "status": "healthy" if detector is not None else "unavailable",
        "model_loaded": detector is not None,
        "model_name": "thermal_cat_yolov8m.pt"
    }


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():

    model = get_detector()

    return {
        "model_name": "Thermal Cat Detector",
        "architecture": "YOLOv8m",
        "classes": list(model.model.names.values()),
        "confidence_threshold": model.confidence
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):

    model = get_detector()

    extension = Path(file.filename or "").suffix.lower()

    if extension not in IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format"
        )

    temp_path = None

    try:

        temp_path = save_upload(file, extension)

        result = model.predict_image(temp_path)

        return {
            "filename": file.filename,
            "total_detections": result["total_detections"],
            "detections": format_detections(result["detections"]),
            "output_image": result["output_image"]
        }

    finally:

        if temp_path and temp_path.exists():
            temp_path.unlink()

        await file.close()


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(files: List[UploadFile] = File(...)):

    model = get_detector()

    if not files:
        raise HTTPException(
            status_code=400,
            detail="No images uploaded"
        )

    results = []

    try:

        for file in files:

            extension = Path(file.filename or "").suffix.lower()

            if extension not in IMAGE_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported image format: {file.filename}"
                )

            temp_path = None

            try:

                temp_path = save_upload(file, extension)

                result = model.predict_image(temp_path)

                results.append({
                    "filename": file.filename,
                    "total_detections": result["total_detections"],
                    "detections": format_detections(result["detections"]),
                    "output_image": result["output_image"]
                })

            finally:

                if temp_path and temp_path.exists():
                    temp_path.unlink()

                await file.close()

        return {
            "total_images": len(results),
            "results": results
        }

    finally:

        for file in files:
            await file.close()


@app.post("/predict/video", response_model=VideoPredictionResponse)
async def predict_video(file: UploadFile = File(...)):

    model = get_detector()

    extension = Path(file.filename or "").suffix.lower()

    if extension not in VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format"
        )

    temp_path = None

    try:

        temp_path = save_upload(file, extension)

        result = model.predict_video(temp_path)

        return {
            "filename": file.filename,
            "frames_processed": result["frames_processed"],
            "total_detections": result["total_detections"],
            "output_video": result["output_video"]
        }

    finally:

        if temp_path and temp_path.exists():
            temp_path.unlink()

        await file.close()


@app.get("/predictions/{filename}")
def get_prediction(filename: str):

    output_path = (PREDICTIONS_DIR / filename).resolve()
    predictions_dir = PREDICTIONS_DIR.resolve()

    if (
        predictions_dir not in output_path.parents
        or not output_path.is_file()
    ):
        raise HTTPException(
            status_code=404,
            detail="Prediction not found"
        )

    return FileResponse(output_path)


@app.get("/predict/webcam")
def predict_webcam():

    model = get_detector()

    def generate_frames():

        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if not camera.isOpened():
            camera.release()
            raise RuntimeError("Unable to access webcam")

        try:

            while True:

                success, frame = camera.read()

                if not success:
                    break

                result = model.model.predict(
                    source=frame,
                    conf=model.confidence,
                    device=model.device,
                    verbose=False
                )[0]

                annotated_frame = result.plot()

                success, buffer = cv2.imencode(
                    ".jpg",
                    annotated_frame
                )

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


def custom_openapi():

    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes
    )

    schema["openapi"] = "3.0.3"

    components = schema.get("components", {}).get("schemas", {})

    for component in components.values():

        properties = component.get("properties", {})

        for prop in properties.values():

            if prop.get("contentMediaType") == "application/octet-stream":
                prop.pop("contentMediaType", None)
                prop["format"] = "binary"

            items = prop.get("items", {})

            if items.get("contentMediaType") == "application/octet-stream":
                items.pop("contentMediaType", None)
                items["format"] = "binary"

    app.openapi_schema = schema

    return app.openapi_schema


app.openapi = custom_openapi
