
from pydantic import BaseModel
from typing import List


class Detection(BaseModel):
    class_name: str
    confidence: float
    bounding_box: List[float]


class PredictionResponse(BaseModel):
    filename: str
    total_detections: int
    detections: List[Detection]
    output_image: str


class BatchPredictionResponse(BaseModel):
    total_images: int
    results: List[PredictionResponse]


class VideoPredictionResponse(BaseModel):
    filename: str
    frames_processed: int
    total_detections: int
    output_video: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str


class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    classes: List[str]
    confidence_threshold: float
