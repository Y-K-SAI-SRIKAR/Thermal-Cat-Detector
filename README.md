# Thermal Animal Detector

**YOLOv8m-based thermal cat detection system with GPU-accelerated inference and a FastAPI backend.**

An end-to-end deep learning project designed to detect cats in thermal imagery. The system uses a fine-tuned YOLOv8m object detection model with support for single-image, batch-image, video, and live webcam inference. It also provides a REST API through FastAPI for accessing the trained model.

## Key Features

- **YOLOv8m Object Detection:** Fine-tuned pretrained YOLOv8m architecture.
- **Thermal Image Detection:** Detects cats in thermal imagery.
- **Image Inference:** Upload individual images and receive detection results with bounding boxes and confidence scores.
- **Batch Inference:** Process multiple images through a single API request.
- **Video Inference:** Perform frame-by-frame detection on uploaded videos.
- **Live Webcam Detection:** Stream real-time webcam footage with annotated predictions.
- **FastAPI Backend:** REST API with interactive Swagger documentation.
- **GPU Acceleration:** NVIDIA CUDA support for model training and inference.
- **Dataset Versioning:** Local dataset version management using DVC.
- **Docker Support:** Project includes Docker configuration for containerization and deployment.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Object Detection | Ultralytics YOLOv8m |
| Computer Vision | OpenCV |
| API Framework | FastAPI |
| API Server | Uvicorn |
| Dataset Versioning | DVC |
| Dataset | Roboflow Animal Detection Thermal |
| GPU Acceleration | NVIDIA CUDA |
| Containerization | Docker |

## Model Information

| Property | Value |
|---|---|
| Architecture | YOLOv8m |
| Model Type | Object Detection |
| Input | Thermal Images |
| Number of Classes | 1 |
| Detection Class | Cat |
| Confidence Threshold | 0.25 |
| Trained Model | `thermal_cat_yolov8m.pt` |

### Detection Classes

| Class ID | Class Name |
|---|---|
| 0 | Cat |

## Dataset

The project uses the [Animal Detection Thermal Dataset](https://universe.roboflow.com/thermaldataset-uggf2/animal-detection-thermal) from Roboflow Universe.

Dataset preparation involved:
- Downloading the dataset in YOLOv8 format.
- Inspecting image and annotation structure.
- Validating image and label consistency.
- Preparing the dataset in a standardized YOLO directory structure.
- Maintaining separate training, validation, and testing splits.
- Visualizing annotations to verify bounding-box placement.

### Processed Dataset Statistics

| Split | Images | Annotations |
|---|---:|---:|
| Training | 218 | 218 |
| Validation | 63 | 63 |
| Testing | 31 | 32 |
| **Total** | **312** | **313** |

The processed dataset contains one target detection class: cat.

**Note:** The dataset is relatively small, particularly the held-out test set. Evaluation metrics should therefore be interpreted cautiously and do not establish generalization across different wildlife species or thermal imaging environments.

## Model Training and Evaluation

The model was fine-tuned using pretrained YOLOv8m weights with NVIDIA GPU acceleration.

Training configuration:
- Architecture: YOLOv8m
- Image size: 640 × 640
- Training epochs: 25 (with early stopping enabled)
- Batch size: 4
- Optimizer: Ultralytics automatic optimizer selection
- Confidence threshold for inference: 0.25

### Test Set Performance

| Metric | Score |
|---|---:|
| Precision | 0.9962 |
| Recall | 0.9375 |
| mAP@50 | 0.9307 |
| mAP@50-95 | 0.6410 |

Evaluation was performed on the held-out test split using Ultralytics model validation.

The evaluation process also generated:
- Confusion matrix
- Normalized confusion matrix
- Precision-Recall curve
- F1-confidence curve
- Precision-confidence curve
- Recall-confidence curve

**Important:** The test set contains only 31 images and 32 annotations. The reported metrics represent performance on this particular test split and should not be interpreted as a guarantee of performance on larger or more diverse datasets.

## Project Structure

```text
ThermalAnimal-Detector/
│
├── api/
│   ├── main.py
│   └── schemas.py
│
├── configs/
│
├── dataset/
│   ├── raw/
│   │   └── animal_detection_thermal.dvc
│   │
│   └── processed/
│       └── yolo_v1.dvc
│
├── models/
│   └── thermal_cat_yolov8m.pt
│
├── outputs/
│   ├── predictions/
│   ├── training/
│   ├── evaluation/
│   └── api_uploads/
│
├── src/
│   ├── data/
│   │   ├── download_dataset.py
│   │   ├── inspect_dataset.py
│   │   ├── validate_dataset.py
│   │   ├── visualize_annotations.py
│   │   └── prepare_dataset.py
│   │
│   ├── training/
│   │   ├── train.py
│   │   └── evaluate.py
│   │
│   └── inference/
│       └── detector.py
│
├── tests/
│   └── test_detector.py
│
├── .dvc/
├── .gitignore
├── Dockerfile
├── README.md
├── requirements.txt
└── requirements-docker.txt
```

**Note:** The raw and processed dataset contents, DVC cache, generated outputs, and other locally maintained artifacts are not necessarily included in the GitHub repository. DVC is currently configured for local versioning without a remote storage backend.

## API Documentation

The application exposes REST API endpoints through FastAPI.

Once the application is running, access:

- **Swagger UI:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`
- **Model Information:** `http://localhost:8000/model/info`

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Application and model health |
| GET | `/model/info` | Model architecture and class information |
| POST | `/predict` | Single-image inference |
| POST | `/predict/batch` | Multiple-image inference |
| POST | `/predict/video` | Video inference |
| GET | `/predictions/{filename}` | Retrieve generated prediction output |
| GET | `/predict/webcam` | Live webcam inference stream |

### Example Image Prediction Response

```json
{
  "filename": "thermal_image.jpg",
  "total_detections": 1,
  "detections": [
    {
      "class_name": "cat",
      "confidence": 0.8613,
      "bounding_box": [
        139.48,
        115.81,
        575.78,
        522.08
      ]
    }
  ],
  "output_image": "outputs/predictions/detected_image.jpg"
}
```

The bounding box format is:

```text
[x1, y1, x2, y2]
```

The API returns detection information, confidence scores, bounding-box coordinates, and the path to the generated annotated output.

The webcam endpoint provides a continuous MJPEG stream rather than a standard JSON response.

## Docker Deployment

The project includes a Dockerfile and Docker-related requirements for containerizing the FastAPI application and trained YOLOv8m model.

### Requirements

- Docker
- NVIDIA GPU (for GPU-accelerated inference)
- Compatible NVIDIA drivers
- NVIDIA Container Toolkit / GPU support configured in Docker

### Build Docker Image

```cmd
docker build -t thermal-cat-detector .
```

### Run the Container

```cmd
docker run -d --name thermal-cat-detector --gpus all -p 8000:8000 thermal-cat-detector
```

### Verify Deployment

```cmd
docker ps
```

Check application health:

```cmd
curl.exe http://localhost:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "thermal_cat_yolov8m.pt"
}
```

**Deployment status:** Docker containerization and deployment are the next integration stage. A published Docker Hub image and successful container deployment will be documented after they have been completed and tested.

## Testing

The local application and FastAPI integration have been tested for:

- Model loading and health checks.
- Model architecture and class information.
- Single-image inference.
- Batch-image inference.
- Video inference.
- Live webcam streaming.
- Annotated image generation.
- Detection confidence and bounding-box output.

### Sample Inference Results

| Test | Result |
|---|---|
| Single-image inference | 1 cat detected |
| Batch inference | 3 images processed, 2 detections |
| Video inference | 446 frames processed, 446 detections |
| Webcam inference | Live detection stream working |

The sample results demonstrate successful execution of the inference pipeline. Detection counts are specific to the tested inputs and do not represent general model accuracy.

## Limitations

- The model currently supports only one detection class: cat.
- The dataset contains a limited number of images.
- Test-set metrics may not generalize to other thermal imaging environments.
- The current dataset does not establish multi-species wildlife detection capability.
- Webcam access inside Linux containers on Windows may require additional device configuration.

## Future Improvements

- Expand the dataset with additional wildlife species.
- Improve detection performance using larger and more diverse thermal datasets.
- Explore model optimization and inference acceleration.
- Integrate remote DVC storage for dataset sharing and reproducibility.
- Complete Docker-based deployment and publish the container image.
- Add monitoring and inference analytics.
- Improve real-time video and webcam deployment support.

## Author

**Yerraguntla Kameswara Sai Srikar**

- GitHub: https://github.com/Y-K-SAI-SRIKAR
- Docker Hub: https://hub.docker.com/u/srikar77

---

**Thermal Animal Detector: Deep Learning for Thermal Cat Detection.**