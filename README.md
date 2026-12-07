# Thermal Animal Detector

**YOLOv8m-based thermal wildlife detection system with GPU-accelerated inference and a FastAPI deployment.**

An end-to-end deep learning project designed to detect wildlife in thermal images and videos. The system uses a fine-tuned YOLOv8m object detection model to identify elephants, giraffes, and dogs, with support for image, batch, and video inference.

## Key Features

- **YOLOv8m Object Detection:** Fine-tuned pretrained YOLOv8m architecture.
- **Thermal Image Detection:** Detects elephants, giraffes, and dogs in thermal imagery.
- **Image Inference:** Upload individual images and receive detection results.
- **Batch Inference:** Process multiple images in one request.
- **Video Inference:** Perform frame-by-frame detection on uploaded videos.
- **FastAPI Backend:** REST API with interactive Swagger documentation.
- **GPU Acceleration:** NVIDIA CUDA support.
- **Docker Deployment:** Containerized application with the trained model included.
- **Docker Hub:** Published Docker image for reproducible deployment.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Object Detection | Ultralytics YOLOv8m |
| Computer Vision | OpenCV |
| API Framework | FastAPI |
| API Server | Uvicorn |
| Containerization | Docker |
| GPU Acceleration | NVIDIA CUDA |
| Dataset Versioning | DVC |
| Dataset | IR-Wildlife |

## Model Information

| Property | Value |
|---|---|
| Architecture | YOLOv8m |
| Model Type | Object Detection |
| Input | Thermal Images |
| Number of Classes | 3 |
| Confidence Threshold | 0.25 |
| Trained Model | `thermal_animal_yolov8m.pt` |

### Detection Classes

| Class ID | Class Name |
|---|---|
| 0 | Elephant |
| 1 | Giraffe |
| 2 | Dog |

## Dataset

The project uses the [IR-Wildlife Dataset](https://www.kaggle.com/datasets/wangsheng0352/ir-wildlife).

Dataset preparation involved:
- Inspecting image metadata and COCO annotations.
- Validating image and annotation consistency.
- Filtering the target detection classes.
- Converting COCO bounding-box annotations into YOLO format.
- Splitting the processed dataset into training, validation, and testing sets.

### Processed Dataset Statistics

| Split | Images |
|---|---:|
| Training | 6,460 |
| Validation | 807 |
| Testing | 808 |
| **Total** | **8,075** |

The final dataset contains three target classes: elephant, giraffe, and dog.

**Note:** The dataset has class imbalance, particularly for giraffes. Performance on underrepresented classes should be interpreted with this limitation in mind.

## Model Training and Evaluation

The model was fine-tuned using pretrained YOLOv8m weights.

### Test Set Performance

| Metric | Score |
|---|---:|
| Precision | 0.946 |
| Recall | 0.961 |
| mAP@50 | 0.970 |
| mAP@50-95 | 0.590 |

### Class-wise Test Performance

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| Elephant | 0.989 | 0.991 | 0.990 | 0.818 |
| Giraffe | 0.904 | 0.970 | 0.976 | 0.469 |
| Dog | 0.944 | 0.922 | 0.943 | 0.483 |

Evaluation was performed on the held-out test set.

**Important:** The giraffe test set contains only 33 annotated instances, so its reported metrics should be interpreted cautiously.

## Project Structure

```text
ThermalAnimal-Detector/
│
├── api/
│   ├── main.py
│   └── schemas.py
│
├── configs/
│   └── data.yaml
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── thermal_animal_yolov8m.pt
│
├── outputs/
│   ├── predictions/
│   ├── training/
│   └── evaluation/
│
├── src/
│   ├── data/
│   │   ├── download_dataset.py
│   │   ├── inspect_dataset.py
│   │   ├── validate_coco.py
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
│
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-docker.txt
├── README.md
└── .gitignore
```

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
| GET | `/predict/webcam` | Webcam inference stream |

### Example Image Prediction Response

```json
{
  "filename": "thermal_image.jpg",
  "total_detections": 2,
  "detections": [
    {
      "class_name": "elephant",
      "confidence": 0.91,
      "bounding_box": [
        120.5,
        80.2,
        310.6,
        290.4
      ]
    }
  ],
  "output_image": "/app/outputs/predictions/detected_image.jpg"
}
```

The bounding box format is:

```text
[x1, y1, x2, y2]
```

The API returns detection information and the path to the generated annotated output.

## Docker Deployment

The application is containerized with the trained model included in the Docker image.

### Published Docker Image

**Docker Hub:**  
https://hub.docker.com/r/srikar77/thermal-animal-detector

```text
srikar77/thermal-animal-detector:dl-model
```

### Requirements

- Docker
- NVIDIA GPU
- NVIDIA drivers
- NVIDIA Container Toolkit / GPU support configured in Docker

### Pull the Image

```cmd
docker pull srikar77/thermal-animal-detector:dl-model
```

### Run the Container

```cmd
docker run -d --name thermal-animal-detector --gpus all -p 8000:8000 srikar77/thermal-animal-detector:dl-model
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
  "model_name": "YOLOv8m"
}
```

## Testing

The deployed Docker application was tested for:

- API availability and health checks.
- Model loading and class information.
- Single-image inference.
- Batch image inference.
- Video inference.
- NVIDIA GPU availability inside the container.
- Pulling and running the published Docker Hub image.

## Limitations

- The model currently supports three detection classes.
- Dataset class imbalance can affect generalization.
- Giraffe evaluation results have limited statistical reliability due to the small number of test instances.
- Webcam access inside Linux containers on Windows may require additional device configuration.

## Future Improvements

- Expand the number of supported wildlife classes.
- Improve detection performance for underrepresented classes.
- Explore model optimization and inference acceleration.
- Add monitoring and inference analytics.
- Improve real-time video and webcam deployment support.

## Author

**Yerraguntla kameswara sai srikar**

- GitHub: https://github.com/Y-K-SAI-SRIKAR
- Docker Hub: https://hub.docker.com/u/srikar77

---

**Thermal Animal Detector : Deep Learning for Thermal Wildlife Detection.**
