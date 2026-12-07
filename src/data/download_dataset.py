
from pathlib import Path
from roboflow import Roboflow
import os

print("\nDownloading Animal Detection Thermal dataset...\n")

ROOT = Path(__file__).resolve().parents[2]

DESTINATION = ROOT / "dataset" / "raw" / "animal_detection_thermal"

API_KEY = os.getenv("ROBOFLOW_API_KEY")

if not API_KEY:
    raise ValueError("Set your ROBOFLOW_API_KEY environment variable.")

rf = Roboflow(api_key=API_KEY)

project = rf.workspace("thermaldataset-uggf2").project(
    "animal-detection-thermal"
)

dataset = project.version(2).download(
    "yolov8",
    location=str(DESTINATION),
    overwrite=True
)

print("\nDownload operation completed!")
print("Actual dataset location:", dataset.location)

downloaded_files = list(Path(dataset.location).rglob("*"))

file_count = sum(1 for f in downloaded_files if f.is_file())

print("Total files downloaded:", file_count)

if file_count == 0:
    raise RuntimeError("Download returned, but no dataset files were found.")

print("\nDataset download verified successfully!")
