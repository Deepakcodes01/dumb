# yolov8_detect.py
from ultralytics import YOLO
import os, shutil

model = YOLO("models/yolov8n.pt")  # ensure correct path

def run_yolo_detection(file_path):
    """
    Runs YOLOv8 detection on an image/video, saves output, returns (output_path, vehicle_count)
    """
    output_dir = os.path.join("static", "results")
    os.makedirs(output_dir, exist_ok=True)

    results = model.predict(
        source=file_path,
        save=True,
        project="static/results",
        name="output",
        exist_ok=True
    )

    detect_folder = os.path.join("static", "results", "output")
    detected_files = [
        os.path.join(detect_folder, f) for f in os.listdir(detect_folder)
        if not f.endswith(".txt")
    ]
    if not detected_files:
        return None, 0

    latest = max(detected_files, key=os.path.getctime)
    final_output = os.path.join("static", "results", os.path.basename(latest))
    shutil.copy(latest, final_output)

    # simple vehicle count logic (assuming `results` boxes have class names)
    vehicle_classes = ["car", "bus", "truck", "motorcycle", "bicycle"]
    count = 0
    for r in results:
        for cls in r.boxes.cls:
            # fallback: if names provided
            name = r.names[int(cls)]
            if name in vehicle_classes:
                count += 1

    print(f"Detected {count} vehicles; output saved at {final_output}")
    return final_output, count
