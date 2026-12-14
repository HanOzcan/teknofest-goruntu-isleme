import json
from pathlib import Path

from ultralytics import YOLO

downloads = Path.home() / "Downloads"
runs = downloads / "VisDrone-runs"
weights = runs / "pilot" / "weights" / "best.pt"
image = (
    downloads / "VisDrone-YOLO" / "images" / "val"
    / "0000001_02999_d_0000005.jpg"
)

model = YOLO(weights)
result = model.predict(source=image, imgsz=320, conf=0.25, device=0)[0]
height, width = result.orig_shape

detections = []
for box in result.boxes.cpu():
    class_id = int(box.cls.item())
    detections.append({
        "class_id": class_id,
        "class_name": result.names[class_id],
        "confidence": round(box.conf.item(), 3),
        "bbox_xyxy": [round(value) for value in box.xyxy[0].tolist()],
    })

message = {
    "schema_version": "1.0",
    "frame_id": image.stem,
    "model_version": "visdrone-pilot",
    "image": {"width": width, "height": height},
    "detections": detections,
}

output = runs / "ilk-tahmin" / "tespitler.json"
output.write_text(json.dumps(message, indent=2), encoding="utf-8")

compact = json.dumps(message, separators=(",", ":")).encode("utf-8")
print(f"{len(detections)} tespit yazıldı: {output}")
print(f"Boşluksuz JSON boyutu: {len(compact)} bayt")