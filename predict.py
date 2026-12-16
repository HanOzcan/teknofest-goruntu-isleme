import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = REPO_ROOT / "models" / "visdrone-military-15cls-best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="15 sınıflı VisDrone + Military YOLO26n modeliyle tahmin çalıştırır."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Görsel, klasör, video dosyası yolu veya webcam için 0.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Model ağırlık dosyası (varsayılan: {DEFAULT_WEIGHTS.relative_to(REPO_ROOT)}).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Giriş çözünürlüğü (varsayılan: 640).")
    parser.add_argument("--conf", type=float, default=0.25, help="Güven eşiği (varsayılan: 0.25).")
    parser.add_argument(
        "--device",
        default="auto",
        help="Çalıştırma cihazı: auto, 0 (GPU) veya cpu (varsayılan: auto).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "runs" / "predict",
        help="Çıktı klasörü (varsayılan: runs/predict).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Tespitleri JSON dosyası olarak da kaydeder.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Sonuçları pencerede canlı gösterir (özellikle webcam/video için).",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return device_arg


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {args.weights}")

    source: str | int = 0 if args.source == "0" else args.source
    device = resolve_device(args.device)
    print(f"Model: {args.weights}")
    print(f"Cihaz: {device} | imgsz={args.imgsz} | conf={args.conf}")

    model = YOLO(str(args.weights))
    results_stream = model.predict(
        source=source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=device,
        save=True,
        show=args.show,
        stream=True,
        project=str(args.out.parent),
        name=args.out.name,
        exist_ok=True,
    )

    save_dir: Path | None = None
    records = []
    frame_count = 0

    for idx, res in enumerate(results_stream):
        frame_count += 1
        if save_dir is None:
            save_dir = Path(res.save_dir)
        if args.json:
            height, width = res.orig_shape
            frame_name = Path(res.path).name if getattr(res, "path", None) else f"frame_{idx}"
            detections = []
            for box in res.boxes.cpu():
                cid = int(box.cls.item())
                detections.append({
                    "class_id": cid,
                    "class_name": res.names[cid],
                    "confidence": round(float(box.conf.item()), 3),
                    "bbox_xyxy": [round(v) for v in box.xyxy[0].tolist()],
                })
            records.append({
                "frame": frame_name,
                "image": {"width": width, "height": height},
                "detections": detections,
            })

    if args.json and save_dir is not None:
        json_path = save_dir / "detections.json"
        json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON kaydedildi: {json_path}")

    if save_dir is not None:
        print(f"{frame_count} kare işlendi. Çıktılar: {save_dir}")


if __name__ == "__main__":
    main()
