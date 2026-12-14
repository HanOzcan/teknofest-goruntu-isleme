from pathlib import Path
from shutil import copy2

from PIL import Image

downloads = Path.home() / "Downloads"
output = downloads / "VisDrone-YOLO"


def prepare_split(split):
    folder = f"VisDrone2019-DET-{split}"
    source = downloads / folder / folder
    image_dir = output / "images" / split
    label_dir = output / "labels" / split

    images = sorted((source / "images").glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"Görüntü bulunamadı: {source / 'images'}")

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    box_count = 0

    for image_path in images:
        annotation = source / "annotations" / f"{image_path.stem}.txt"
        with Image.open(image_path) as image:
            width, height = image.size

        labels = []
        for row in annotation.read_text(encoding="utf-8-sig").splitlines():
            if not row.strip():
                continue
            x, y, w, h, score, category = map(int, row.split(",")[:6])
            if score == 0 or not 1 <= category <= 10:
                continue

            left, top = max(0, x), max(0, y)
            right, bottom = min(width, x + w), min(height, y + h)
            if right <= left or bottom <= top:
                continue

            center_x = (left + right) / (2 * width)
            center_y = (top + bottom) / (2 * height)
            box_width = (right - left) / width
            box_height = (bottom - top) / height

            labels.append(
                f"{category - 1} {center_x:.6f} {center_y:.6f} "
                f"{box_width:.6f} {box_height:.6f}\n"
            )

        (label_dir / f"{image_path.stem}.txt").write_text(
            "".join(labels), encoding="utf-8"
        )
        copy2(image_path, image_dir / image_path.name)
        box_count += len(labels)

    print(f"{split}: {len(images)} görüntü, {box_count} kutu")


prepare_split("train")
prepare_split("val")