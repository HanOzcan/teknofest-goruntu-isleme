import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

DOWNLOADS = Path.home() / "Downloads"
VISDRONE_DIR = DOWNLOADS / "VisDrone-YOLO"
MILITARY_DIR = DOWNLOADS / "Military.v1i.yolov8"
OUT_DIR = DOWNLOADS / "VisDrone-Military-Merged"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

CLASS_NAMES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
    10: "civilian_aircraft",
    11: "military_aircraft",
    12: "military_helicopter",
    13: "military_tank",
    14: "military_truck",
}

VISDRONE_MAP = {i: i for i in range(10)}
MILITARY_MAP = {
    0: 10,  # civilian_aircraft -> 10
    1: 3,   # civilian_car -> 3 (car)
    2: 11,  # military_aircraft -> 11
    3: 12,  # military_helicopter -> 12
    4: 13,  # military_tank -> 13
    5: 14,  # military_truck -> 14
}


def win_long_path(path: Path) -> str:
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def make_safe_stem(prefix: str, orig_stem: str) -> tuple[str, bool]:
    if len(orig_stem) <= 70:
        return f"{prefix}_{orig_stem}", False
    digest = hashlib.sha1(orig_stem.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{orig_stem[:50]}_{digest}", True


def link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        dst.unlink()
    src_str = win_long_path(src)
    dst_str = str(dst)
    try:
        os.link(src_str, dst_str)
        return "hardlink"
    except OSError:
        shutil.copy2(src_str, dst_str)
        return "copy"


def process_dataset(
    source_name: str,
    prefix: str,
    split_pairs: list[tuple[str, Path, Path]],
    class_map: dict[int, int],
    stats: dict,
) -> None:
    for out_split, img_dir, lbl_dir in split_pairs:
        out_img_dir = OUT_DIR / "images" / out_split
        out_lbl_dir = OUT_DIR / "labels" / out_split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_files = sorted(
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )

        for img_path in img_files:
            new_stem, shortened = make_safe_stem(prefix, img_path.stem)
            if shortened:
                stats["shortened_names"][out_split][source_name] += 1

            dst_img = out_img_dir / f"{new_stem}{img_path.suffix.lower()}"
            dst_lbl = out_lbl_dir / f"{new_stem}.txt"

            mode = link_or_copy(img_path, dst_img)
            stats["link_modes"][mode] += 1
            stats["images"][out_split][source_name] += 1

            src_lbl = lbl_dir / f"{img_path.stem}.txt"
            src_lbl_str = win_long_path(src_lbl)
            if not os.path.exists(src_lbl_str):
                stats["missing_labels"][out_split][source_name] += 1
                dst_lbl.write_text("", encoding="utf-8")
                continue

            with open(src_lbl_str, "r", encoding="utf-8") as fh:
                raw_lines = fh.read().splitlines()

            remapped_lines = []
            for raw in raw_lines:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    continue
                old_cls = int(parts[0])
                if old_cls not in class_map:
                    continue
                new_cls = class_map[old_cls]
                remapped_lines.append(f"{new_cls} {' '.join(parts[1:])}")
                stats["boxes"][out_split][new_cls] += 1

            dst_lbl.write_text(
                ("\n".join(remapped_lines) + "\n") if remapped_lines else "",
                encoding="utf-8",
            )
            stats["labels"][out_split][source_name] += 1


def write_data_yaml() -> None:
    lines = [
        f"path: {OUT_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    for cid in range(len(CLASS_NAMES)):
        lines.append(f"  {cid}: {CLASS_NAMES[cid]}")
    (OUT_DIR / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stats = {
        "link_modes": Counter(),
        "shortened_names": {"train": Counter(), "val": Counter()},
        "images": {"train": Counter(), "val": Counter()},
        "labels": {"train": Counter(), "val": Counter()},
        "missing_labels": {"train": Counter(), "val": Counter()},
        "boxes": {"train": Counter(), "val": Counter()},
    }

    process_dataset(
        source_name="visdrone",
        prefix="visdrone",
        split_pairs=[
            ("train", VISDRONE_DIR / "images" / "train", VISDRONE_DIR / "labels" / "train"),
            ("val", VISDRONE_DIR / "images" / "val", VISDRONE_DIR / "labels" / "val"),
        ],
        class_map=VISDRONE_MAP,
        stats=stats,
    )

    process_dataset(
        source_name="military",
        prefix="military",
        split_pairs=[
            ("train", MILITARY_DIR / "train" / "images", MILITARY_DIR / "train" / "labels"),
            ("val", MILITARY_DIR / "valid" / "images", MILITARY_DIR / "valid" / "labels"),
        ],
        class_map=MILITARY_MAP,
        stats=stats,
    )

    write_data_yaml()

    summary = {
        "out_dir": str(OUT_DIR),
        "link_modes": dict(stats["link_modes"]),
        "shortened_names": {k: dict(v) for k, v in stats["shortened_names"].items()},
        "images": {k: dict(v) for k, v in stats["images"].items()},
        "boxes_per_class": {
            split: {
                f"{cid}: {CLASS_NAMES[cid]}": stats["boxes"][split].get(cid, 0)
                for cid in range(len(CLASS_NAMES))
            }
            for split in ("train", "val")
        },
    }
    (OUT_DIR / "merge_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Tamamlandı: {OUT_DIR}")
    print(f"train: {sum(stats['images']['train'].values())} görüntü, {sum(stats['boxes']['train'].values())} kutu")
    print(f"val:   {sum(stats['images']['val'].values())} görüntü, {sum(stats['boxes']['val'].values())} kutu")


if __name__ == "__main__":
    main()
