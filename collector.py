"""Data collection: save an image plus a strictly validated JSON sidecar.

Usage:
    python collector.py file   photo.jpg --item-type bottle --batch-id B001 --station-id S1 --out data
    python collector.py folder photos/bottle-1l --item-type bottle-1l --batch-id B003 --station-id S1 --out data
    python collector.py camera --item-type grain  --batch-id B002 --station-id S1 --out data
"""
import argparse
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2

SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
USER_FIELDS = ("item_type", "batch_id", "station_id")
AUTO_FIELDS = ("image_id", "captured_at", "source", "width", "height", "sha256")
ALL_FIELDS = set(USER_FIELDS) | set(AUTO_FIELDS)
SOURCES = ("camera", "file")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class MetadataError(ValueError):
    pass


def _check_slug(name, value):
    if not isinstance(value, str) or not SLUG.match(value):
        raise MetadataError(f"{name}={value!r}: must match {SLUG.pattern}")


def save(image, out_dir, source, **fields):
    """Validate fields, write <image_id>.png and <image_id>.json. Returns image path."""
    if source not in SOURCES:
        raise MetadataError(f"source must be one of {SOURCES}")
    if set(fields) != set(USER_FIELDS):
        raise MetadataError(f"fields must be exactly {USER_FIELDS}, got {tuple(fields)}")
    for k, v in fields.items():
        _check_slug(k, v)
    if image is None or image.ndim != 3:
        raise MetadataError("image must be a decoded BGR array")

    ok, buf = cv2.imencode(".png", image)  # lossless: no compression artifacts in quality analysis
    if not ok:
        raise MetadataError("PNG encoding failed")
    data = buf.tobytes()

    image_id = uuid.uuid4().hex
    meta = {
        **fields,
        "image_id": image_id,
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img_path = out / f"{image_id}.png"
    img_path.write_bytes(data)
    img_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return img_path


def load_metadata(image_path):
    """Read and strictly verify the sidecar for an image. Raises MetadataError."""
    image_path = Path(image_path)
    meta_path = image_path.with_suffix(".json")
    if not meta_path.exists():
        raise MetadataError(f"missing sidecar: {meta_path}")
    meta = json.loads(meta_path.read_text())
    if set(meta) != ALL_FIELDS:
        raise MetadataError(f"fields mismatch: missing={ALL_FIELDS - set(meta)}, extra={set(meta) - ALL_FIELDS}")
    for k in USER_FIELDS:
        _check_slug(k, meta[k])
    if meta["source"] not in SOURCES:
        raise MetadataError(f"bad source {meta['source']!r}")
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != meta["sha256"]:
        raise MetadataError("sha256 mismatch: image changed since capture")
    return meta


def capture_from_camera(index=0):
    cap = cv2.VideoCapture(index)
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError(f"could not read from camera {index}")
    return frame


def ingest_folder(folder, out_dir, **fields):
    """Save every image directly inside folder (subfolders ignored). Returns (saved_paths, unreadable_names)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise MetadataError(f"not a folder: {folder}")
    saved, unreadable = [], []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in IMAGE_EXTS:
            continue
        image = cv2.imread(str(f))
        if image is None:
            unreadable.append(f.name)
            continue
        saved.append(save(image, out_dir, "file", **fields))
    return saved, unreadable


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("file")
    f.add_argument("path")
    d = sub.add_parser("folder")
    d.add_argument("path")
    c = sub.add_parser("camera")
    c.add_argument("--camera-index", type=int, default=0)
    for s in (f, c, d):
        for k in USER_FIELDS:
            s.add_argument(f"--{k.replace('_', '-')}", required=True)
        s.add_argument("--out", default="data")
    a = p.parse_args()

    if a.mode == "folder":
        fields = {k: getattr(a, k) for k in USER_FIELDS}
        saved, unreadable = ingest_folder(a.path, a.out, **fields)
        print(f"saved {len(saved)} images to {a.out}")
        if unreadable:
            print(f"skipped unreadable: {', '.join(unreadable)}")
        return
    if a.mode == "file":
        image = cv2.imread(a.path)
        if image is None:
            raise SystemExit(f"cannot read image: {a.path}")
    else:
        image = capture_from_camera(a.camera_index)
    fields = {k: getattr(a, k) for k in USER_FIELDS}
    print(save(image, a.out, a.mode, **fields))


if __name__ == "__main__":
    main()
