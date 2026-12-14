"""Inspection: compute generic image metrics, judge them against per-item-type rules.

Usage:
    python inspector.py data/<image_id>.png --rules rules.json
Exit code: 0 = pass, 1 = fail.

Rules file format (item-specific entries override 'default' per metric):
    {"default": {"sharpness": {"min": 100}},
     "bottle":  {"object_count": {"min": 1, "max": 1}}}
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from collector import load_metadata

MIN_OBJECT_FRACTION = 1e-4  # ignore blobs smaller than this fraction of the image (noise)


def _foreground_mask(gray):
    """Otsu split; the side that dominates the image border is background."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return cv2.bitwise_not(mask) if border.mean() > 127 else mask


def compute_metrics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = _foreground_mask(gray)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]  # skip background label 0
    areas = areas[areas >= MIN_OBJECT_FRACTION * gray.size]
    return {
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "overexposed_ratio": float((gray >= 250).mean()),
        "underexposed_ratio": float((gray <= 5).mean()),
        "foreground_ratio": float(areas.sum() / gray.size),
        "object_count": int(len(areas)),
        "object_area_cv": float(areas.std() / areas.mean()) if len(areas) > 1 else 0.0,
    }


def load_rules(path):
    rules = json.loads(Path(path).read_text())
    if "default" not in rules:
        raise ValueError("rules file needs a 'default' section")
    known = set(compute_metrics(np.zeros((8, 8, 3), np.uint8)))
    for item, metrics in rules.items():
        for metric, bounds in metrics.items():
            if metric not in known:
                raise ValueError(f"{item}: unknown metric {metric!r}; known: {sorted(known)}")
            if not set(bounds) <= {"min", "max"} or not bounds:
                raise ValueError(f"{item}.{metric}: bounds must be 'min' and/or 'max'")
    return rules


def inspect(image_path, rules):
    meta = load_metadata(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"cannot read image: {image_path}")
    metrics = compute_metrics(image)
    active = {**rules["default"], **rules.get(meta["item_type"], {})}
    checks = []
    for metric, b in active.items():
        v = metrics[metric]
        checks.append({
            "metric": metric, "value": round(v, 4), **b,
            "passed": b.get("min", -np.inf) <= v <= b.get("max", np.inf),
        })
    return {
        "image_id": meta["image_id"],
        "item_type": meta["item_type"],
        "item_specific_rules": meta["item_type"] in rules,
        "verdict": "pass" if all(c["passed"] for c in checks) else "fail",
        "checks": checks,
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--rules", default="rules.json")
    a = p.parse_args()
    report = inspect(a.image, load_rules(a.rules))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["verdict"] == "pass" else 1)


if __name__ == "__main__":
    main()
