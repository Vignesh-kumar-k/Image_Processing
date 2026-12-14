import json
import cv2
import numpy as np
import pytest

import collector
from collector import MetadataError
from inspector import compute_metrics, inspect, load_rules

FIELDS = dict(item_type="bottle", batch_id="b1", station_id="s1")


def blobs(n, radius=12, size=400):
    img = np.full((size, size, 3), 200, np.uint8)
    rng = np.random.default_rng(0)
    for _ in range(n):
        x, y = rng.integers(30, size - 30, 2)
        cv2.circle(img, (int(x), int(y)), radius, (40, 60, 90), -1)
    return img


def test_save_and_load_roundtrip(tmp_path):
    p = collector.save(blobs(1, 80), tmp_path, "file", **FIELDS)
    assert collector.load_metadata(p)["item_type"] == "bottle"


@pytest.mark.parametrize("bad", [
    dict(item_type="Bottle", batch_id="b", station_id="s"),   # not a slug
    dict(item_type="bottle", batch_id="b"),                   # missing field
    dict(item_type="bottle", batch_id="b", station_id="s", x="1"),  # extra field
])
def test_save_rejects_bad_fields(tmp_path, bad):
    with pytest.raises(MetadataError):
        collector.save(blobs(1), tmp_path, "file", **bad)


def test_tampered_image_or_sidecar_rejected(tmp_path):
    p = collector.save(blobs(1, 80), tmp_path, "file", **FIELDS)
    meta_path = p.with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    meta["extra"] = 1
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(MetadataError):
        collector.load_metadata(p)
    del meta["extra"]
    meta_path.write_text(json.dumps(meta))
    p.write_bytes(p.read_bytes() + b"0")
    with pytest.raises(MetadataError, match="sha256"):
        collector.load_metadata(p)


def grid(n_side, radius=10, gap=40, size=400):
    img = np.full((size, size, 3), 200, np.uint8)
    for i in range(n_side):
        for j in range(n_side):
            cv2.circle(img, (40 + i * gap, 40 + j * gap), radius, (40, 60, 90), -1)
    return img


def test_object_count_is_exact():
    assert compute_metrics(grid(3))["object_count"] == 9


def test_blur_lowers_sharpness():
    img = grid(3)
    assert compute_metrics(cv2.GaussianBlur(img, (21, 21), 0))["sharpness"] < compute_metrics(img)["sharpness"]


def test_rules_switch_by_item_type(tmp_path):
    rules = load_rules("rules.json")
    one = collector.save(blobs(1, 80), tmp_path, "file", **FIELDS)
    assert inspect(one, rules)["verdict"] == "pass"
    # same image labelled as grain must be judged by grain rules (needs >=10 objects)
    g = collector.save(blobs(1, 80), tmp_path, "file", item_type="grain", batch_id="b", station_id="s")
    r = inspect(g, rules)
    assert r["verdict"] == "fail" and not next(c for c in r["checks"] if c["metric"] == "object_count")["passed"]


def test_unknown_item_type_uses_default_only(tmp_path):
    p = collector.save(blobs(1, 80), tmp_path, "file", item_type="widget", batch_id="b", station_id="s")
    r = inspect(p, load_rules("rules.json"))
    assert r["item_specific_rules"] is False and {c["metric"] for c in r["checks"]} == set(load_rules("rules.json")["default"])


def test_blurry_image_fails_default_rule(tmp_path):
    p = collector.save(cv2.GaussianBlur(blobs(1, 80), (51, 51), 0), tmp_path, "file", **FIELDS)
    assert any(c["metric"] == "sharpness" and not c["passed"] for c in inspect(p, load_rules("rules.json"))["checks"])


def test_bad_rules_rejected(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"default": {"nonsense": {"min": 1}}}))
    with pytest.raises(ValueError):
        load_rules(f)


def test_ingest_folder(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for i in range(3):
        cv2.imwrite(str(src / f"{i}.jpg"), blobs(1, 80))
    (src / "notes.txt").write_text("ignore me")
    (src / "broken.png").write_bytes(b"not an image")
    saved, unreadable = collector.ingest_folder(src, tmp_path / "out", **FIELDS)
    assert len(saved) == 3 and unreadable == ["broken.png"]
    assert all(collector.load_metadata(p)["item_type"] == "bottle" for p in saved)
    with pytest.raises(MetadataError):
        collector.ingest_folder(tmp_path / "missing", tmp_path / "out", **FIELDS)
