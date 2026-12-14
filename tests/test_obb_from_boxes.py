import os
import sys

import numpy as np
import pytest

cv = pytest.importorskip("cv2")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
import obb_from_boxes as ob  # noqa: E402


def scene(angle, w=110, h=60):
    rng = np.random.default_rng(0)
    img = np.clip(150 + rng.integers(-5, 6, (480, 640, 3)), 0, 255).astype(np.uint8)
    pts = ob.box_corners(320, 240, w, h, angle).astype(np.int32)
    cv.fillPoly(img, [pts], (235, 235, 230))
    return img, (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())


@pytest.mark.parametrize("angle", [0, 25, 60, 100, 145])
def test_recovers_angle(angle):
    img, box = scene(angle)
    r = ob.rotated_from_box(img, box)
    assert r["ok"], r["reason"]
    assert ob.angle_diff(ob.long_axis_deg(r["w"], r["h"], r["angle"]), angle % 180) < 6


def test_empty_box_falls_back():
    img = np.full((480, 640, 3), 150, np.uint8)
    r = ob.rotated_from_box(img, (300, 200, 360, 260))
    assert not r["ok"] and r["w"] == 60 and r["angle"] == 0


def test_convert_dataset(tmp_path):
    src = tmp_path / "src"
    for sp in ("train", "valid"):
        (src / sp / "images").mkdir(parents=True)
        (src / sp / "labels").mkdir(parents=True)
        img, (x0, y0, x1, y1) = scene(40)
        cv.imwrite(str(src / sp / "images" / "a.jpg"), img)
        line = "0 %.6f %.6f %.6f %.6f\n1 0.1 0.1 0.05 0.05\n" % ((x0 + x1) / 1280, (y0 + y1) / 960, (x1 - x0) / 640, (y1 - y0) / 480)
        (src / sp / "labels" / "a.txt").write_text(line)
    (src / "data.yaml").write_text("nc: 2\nnames: ['carton', 'vinyl']\n")
    st, rec = ob.convert_dataset(str(src), str(tmp_path / "dst"), ["carton"], verbose=False)
    assert st["images"] == 2 and st["rotated"] == 2 and st["fallback"] == 0
    lines = (tmp_path / "dst" / "train" / "labels" / "a.txt").read_text().split("\n")
    assert len(lines[0].split()) == 9 and len(lines[1].split()) == 9
    c = np.array(lines[0].split()[1:], float).reshape(4, 2) * [640, 480]
    assert ob.angle_diff(ob.angle_of_corners(c), 40) < 6
    assert "names: ['carton', 'vinyl']" in (tmp_path / "dst" / "data.yaml").read_text()
