"""top_calib.py 테스트 (가상 카메라 변환으로)."""
import os
import sys
import tempfile

import cv2 as cv
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
import top_calib as tc  # noqa: E402

# 가상의 "책상 cm → 화면 px" 변환 (약간 비스듬히 내려다보는 카메라)
TRUE_W2I = np.array([[0.0, -12.0, 320.0],
                     [-9.0, 0.0, 470.0],
                     [0.0, 0.004, 1.0]])


def w2i(x, y):
    p = TRUE_W2I @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


WORLD = [(15, -15), (15, 15), (40, -15), (40, 15), (28, 0), (20, 8)]


def test_fit_and_roundtrip():
    img = [w2i(*p) for p in WORLD]
    c = tc.TopCalib.fit(img, WORLD, (640, 480))
    assert c.mean_error() < 1e-3
    for x, y in [(25, 5), (10, -20), (35, 12)]:
        u, v = w2i(x, y)
        gx, gy = c.img_to_world(u, v)
        assert abs(gx - x) < 1e-3 and abs(gy - y) < 1e-3
        bu, bv = c.world_to_img(x, y)
        assert abs(bu - u) < 1e-3 and abs(bv - v) < 1e-3


def test_noisy_points_error_reported():
    rng = np.random.default_rng(0)
    img = [(u + rng.normal(0, 2), v + rng.normal(0, 2)) for u, v in (w2i(*p) for p in WORLD)]
    c = tc.TopCalib.fit(img, WORLD)
    assert 0 < c.mean_error() < 1.0          # 2px 흔들림 → 1cm 이내
    assert len(c.errors()) == len(WORLD)


def test_needs_four_points():
    try:
        tc.TopCalib.fit([(0, 0)] * 3, [(0, 0)] * 3)
        assert False
    except ValueError:
        pass


def test_save_load():
    c = tc.TopCalib.fit([w2i(*p) for p in WORLD], WORLD, (640, 480))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "top_calib.json")
        assert tc.TopCalib.load(p) is None
        c.save(p)
        c2 = tc.TopCalib.load(p)
        assert np.allclose(c2.H, c.H) and c2.image_size == (640, 480) and len(c2.world_pts) == 6


def test_polar_and_locate():
    r, t = tc.polar(10, 10)
    assert abs(r - 14.142) < 1e-3 and abs(t - 45) < 1e-9
    c = tc.TopCalib.fit([w2i(*p) for p in WORLD], WORLD)
    u, v = w2i(30, -5)
    det = {"box": (int(u) - 20, int(v) - 20, 40, 40), "score": 0.9, "cls": "vinyl"}
    out = tc.locate(c, [det], mode="center")
    x, y = out[0]["world"]
    assert abs(x - 30) < 0.5 and abs(y + 5) < 0.5 and "polar" in out[0] and "world" not in det


def test_drawing_runs():
    c = tc.TopCalib.fit([w2i(*p) for p in WORLD], WORLD, (640, 480))
    img = np.zeros((480, 640, 3), np.uint8)
    tc.draw_grid(img, c, center=(12, 0))
    tc.draw_points(img, c.img_pts, c.world_pts, c)
    assert img.any()
    z = tc.zoom_view(img, 5, 5)
    assert z.shape == (320, 320, 3)


def test_task_points():
    p = tc.task_points(10)
    assert p["center"] == (10.0, 0.0) and p["paper_front"] == (33.0, 0.0)
    assert p["paper_left"] == (10.0, 23.0) and p["paper_right"] == (10.0, -23.0)
    for k in ("paper_front", "paper_left", "paper_right", "arc_left45", "arc_right45"):
        x, y = p[k]
        assert abs(np.hypot(x - 10, y) - 23) < 1e-9
    c = tc.TopCalib.fit([w2i(*q) for q in WORLD], WORLD, (640, 480))
    img = np.zeros((480, 640, 3), np.uint8)
    tc.draw_papers(img, c, p)
    assert img.any()


def test_height_correction():
    # 카메라가 (20, 0) 바로 위 40cm. 높이 10cm인 점이 (30, 0)에 보이면 실제로는 20 + 10*(1-10/40) = 27.5
    x, y = tc.correct_height(30, 0, (20, 0), 40, 10)
    assert abs(x - 27.5) < 1e-9 and y == 0
    assert tc.correct_height(30, 5, None, 40, 10) == (30, 5)
    c = tc.TopCalib.fit([w2i(*p) for p in WORLD], WORLD, (640, 480))
    u, v = w2i(30, -5)
    det = {"box": (int(u) - 20, int(v) - 20, 40, 40), "score": 0.9, "cls": "yogurt"}
    g = (25.0, 0.0)
    out = tc.locate(c, [det], "center", cam_height=40, cam_pos=g, heights={"yogurt": 8})
    rx, ry = out[0]["raw_world"]
    ex, ey = tc.correct_height(rx, ry, g, 40, 4)          # 상자 중심 → 높이의 절반
    assert abs(out[0]["world"][0] - ex) < 1e-9 and abs(out[0]["world"][1] - ey) < 1e-9
    gc = tc.camera_ground_point(c, "center")
    assert gc == c.img_to_world(320, 240)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
