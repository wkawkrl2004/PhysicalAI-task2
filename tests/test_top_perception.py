"""top_perception.py 테스트 (가짜 검출기·가상 보정으로)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
import top_calib as tc  # noqa: E402
import top_perception as tp  # noqa: E402

W2I = np.array([[0.0, -12.0, 320.0], [-9.0, 0.0, 470.0], [0.0, 0.004, 1.0]])


def w2i(x, y):
    p = W2I @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


CALIB = tc.TopCalib.fit([w2i(*p) for p in tc.task_points(7).values()], list(tc.task_points(7).values()), (640, 480))


def det_at(x, y, cls, score, size=40):
    u, v = w2i(x, y)
    return {"box": (int(u - size / 2), int(v - size / 2), size, size), "center": (u, v),
            "area": size * size, "score": score, "cls": cls}


class FakeDetector:
    def __init__(self, frames):
        self.frames, self.i = frames, 0
        self.names, self.imgsz = {0: "carton", 1: "vinyl", 2: "yogurt"}, 640

    def detect(self, frame):
        d = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return [dict(x) for x in d]


def make(frames, **cfg):
    c = {"cam_height": None, "min_frames": 3}
    c.update(cfg)
    return tp.TopPerception(c, calib=CALIB, detector=FakeDetector(frames))


def run(p, n):
    for _ in range(n):
        p.step(np.zeros((480, 640, 3), np.uint8))


def test_vote_and_order():
    scene = [det_at(25, 5, "vinyl", 0.9), det_at(15, -8, "carton", 0.8), det_at(20, 12, "yogurt", 0.85)]
    p = make([scene] * 6)
    run(p, 6)
    objs = p.objects()
    assert len(objs) == 3 and all(o["confirmed"] for o in objs)
    order = p.pick_order()
    assert [o["cls"] for o in order] == sorted([o["cls"] for o in order], key=lambda c: {"carton": 0, "yogurt": 1, "vinyl": 2}[c])
    assert abs(order[0]["x"] - 15) < 1 and abs(order[0]["y"] + 8) < 1   # 가장 가까운 우유곽
    assert order[0]["drop_to"] == "paper_right"         # 종이류(우유곽) → 오른쪽 색종이


def test_class_flicker_voted():
    frames = [[det_at(25, 0, "carton" if i % 4 == 0 else "yogurt", 0.6)] for i in range(8)]
    p = make(frames)
    run(p, 8)
    o = p.objects()[0]
    assert o["cls"] == "yogurt" and o["votes"]["carton"] > 0 and not o["ambiguous"]


def test_ambiguous_when_split():
    frames = [[det_at(25, 0, "carton" if i % 2 else "yogurt", 0.6)] for i in range(8)]
    p = make(frames)
    run(p, 8)
    o = p.objects()[0]
    assert o["ambiguous"]


def test_not_confirmed_until_min_frames_and_forget():
    frames = [[det_at(25, 0, "vinyl", 0.9)]] * 2 + [[]] * 20
    p = make(frames, forget_frames=5)
    run(p, 2)
    assert p.objects() and not p.objects()[0]["confirmed"] and p.pick_order() == []
    run(p, 10)
    assert p.objects() == []


def test_on_paper_excluded():
    front = tc.task_points(7)["paper_front"]
    scene = [det_at(front[0], front[1], "carton", 0.9), det_at(20, 5, "vinyl", 0.9)]
    p = make([scene] * 5)
    run(p, 5)
    objs = {o["cls"]: o for o in p.objects()}
    assert objs["carton"]["on_paper"] == "paper_front"
    assert [o["cls"] for o in p.pick_order()] == ["vinyl"]


def test_low_score_not_picked():
    p = make([[det_at(20, 0, "vinyl", 0.3)]] * 5, conf=0.47)
    run(p, 5)
    assert p.objects()[0]["confirmed"] and p.pick_order() == []


def test_observe_and_save(tmp=None):
    import tempfile
    scene = [det_at(25, 5, "vinyl", 0.9)]
    p = make([scene] * 30)
    order, objs = p.observe(lambda: (True, np.zeros((480, 640, 3), np.uint8)), seconds=0.2, max_frames=10)
    assert len(order) == 1
    with tempfile.TemporaryDirectory() as d:
        data = tp.save_result(objs, os.path.join(d, "o.json"))
        assert data[0]["cls"] == "vinyl" and "x" in data[0]
    img = p.draw(np.zeros((480, 640, 3), np.uint8))
    assert img.any() and "놓을 곳" in tp.describe(order[0])


def test_without_calib_uses_pixels():
    d = {"box": (100, 100, 40, 40), "center": (120, 120), "area": 1600, "score": 0.9, "cls": "vinyl"}
    p = tp.TopPerception({"min_frames": 2, "cam_height": None}, calib=False, detector=FakeDetector([[d]] * 3))
    p.calib = None
    run(p, 3)
    o = p.pick_order()[0]
    assert o["on_paper"] is None and "x" not in o


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
