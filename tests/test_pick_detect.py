import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
pytest.importorskip("cv2")
import pick_detect as pk  # noqa: E402
import pixel_train as pt  # noqa: E402
from test_pixel_train import synth  # noqa: E402


class FakeArm:
    grip_open, approach_up, move_ms, lift_pose = 30, 15, 1000, [90, 90, 90, 90]

    def __init__(self):
        self.log = []

    def write(self, j, ms=None):
        j = [int(round(x)) for x in j]
        self.log.append(j)
        return j


def test_picker_returns_directly_to_init_holding():
    arm = FakeArm()
    p = pk.Picker(arm, [90, 150, 0, 0, 90, 30], None, grip_close=158)
    assert p.go_init()[-1][1] == [90, 150, 0, 0, 90, 30]
    steps = p.pick([60, 50, 30, 40, 90, 158], grasp=True)
    assert [s[0] for s in steps] == ["접근 (위쪽)", "내려가기", "집기", "살짝 들어 올리기", "초기 자세"]
    assert steps[3][1] == [60, 65, 30, 40, 90, 158]          # 접근 높이까지만, 잡은 채
    assert steps[-1][1] == [90, 150, 0, 0, 90, 158]           # 경유 없이 바로, 잡은 채
    assert all(s[1][1:5] != [90, 90, 90, 90] for s in steps)  # 똑바로 선 자세 없음
    p.go_init()
    p2 = pk.Picker(FakeArm(), [90, 150, 0, 0, 90, 30], [90, 120, 30, 30, 90, 30], 158)
    p2.go_init()
    assert p2.pick([60, 50, 30, 40, 90, 158], grasp=False)[0][0] == "경유 자세"
    p3 = pk.Picker(FakeArm(), [90, 150, 0, 0, 90, 30], None, 158, hold_after_grasp=False)
    assert p3.pick([60, 50, 30, 40, 90, 158])[-1][1] == [90, 150, 0, 0, 90, 30]


def test_target_choice_and_stable_center(tmp_path):
    U, J = synth()
    m = pt.PixelIKModel.train(U, J, mlp_kw=dict(epochs=300, patience=100), verbose=False)
    ik = pk.PixelIK(m.save(str(tmp_path / "m.npz")))
    inside = tuple(U[0])
    d = lambda c, s, ctr: {"cls": c, "score": s, "center": ctr, "box": (0, 0, 1, 1)}
    dets = [d("carton", 0.6, inside), d("vinyl", 0.9, (300, 1000)), d("vinyl", 0.5, tuple(U[1]))]
    assert pk.pick_target(dets, ik)["score"] == 0.6                 # 범위 밖 0.9는 제외
    assert pk.pick_target(dets, ik, "vinyl")["center"] == tuple(U[1])
    assert pk.pick_target(dets, ik, "yogurt") is None
    ref = d("carton", 0.6, (100, 100))
    hist = [[d("carton", 0.6, (100 + k, 100 - k))] for k in (-2, 0, 2, 4, 40)]
    c, n = pk.stable_center(hist, ref)
    assert n == 4 and np.allclose(c, (101, 99))
