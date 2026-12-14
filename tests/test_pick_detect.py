import math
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


def test_wrist_rule_and_wrap():
    assert pk.wrap90(100) == -80 and pk.wrap90(-90) == 90 and pk.wrap90(45) == 45

    class IK:
        u0, v0 = 300.0, 330.0
    ik = IK()
    # 정면(위쪽) 물체: 팔 방향 = 90도. 긴 변이 세로(90도)면 손목 그대로
    assert pk.arm_direction(ik, 300, 150) == 90.0
    assert pk.wrist_j5(90, 90, 300, 150, ik)[0] == 90
    j5, d = pk.wrist_j5(90, 60, 300, 150, ik)                # 30도 틀어짐
    assert d == -30 and j5 == 60
    assert pk.wrist_j5(90, 60, 300, 150, ik, sign=-1)[0] == 120
    assert pk.wrist_j5(90, 0, 300, 150, ik, offset=90)[0] == 90   # 기준이 '수직'이면 가로 물체는 그대로
    assert 0 <= pk.wrist_j5(10, 0, 300, 150, ik)[0] <= 180


def test_plan_grasp_by_class(tmp_path):
    U, J = synth()
    m = pt.PixelIKModel.train(U, J, mlp_kw=dict(epochs=300, patience=100), verbose=False)
    ik = pk.PixelIK(m.save(str(tmp_path / "m.npz")))
    u, v = U[0]
    base, _, _ = ik.predict(u, v)
    det = {"cls": "carton", "center": (u, v), "long_axis": (pk.arm_direction(ik, u, v) + 40) % 180, "aspect": 2.0}
    j, notes = pk.plan_grasp(ik, det, u, v, pk.CLASS_RULES["carton"])
    assert abs(j[4] - (base[4] + 40)) < 1e-6 or abs(j[4] - (base[4] + 40 - 180)) < 1e-6
    assert j[5] == 180 and len(notes) == 3                               # 손목, 회전 들기, 그리퍼 끝까지 (고정)
    j2, _ = pk.plan_grasp(ik, dict(det, aspect=1.05), u, v, pk.CLASS_RULES["carton"])   # 정사각형 → 손목 그대로
    assert j2[4] == base[4]
    j3, _ = pk.plan_grasp(ik, dict(det, cls="yogurt"), u, v, pk.CLASS_RULES["yogurt"])  # 눕힌 요거트(길쭉): 손목 회전
    assert j3[4] != base[4] and j3[5] == 180                                          # 속이 빈 컵은 끝까지
    j4, _ = pk.plan_grasp(ik, dict(det, cls="vinyl"), u, v, pk.CLASS_RULES["vinyl"])    # 비닐은 손목 회전
    assert j4[4] != base[4]
    dj = pk.drop_joints(ik, (u, v), approach_up=15)
    assert len(dj) == 5 and dj[1] >= base[1]


def test_picker_drop():
    class A(FakeArm):
        def grip(self, value, ms=500):
            self.log.append(("grip", value))
            return value
    arm = A()
    p = pk.Picker(arm, [90, 150, 0, 0, 90, 30], None, None)
    steps = p.pick([60, 50, 30, 40, 70, 150], grasp=True, drop=[20, 80, 30, 30, 90])
    names = [s[0] for s in steps]
    assert names == ["접근 (위쪽)", "내려가기", "집기", "살짝 들어 올리기", "들고 옮길 높이", "색종이 쪽으로 회전",
                     "색종이 위 (조금 높게)", "버릴 위치로 내리기", "놓기", "색종이에서 위로 빠지기", "초기 자세"]
    assert steps[names.index("색종이에서 위로 빠지기")][1] == [20, 90, 30, 40, 70, 30]   # 들어온 높은 자세, 그리퍼 염
    assert steps[2][1][4] == 70 and steps[2][1][5] == 150           # 손목·그리퍼 예측값 그대로 사용
    assert steps[-1][1] == [90, 150, 0, 0, 90, 30]                  # 놓은 뒤 그리퍼 연 채 초기 자세


def test_obb_decode_synthetic():
    det = pk.Detector.__new__(pk.Detector)
    det.names, det.conf, det.iou = {0: "a4", 1: "carton"}, 0.5, 0.5
    # 후보 2개 (letterbox 좌표): carton 30도, 점수 0.9 / 겹치는 약한 후보 0.6 → NMS로 하나
    pred = np.array([[320, 300, 120, 50, 0.1, 0.9, np.radians(30)],
                     [322, 301, 118, 52, 0.05, 0.6, np.radians(32)]], float)
    cls, score = pred[:, 4:6].argmax(1), pred[:, 4:6].max(1)
    dets = det._obb_dets(pred, cls, score, 1.0, 0, 80, 640, 480)
    assert len(dets) == 1 and dets[0]["cls"] == "carton"
    assert abs(dets[0]["center"][1] - 220) < 1e-6 and abs(dets[0]["long_axis"] - 30) < 1e-3
    assert abs(dets[0]["aspect"] - 2.4) < 1e-6 and dets[0]["corners"].shape == (4, 2)


def test_sort_helpers(tmp_path):
    class IK:
        def in_range(self, u, v):
            return v < 300
    d = lambda c, s, ctr: {"cls": c, "score": s, "center": ctr, "box": (0, 0, 1, 1)}
    dets = [d("vinyl", 0.9, (300, 75)),       # 정면 색종이 위 → 이미 놓음
            d("vinyl", 0.6, (200, 200)),
            d("yakult", 0.8, (250, 150)),
            d("yogurt", 0.95, (100, 350)),    # 범위 밖
            d("a4", 0.99, (320, 200))]        # 종이류 → right 자세 없음
    papers = {"front": (300, 70), "left": (90, 300), "right": (540, 300)}
    drops = {"front": [1, 2, 3, 4, 5], "left": [5, 4, 3, 2, 1]}    # 비닐·플라스틱 자세만 (종이류 없음)
    assert pk.near_paper((300, 75), papers) == "front" and pk.near_paper((200, 200), papers) is None
    c = pk.sort_candidates(dets, IK(), pk.CLASS_TO_PAPER, drops, papers, order="score")
    assert [x["cls"] for x in c] == ["yakult", "vinyl"]
    c = pk.sort_candidates(dets, IK(), pk.CLASS_TO_PAPER, drops, papers, skip=[("yakult", 255, 150)], order="score")
    assert [x["cls"] for x in c] == ["vinyl"]
    p = str(tmp_path / "drop.json")
    pk.save_drop_poses({"front": [90.4, 40, 60, 40, 90, 150]}, p)
    assert pk.load_drop_poses(p) == {"front": [90.0, 40.0, 60.0, 40.0, 90.0]}
    assert pk.load_drop_poses(str(tmp_path / "none.json")) == {}


def test_picker_drop_carries_higher():
    class A(FakeArm):
        def grip(self, value, ms=500):
            return value
    p = pk.Picker(A(), [90, 150, 0, 0, 90, 30], None, None)
    steps = p.pick([60, 50, 30, 40, 70, 150], grasp=True, drop=[20, 80, 30, 30, 90])
    names = [s[0] for s in steps]
    assert names.index("들고 옮길 높이") == names.index("살짝 들어 올리기") + 1
    st_ = {n: q for n, q in steps}
    assert st_["들고 옮길 높이"][1] == 90                            # 50 + 15 + 30 → 수직 90까지만
    assert st_["색종이 쪽으로 회전"][:2] == [20, 90]                  # 높은 채로 몸통만 돌림
    assert st_["색종이 위 (조금 높게)"] == [20, 90, 30, 30, 90, 150]  # 놓는 자세보다 높게 (80 + 15 → 수직 90까지만)
    assert st_["버릴 위치로 내리기"] == [20, 80, 30, 30, 90, 150]     # 그 자리에서 내려놓기
    p0 = pk.Picker(A(), [90, 150, 0, 0, 90, 30], None, None, drop_hover=0)
    n0 = [s[0] for s in p0.pick([60, 50, 30, 40, 70, 150], grasp=True, drop=[20, 80, 30, 30, 90])]
    assert "색종이 위 (조금 높게)" not in n0 and "버릴 위치로 내리기" in n0
    for q in (q for n, q in steps):                                 # 어깨를 세운 채 팔을 곧게 펴지 않음 (카메라)
        assert not (q[1] >= 85 and q[2] >= 60)


def test_go_init_staged_avoids_upright():
    class A(FakeArm):
        last = None

        def current(self):
            return list(self.last) if self.last else None

        def write(self, j, ms=None):
            j = super().write(j, ms)
            self.last = list(j)
            return j
    arm = A()
    arm.last = [40, 40, 60, 40, 90, 150]                     # 색종이 위 같은 앞으로 뻗은 자세
    p = pk.Picker(arm, [90, 150, 0, 0, 90, 30], None, None)
    steps = p.go_init()
    poses = [s[1] for s in steps]
    assert [s[0] for s in steps] == ["초기 자세로: 어깨 들기", "초기 자세로: J3", "초기 자세로: J1",
                                     "초기 자세로: J2=100", "초기 자세로: J4", "초기 자세로: J2"]
    assert poses[0] == [40, 70, 60, 40, 90, 30]              # 먼저 어깨만 30도 들어 바닥에서 띄움
    assert poses[1] == [40, 70, 0, 40, 90, 30]               # 팔꿈치만 접기 (손목은 아직 — 앞에서 접으면 바닥 긁음)
    assert poses[2] == [90, 70, 0, 40, 90, 30] and poses[3] == [90, 100, 0, 40, 90, 30]
    assert poses[4] == [90, 100, 0, 0, 90, 30]               # 어깨를 100까지만 세운 상태에서 손목 접기
    assert poses[-1] == [90, 150, 0, 0, 90, 30]              # 다 접힌 채로 어깨를 초기 자세로
    for q in poses:
        assert not (q[1] < 90 and q[3] < 40)                 # 어깨가 앞쪽일 때 손목 안 접음 (바닥)
        assert not (q[1] > 100 and q[3] > 0)                 # 손목을 편 채로 100 넘게 안 넘김 (카메라)
    arm.last = [40, 80, 50, 40, 90, 150]                     # 들어도 수직(90)까지만
    assert p.go_init()[0][1][1] == 90
    arm.last = [40, 80, 60, 40, 90, 150]                     # 팔꿈치가 펴져 있으면(J3 ≥ 60) 75까지만 → 이미 넘어서 안 듦
    assert p.go_init()[0][0] != "초기 자세로: 어깨 들기"
    p3 = pk.Picker(A(), [90, 150, 0, 0, 90, 30], None, None, return_order=["J2=120", "J2"])
    p3.arm.last = [90, 60, 20, 20, 90, 30]
    assert [s[1][1] for s in p3.go_init()] == [120, 150, 150]          # 마지막은 정확한 초기 자세로
    assert p.go_init()[-1][0] == "초기 자세"                  # 이미 초기 자세면 한 번만
    p2 = pk.Picker(A(), [90, 150, 0, 0, 90, 30], None, None, return_order=[])
    assert [s[0] for s in p2.go_init()] == ["초기 자세"]


def test_arm_read_retries_flaky_servo():
    import random
    rnd = random.Random(0)

    class Dev:
        def Arm_serial_servo_read(self, i):
            return None if rnd.random() < 0.6 else [100, 60, 40, 30, 90, 150][i - 1]
    arm = pk.Arm.__new__(pk.Arm)
    arm.dev = Dev()
    assert arm.read(timeout=2.0) == [100, 60, 40, 30, 90, 150]   # 60%가 실패해도 다시 읽어서 다 채움

    class Dead(Dev):
        def Arm_serial_servo_read(self, i):
            return None if i == 3 else 50
    arm.dev = Dead()
    j = arm.read(timeout=0.3)
    assert j[2] is None and all(v == 50 for k, v in enumerate(j) if k != 2)   # 끝내 안 되는 관절만 None


def test_paper_pixels_file(tmp_path):
    p = str(tmp_path / "pp.json")
    pk.save_paper_pixels({"front": (300.4, 70), "left": None, "right": (540, 300)}, p)
    assert pk.load_paper_pixels(p) == {"front": (300.0, 70.0), "right": (540.0, 300.0)}
    assert pk.load_paper_pixels(str(tmp_path / "none.json")) == {}


def test_paper_size_from_layout():
    papers = {"left": (50, 270), "right": (510, 270)}             # 460 px / 46 cm = 10 px/cm
    assert abs(pk.paper_px_per_cm(papers) - 10.0) < 1e-6
    papers["front"] = (280, 270 - 230)                            # 정면: 좌우 중앙에서 23 cm 앞 → 대각 32.5 cm
    assert abs(pk.paper_px_per_cm(papers) - 10.0) < 0.05
    assert pk.paper_px_per_cm({"left": (0, 0)}) is None
    half = (6 / 2 + 1) * 10                                       # 6 cm 색종이 + 여유 1 cm → 반폭 40 px
    assert pk.near_paper((50 + 39, 270 - 39), papers, half=half) == "left"     # 정사각형 모서리 근처도 '놓음'
    assert pk.near_paper((50 + 45, 270), papers, half=half) is None


def test_class_offset(tmp_path):
    U, J = synth()
    m = pt.PixelIKModel.train(U, J, mlp_kw=dict(epochs=200, patience=100), verbose=False)
    ik = pk.PixelIK(m.save(str(tmp_path / "m.npz")))
    u, v = U[0]
    base, _, _ = ik.predict(u, v)
    det = {"cls": "a4", "center": (u, v), "aspect": 1.0}
    j, notes = pk.plan_grasp(ik, det, u, v, pk.CLASS_RULES["a4"])
    assert abs(j[1] - (base[1] - 3)) < 1e-6 and j[0] == base[0] and j[2] == base[2]
    assert any("보정 J2 -3" in n for n in notes)
    j2, _ = pk.plan_grasp(ik, det, u, v, dict(pk.CLASS_RULES["a4"], offset={"J2": -2, "J4": 4}))
    assert abs(j2[1] - (base[1] - 2)) < 1e-6 and abs(j2[3] - min(180, base[3] + 4)) < 1e-6


def test_return_from_straight_elbow_drop_pose():
    class A(FakeArm):
        last = None

        def current(self):
            return list(self.last) if self.last else None

        def write(self, j, ms=None):
            j = super().write(j, ms)
            self.last = list(j)
            return j
    arm = A()
    arm.last = [25, 60, 90, 83, 89, 30]                       # 실제 오른쪽 색종이 놓는 자세 (팔꿈치 펴짐)
    steps = pk.Picker(arm, [90, 150, 0, 0, 90, 30], None, None).go_init()
    assert steps[0] == ("초기 자세로: 어깨 들기", [25, 75, 90, 83, 89, 30])   # 펴진 팔은 75까지만
    for _, q in steps:
        assert not (q[1] >= 85 and q[2] >= 60)                # 어깨 세운 채 팔 펴진 자세 없음


def test_rotate_lift_and_cap(tmp_path):
    U, J = synth()
    m = pt.PixelIKModel.train(U, J, mlp_kw=dict(epochs=200, patience=100), verbose=False)
    ik = pk.PixelIK(m.save(str(tmp_path / "m.npz")))
    u, v = U[0]
    base, _, _ = ik.predict(u, v)
    arm_dir = pk.arm_direction(ik, u, v)
    det = {"cls": "vinyl", "center": (u, v), "aspect": 2.0}
    rule = dict(pk.CLASS_RULES["vinyl"], rotate_lift=2, rotate_scale=1.0, offset={})   # 손목 회전 들기만 따로 시험
    j0, _ = pk.plan_grasp(ik, det, u, v, rule, angle=arm_dir)               # 팔 방향과 나란함 → 회전·들기 없음
    assert abs(j0[1] - base[1]) < 1e-6 and abs(j0[4] - base[4]) < 1e-6
    j90, notes = pk.plan_grasp(ik, det, u, v, rule, angle=(arm_dir + 90) % 180)   # 90도 → J2 +2
    assert abs(j90[1] - (base[1] + 2)) < 1e-6 and any("J2 +2.0" in n for n in notes)
    j30, _ = pk.plan_grasp(ik, det, u, v, rule, angle=(arm_dir + 30) % 180)       # 30도 → +1
    assert abs(j30[1] - (base[1] + 1)) < 1e-6
    jc, _ = pk.plan_grasp(ik, det, u, v, dict(rule, rotate_max=45), angle=(arm_dir + 80) % 180)
    assert abs(abs(jc[4] - base[4]) - 45) < 1e-6                             # 회전 45도로 제한
    js, notes = pk.plan_grasp(ik, det, u, v, dict(rule, rotate_scale=0.6), angle=(arm_dir + 90) % 180)
    assert abs(abs(js[4] - base[4]) - 54) < 1e-6                             # 90도의 60%만 회전
    up = 2 * math.sin(math.radians(54))
    assert abs(js[1] - (base[1] + up)) < 1e-6                                # 들기도 줄어든 회전 기준
    assert pk.CLASS_RULES["vinyl"]["rotate_scale"] == 0.6
    assert "rotate_scale" not in pk.CLASS_RULES["carton"]                    # 우유곽은 그대로 수직


def test_sort_near_first_and_scene_counts():
    class IK:
        u0, v0 = 300.0, 330.0

        def in_range(self, u, v):
            return 100 <= math.hypot(u - 300, v - 330) <= 260
    d = lambda c, s, ctr: {"cls": c, "score": s, "center": ctr, "box": (0, 0, 1, 1)}
    dets = [d("vinyl", 0.95, (300, 100)),        # 거리 230 (멀다, 점수 높음)
            d("yakult", 0.6, (300, 200)),        # 거리 130 (가깝다)
            d("carton", 0.8, (450, 250)),        # 거리 ~170
            d("a4", 0.9, (300, 40)),             # 거리 290 → 경계 밖
            d("yogurt", 0.9, (540, 300))]        # 오른쪽 색종이 위 → 완료
    papers = {"right": (540, 300)}
    drops = {"front": [0] * 5, "left": [0] * 5, "right": [0] * 5}
    c = pk.sort_candidates(dets, IK(), pk.CLASS_TO_PAPER, drops, papers, half=40)
    assert [x["cls"] for x in c] == ["yakult", "carton", "vinyl"]           # 가까운 순
    c2 = pk.sort_candidates(dets, IK(), pk.CLASS_TO_PAPER, drops, papers, half=40, order="score")
    assert [x["cls"] for x in c2] == ["vinyl", "carton", "yakult"]
    assert pk.scene_counts(dets, IK(), pk.CLASS_TO_PAPER, papers, half=40) == (1, 1, 3)   # 완료 1, 제외 1, 남음 3


def test_last_classes_after_others():
    class IK:
        u0, v0 = 300.0, 330.0

        def in_range(self, u, v):
            return True
    d = lambda c, ctr: {"cls": c, "score": 0.9, "center": ctr, "box": (0, 0, 1, 1)}
    dets = [d("vinyl", (300, 250)), d("yakult", (300, 200)), d("vinyl", (300, 150)), d("carton", (300, 100))]
    drops = {"front": [0] * 5, "left": [0] * 5, "right": [0] * 5}
    f = lambda **kw: [(x["cls"], x["center"][1]) for x in
                      pk.sort_candidates(dets, IK(), pk.CLASS_TO_PAPER, drops, {}, **kw)]
    assert f() == [("vinyl", 250), ("yakult", 200), ("vinyl", 150), ("carton", 100)]     # 그냥 거리순
    assert f(last_classes=("vinyl",)) == [("yakult", 200), ("carton", 100), ("vinyl", 250), ("vinyl", 150)]
    # 못 집어 미룬 물체는 비닐보다도 뒤
    tried = [("yakult", 300, 200)] * 2
    assert f(last_classes=("vinyl",), tried=tried, max_tries=2)[-1] == ("yakult", 200)


def test_failed_objects_go_last_then_give_up():
    class IK:
        u0, v0 = 300.0, 330.0

        def in_range(self, u, v):
            return True
    d = lambda c, ctr: {"cls": c, "score": 0.9, "center": ctr, "box": (0, 0, 1, 1)}
    dets = [d("yakult", (300, 200)), d("carton", (450, 250)), d("vinyl", (300, 100))]   # 가까운 순: yakult, carton, vinyl
    drops = {"front": [0] * 5, "left": [0] * 5, "right": [0] * 5}
    f = lambda tried: [x["cls"] for x in pk.sort_candidates(dets, IK(), pk.CLASS_TO_PAPER, drops, {}, tried=tried,
                                                            max_tries=2, give_up=4)]
    assert f([]) == ["yakult", "carton", "vinyl"]
    assert f([("yakult", 302, 201)]) == ["yakult", "carton", "vinyl"]        # 1번 실패: 그대로
    assert f([("yakult", 302, 201)] * 2) == ["carton", "vinyl", "yakult"]    # 2번: 맨 뒤로 (남은 게 없으면 다시)
    assert f([("yakult", 302, 201)] * 4) == ["carton", "vinyl"]              # 4번: 포기


def test_upright_yogurt_grips_near_rim(tmp_path):
    U, J = synth()
    m = pt.PixelIKModel.train(U, J, mlp_kw=dict(epochs=200, patience=100), verbose=False)
    ik = pk.PixelIK(m.save(str(tmp_path / "m.npz")))
    u, v = U[5]
    arm = pk.arm_direction(ik, u, v)
    rule = pk.CLASS_RULES["yogurt"]
    det = {"cls": "yogurt", "center": (u, v), "aspect": 1.05}                     # 위에서 정사각형 = 세워짐
    j, notes = pk.plan_grasp(ik, det, u, v, rule, angle=(arm + 70) % 180, px_per_cm=10)
    L = math.hypot(ik.u0 - u, ik.v0 - v)
    nu, nv = u + (ik.u0 - u) / L * 25, v + (ik.v0 - v) / L * 25                    # 회전축 쪽으로 2.5 cm (25 px)
    jn, _, _ = ik.predict(nu, nv)
    assert abs(j[1] - jn[1]) < 1e-6 or any("J2" in n for n in notes)              # 옮긴 점의 자세
    assert abs(j[0] - jn[0]) < 1e-6
    assert any("세워짐" in n for n in notes) and j[5] == 180
    assert abs(abs(j[4] - jn[4]) - 20) < 1e-6                                     # 70도 틀어짐 → 가까운 변으로 -20도만


def test_vinyl_default_lower(tmp_path):
    U, J = synth()
    m = pt.PixelIKModel.train(U, J, mlp_kw=dict(epochs=200, patience=100), verbose=False)
    ik = pk.PixelIK(m.save(str(tmp_path / "m.npz")))
    u, v = U[0]
    base, _, _ = ik.predict(u, v)
    det = {"cls": "vinyl", "center": (u, v), "aspect": 1.0}                   # 회전 없음
    j, notes = pk.plan_grasp(ik, det, u, v, pk.CLASS_RULES["vinyl"])
    assert abs(j[1] - (base[1] - 2)) < 1e-6 and any("보정 J2 -2" in n for n in notes)


def test_approach_keeps_forearm_direction():
    arm = FakeArm()
    p = pk.Picker(arm, [90, 150, 0, 0, 90, 30], None, None, approach_j3=-1)
    steps = p.pick([60, 40, 50, 30, 90, 150], grasp=True)
    st_ = dict(steps)
    assert st_["접근 (위쪽)"][:4] == [60, 55, 35, 30]                # J2 +15, J3 -15 (J2+J3 그대로)
    assert st_["내려가기"][:4] == [60, 40, 50, 30]
    assert pk.Picker(FakeArm(), [90, 150, 0, 0, 90, 30], None, None).pick([60, 40, 50, 30, 90, 150], False)[0][1][2] == 50
