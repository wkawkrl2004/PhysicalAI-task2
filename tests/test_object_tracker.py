"""object_tracker.py 동작 확인용 시뮬레이션 테스트 (카메라·로봇 없이 실행).

실행: python3 tests/test_object_tracker.py
"""
import os
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
from object_tracker import CONFIG, ObjectTracking, load_pose_config, save_pose_config  # noqa: E402

W, H, K = 640, 480, 8.0      # K: 관절 1도당 화면 이동 픽셀 (가상 카메라)
TABLE = (40, 110, 60)        # 책상 색 (BGR, 진한 초록 매트)


class SimArm:
    """명령받은 관절값을 그대로 기억하는 가상 팔."""
    dry_run = False

    def __init__(self):
        self.j = list(CONFIG["obs_pose"])

    def write6(self, joints, t):
        self.j = list(joints)

    def write(self, jid, angle, t):
        self.j[jid - 1] = int(round(angle))   # 실제 서보처럼 정수 각도


def render(arm, objs):
    """가상 카메라: 관절값에 따라 물체가 화면에서 움직인다.
    objs: [(J1 목표각, J4 목표각, 색, 반지름)]
    """
    img = np.full((H, W, 3), TABLE, np.uint8)
    noise = np.random.default_rng(0).integers(-8, 8, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for j1, j4, color, r in objs:
        cx = W / 2 + K * (arm.j[0] - j1)
        cy = H / 2 - K * (arm.j[3] - j4)
        cv.circle(img, (int(cx), int(cy)), r, color, -1)
    return img


def run(objs, steps=150, cfg=None):
    arm = SimArm()
    t = ObjectTracking(cfg, arm=arm)
    t.go_observe(wait=False)          # 실제 사용처럼 관찰 자세로 이동한 뒤 시작
    t.calibrate_table(np.full((H, W, 3), TABLE, np.uint8))
    t.enabled = True
    st = None
    for _ in range(steps):
        _, st = t.step(render(arm, objs))
        if st["aligned"]:
            break
    return arm, st


def test_single_object_converges():
    arm, st = run([(110, 15, (40, 40, 230), 35)])   # 빨간 물체
    assert st["aligned"], st
    assert abs(arm.j[0] - 110) < 2 and abs(arm.j[3] - 15) < 2, arm.j
    print("단일 물체: 정렬 완료, J1=%.1f J4=%.1f" % (arm.j[0], arm.j[3]))


def test_locks_largest_and_ignores_other():
    # 큰 물체(J1=75)를 먼저 고정하고, 작은 물체(J1=100)로 갈아타지 않아야 한다
    arm, st = run([(75, 12, (230, 230, 230), 45), (100, 20, (200, 60, 60), 25)])
    assert st["aligned"], st
    assert abs(arm.j[0] - 75) < 2 and abs(arm.j[3] - 12) < 2, arm.j
    print("두 물체: 큰 물체 유지, J1=%.1f J4=%.1f" % (arm.j[0], arm.j[3]))


def test_no_object_does_not_move():
    arm, st = run([], steps=20)
    assert not st["locked"] and arm.j == list(CONFIG["obs_pose"]), (st, arm.j)
    print("물체 없음: 팔 정지")


def test_dry_run_without_arm_lib():
    t = ObjectTracking()          # Arm_Lib이 없으면 가상 팔
    t.enabled = True
    img, st = t.step(render(SimArm(), [(95, 5, (40, 40, 230), 35)]))
    assert img.shape == (H, W, 3) and st["locked"]
    print("Arm_Lib 없이 실행: 정상")


def test_joint_limits_respected():
    # J4 범위를 10~30으로 제한하면 물체가 범위 밖(J4=40)에 있어도 30을 넘지 않아야 한다
    arm, st = run([(100, 40, (40, 40, 230), 35)], steps=80,
                  cfg={"obs_pose": [90, 135, 0, 20, 90, 30], "joint_limits": {1: (0, 180), 4: (10, 30)}})
    assert 10 <= arm.j[3] <= 30, arm.j
    print("관절 범위 제한: J4=%.1f (10~30 유지)" % arm.j[3])


def test_ignore_top_region():
    # 화면 위쪽(작업 영역 밖)에 있는 물체는 무시해야 한다
    arm = SimArm()
    t = ObjectTracking({"ignore_top_px": 200}, arm=arm)
    t.calibrate_table(np.full((H, W, 3), TABLE, np.uint8))
    img = np.full((H, W, 3), TABLE, np.uint8)
    cv.circle(img, (320, 100), 35, (40, 40, 230), -1)
    _, st = t.step(img)
    assert st["detections"] == 0 and not st["locked"], st
    print("화면 위쪽 제외: 정상")


def test_color_paper_ignored():
    # 큰 파란 색종이와 작은 빨간 물체가 있을 때, 색종이 색을 추가하면 물체만 잡아야 한다
    arm = SimArm()
    t = ObjectTracking(arm=arm)
    t.calibrate_table(np.full((H, W, 3), TABLE, np.uint8))
    img = np.full((H, W, 3), TABLE, np.uint8)
    cv.rectangle(img, (60, 120), (260, 320), (200, 90, 40), -1)      # 파란 색종이 (BGR)
    cv.circle(img, (470, 300), 30, (40, 40, 230), -1)                # 빨간 물체
    _, st = t.step(img)
    assert st["locked"] and st["center"][0] < 300, st                # 추가 전: 더 큰 색종이를 잡음
    paper = np.full((H, W, 3), (200, 90, 40), np.uint8)               # 카메라 가운데에 색종이를 보여줌
    t.add_background_color(paper)
    t.reset_target()
    _, st = t.step(img)
    assert st["detections"] == 1 and abs(st["center"][0] - 470) < 5, st
    print("색종이 무시: 정상 (물체만 검출)")


def test_gray_table_white_blue_object():
    # 회색 책상 + 조명 얼룩 + 그림자 위의 흰·파랑 물체: 물체 하나만 통째로 잡고 그림자는 무시해야 한다
    t = ObjectTracking(arm=SimArm())
    yy, xx = np.mgrid[0:H, 0:W]
    light = (110 + 40 * np.exp(-((xx - 320) ** 2 + (yy - 240) ** 2) / (2 * 220 ** 2))).astype(np.uint8)
    img = cv.merge([light, light, light])                                 # 가운데가 밝은 회색 책상
    shadow = np.zeros((H, W), np.uint8)
    cv.ellipse(shadow, (200, 360), (90, 40), 0, 0, 360, 255, -1)
    img[shadow > 0] = (img[shadow > 0] * 0.75).astype(np.uint8)            # 그림자 (어둡게 25%)
    cv.rectangle(img, (330, 200), (420, 290), (235, 235, 235), -1)       # 흰 부분
    cv.rectangle(img, (420, 200), (500, 290), (200, 90, 40), -1)         # 파란 부분 (붙어 있음)
    _, st = t.step(img)
    x, y, w, h = t.tracker.box
    assert st["detections"] == 1, st
    assert x <= 335 and x + w >= 495, t.tracker.box                      # 흰+파랑 전체가 한 물체
    print("회색 책상 흰·파랑 물체: 한 덩어리로 검출, 그림자 무시")


def test_save_load_pose(tmp="obs_pose_test.json"):
    save_pose_config([88.4, 130, 5, 10, 90, 30], {1: (40.2, 140), 4: (0, 35)}, tmp)
    cfg = load_pose_config(tmp)
    os.remove(tmp)
    assert cfg["obs_pose"] == [88, 130, 5, 10, 90, 30] and cfg["joint_limits"] == {1: (40, 140), 4: (0, 35)}, cfg
    print("자세 저장/불러오기: 정상")


def _det(x, y, cls, score, size=60):
    return {"box": (x - size // 2, y - size // 2, size, size), "center": (x, y),
            "area": size * size, "score": score, "cls": cls}


def test_prefers_higher_score_target():
    # 큰 우유곽(비닐로 잘못 본 낮은 점수)과 작은 비닐(높은 점수)이 같이 있으면 비닐을 골라야 한다
    from object_tracker import TargetTracker
    t = TargetTracker(CONFIG)
    t.update([_det(100, 100, "vinyl", 0.45, size=150), _det(400, 300, "vinyl", 0.85)])
    assert abs(t.center[0] - 400) < 1, t.center
    print("점수 높은 목표 선택: 정상")


def test_switches_from_wrong_lock():
    # 우유곽에 먼저 고정된 뒤 진짜 비닐이 나타나면 몇 프레임 뒤 비닐로 바꿔야 한다
    from object_tracker import TargetTracker
    t = TargetTracker(CONFIG)
    for _ in range(3):
        t.update([_det(100, 100, "vinyl", 0.45, size=150)])
    assert abs(t.center[0] - 100) < 1
    n = 0
    while abs(t.center[0] - 400) > 1 and n < 20:
        t.update([_det(100, 100, "vinyl", 0.45, size=150), _det(400, 300, "vinyl", 0.85)])
        n += 1
    assert abs(t.center[0] - 400) < 1, t.center
    assert n == CONFIG["switch_frames"], n
    # 비슷한 점수의 다른 물체로는 함부로 바꾸지 않아야 한다
    for _ in range(20):
        t.update([_det(400, 300, "vinyl", 0.85), _det(100, 100, "vinyl", 0.80)])
    assert abs(t.center[0] - 400) < 1, t.center
    print("잘못 고정된 목표에서 %d프레임 뒤 전환, 비슷한 점수로는 유지: 정상" % n)


def test_drops_low_score_target():
    from object_tracker import TargetTracker
    t = TargetTracker(CONFIG)
    t.update([_det(100, 100, "vinyl", 0.45)])
    for _ in range(10):
        if not t.locked:
            break
        t.update([_det(100, 100, "vinyl", 0.1)])
    assert not t.locked
    print("점수가 계속 낮은 목표 해제: 정상")


def test_onnx_model_if_available():
    # 학습한 모델이 있으면 검출 확인: WRIST_MODEL=경로/best.onnx WRIST_IMAGE=경로/사진 로 실행
    path, img_path = os.environ.get("WRIST_MODEL"), os.environ.get("WRIST_IMAGE")
    if not path or not img_path:
        print("학습 모델 테스트: 건너뜀 (WRIST_MODEL, WRIST_IMAGE 미지정)")
        return
    from object_tracker import make_detector
    det = make_detector(dict(CONFIG, detector="onnx", onnx_path=path))
    dets = det.detect(cv.imread(img_path))
    assert dets, "검출 없음"
    assert not det.detect(np.full((H, W, 3), 150, np.uint8)), "빈 화면에서 검출됨"
    print("학습 모델: %d개 검출 (최고 점수 %.2f), 빈 화면 0개" % (len(dets), max(d["score"] for d in dets)))


def test_merge_contained_boxes():
    """한 물체에 큰 상자와 작은 상자가 같이 나오면 하나로 합친다."""
    from object_tracker import _suppress_contained
    d = lambda b, s: {"box": b, "center": (0, 0), "area": b[2] * b[3], "score": s, "cls": "vinyl"}
    out = _suppress_contained([d((0, 0, 100, 100), 0.6), d((10, 10, 40, 40), 0.8), d((200, 200, 50, 50), 0.5)])
    assert len(out) == 2
    assert out[0]["box"] == (0, 0, 100, 100) and out[0]["score"] == 0.8 and out[0]["center"] == (50.0, 50.0)
    assert len(_suppress_contained([d((0, 0, 10, 10), 0.9), d((100, 100, 10, 10), 0.5)], max_det=1)) == 1
    other = dict(d((10, 10, 40, 40), 0.7), cls="carton")         # 다른 클래스는 합치지 않음
    assert len(_suppress_contained([d((0, 0, 100, 100), 0.6), other])) == 2


if __name__ == "__main__":
    test_single_object_converges()
    test_locks_largest_and_ignores_other()
    test_no_object_does_not_move()
    test_dry_run_without_arm_lib()
    test_joint_limits_respected()
    test_ignore_top_region()
    test_color_paper_ignored()
    test_gray_table_white_blue_object()
    test_save_load_pose()
    test_prefers_higher_score_target()
    test_switches_from_wrong_lock()
    test_drops_low_score_target()
    test_merge_contained_boxes()
    test_onnx_model_if_available()
    print("모든 테스트 통과")
