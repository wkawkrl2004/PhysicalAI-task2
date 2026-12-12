"""탑뷰 카메라 + 학습 모델로 책상 위 물체를 인식하고, 여러 프레임으로 확정한다.

흐름 (프레임마다)
1. 학습 모델(best.onnx)로 검출 → [{종류, 점수, 상자}]
2. (보정 파일이 있으면) 상자 → 로봇 기준 책상 좌표 (x, y) cm, 거리 r, 각도 θ  (top_calib.py)
3. ObjectVoter: 같은 위치에 계속 나오는 검출을 "한 물체"로 묶고, 종류별 점수를 누적해서 투표
   - min_frames 이상 보이면 "확정". 종류는 누적 점수가 가장 큰 쪽
   - 1등과 2등 종류의 점수 차이가 작으면 "애매"로 표시 (확정은 하되 margin으로 알 수 있음)
4. 색종이(놓는 곳) 위에 있는 물체는 "이미 놓음"으로 표시해 집을 목표에서 뺀다
5. 집을 순서: 확정 + 색종이 위 아님 + 점수 기준 이상, 작업 영역 안 → 가까운 것부터

팔이 움직이는 동안의 프레임은 쓰지 말고, 팔을 치운 뒤 observe()로 몇 초간 모아 판단한다.
Python 3.8 이상.
"""
import json
import math
import time

import cv2 as cv
import numpy as np

from object_tracker import CONFIG, make_detector
import top_calib as tc

# 종류 → 분리수거 그룹 → 놓을 색종이. 실제 배치에 맞게 바꿀 것 (색종이 위치 이름은 top_calib.task_points)
SORT_GROUP = {"carton": "paper", "a4": "paper", "vinyl": "vinyl", "yogurt": "plastic", "yakult": "plastic"}
PAPER_FOR_GROUP = {"paper": "paper_front", "vinyl": "paper_left", "plastic": "paper_right"}

PERCEPTION_DEFAULTS = {
    "model": "best.onnx",
    "conf": 0.47,             # 학습 결과의 F1 최대 점수 기준
    "classes": None,          # 특정 종류만: 예) ["vinyl", "carton", "yogurt"]
    "match_px": 40,           # [보정 없음] 같은 물체로 볼 화면 거리 (px)
    "match_cm": 4.0,          # [보정 있음] 같은 물체로 볼 책상 거리 (cm)
    "min_frames": 5,          # 이 프레임 수 이상 보여야 확정
    "forget_frames": 15,      # 이 프레임 동안 안 보이면 목록에서 지움
    "ambiguous_margin": 0.2,  # 1등 종류 비율 - 2등 종류 비율 이 값보다 작으면 "애매"
    "paper_radius_cm": 6.0,   # 색종이 중심에서 이 거리 안이면 "이미 놓음"
    "point_mode": "center",   # 위치로 쓸 상자 점 ("center" + 높이 보정 권장)
    "cam_height": 40.0,       # 탑뷰 카메라 높이 (cm). None이면 높이 보정 안 함
    "cam_pos": "center",      # 카메라 바로 아래 책상 지점 ("center" 또는 (x, y) cm)
    "base_front": 7.0,        # J1 축 → 작업 반원 중심 (cm)
    "work_radius": 23.0,
}


class ObjectVoter:
    """프레임마다 들어오는 검출을 위치로 묶어 물체 목록을 만들고, 종류를 투표로 정한다."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.tracks = []
        self.frame = 0
        self._next_id = 1

    def _pos(self, d):
        return d["world"] if "world" in d else d["center"]

    def update(self, dets, use_world):
        self.frame += 1
        cfg = self.cfg
        gate = cfg["match_cm"] if use_world else cfg["match_px"]
        free = list(range(len(self.tracks)))
        # 점수 높은 검출부터 가장 가까운 물체에 붙인다 (한 물체에 검출 하나)
        for d in sorted(dets, key=lambda d: -d.get("score", 1.0)):
            p = self._pos(d)
            best, best_dist = None, None
            for i in free:
                t = self.tracks[i]
                dist = math.hypot(p[0] - t["pos"][0], p[1] - t["pos"][1])
                if dist <= gate and (best_dist is None or dist < best_dist):
                    best, best_dist = i, dist
            if best is None:
                t = {"id": self._next_id, "pos": tuple(p), "votes": {}, "seen": 0, "first": self.frame}
                self._next_id += 1
                self.tracks.append(t)
            else:
                free.remove(best)
                t = self.tracks[best]
                n = t["seen"]                                         # 위치는 평균
                t["pos"] = ((t["pos"][0] * n + p[0]) / (n + 1), (t["pos"][1] * n + p[1]) / (n + 1))
            t["seen"] += 1
            t["last"] = self.frame
            t["box"] = d["box"]
            cls = d.get("cls", "object")
            t["votes"][cls] = t["votes"].get(cls, 0.0) + float(d.get("score", 1.0))
        self.tracks = [t for t in self.tracks if self.frame - t["last"] <= cfg["forget_frames"]]

    def objects(self):
        """현재 물체 목록 (확정 여부, 종류, 투표 비율 포함)."""
        out = []
        for t in self.tracks:
            total = sum(t["votes"].values()) or 1.0
            ranked = sorted(t["votes"].items(), key=lambda kv: -kv[1])
            cls, top = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            margin = (top - second) / total
            out.append({
                "id": t["id"], "cls": cls, "pos": t["pos"], "box": t["box"],
                "seen": t["seen"], "visible": t["last"] == self.frame,
                "score": top / max(t["seen"], 1),               # 평균 점수
                "share": top / total, "margin": margin,
                "votes": {k: round(v, 2) for k, v in ranked},
                "confirmed": t["seen"] >= self.cfg["min_frames"],
                "ambiguous": margin < self.cfg["ambiguous_margin"],
            })
        return out


class TopPerception:
    """탑뷰 인식: 검출 + 책상 좌표 + 투표 + 색종이 제외 + 집을 순서."""

    def __init__(self, cfg=None, calib=None, detector=None):
        self.cfg = dict(PERCEPTION_DEFAULTS)
        self.cfg.update(cfg or {})
        c = self.cfg
        self.detector = detector or make_detector(dict(CONFIG, detector="onnx", onnx_path=c["model"],
                                                       yolo_conf=c["conf"], yolo_classes=c["classes"]))
        self.calib = calib if calib is not None else tc.TopCalib.load()
        self.points = tc.task_points(c["base_front"], c["work_radius"])
        self.voter = ObjectVoter(c)
        self.last_dets = []

    @property
    def has_calib(self):
        return self.calib is not None and self.calib.ready

    def reset(self):
        self.voter.reset()

    def step(self, frame):
        """프레임 하나 처리. 이번 프레임의 검출 목록을 돌려준다."""
        dets = self.detector.detect(frame)
        if self.has_calib:
            c = self.cfg
            dets = tc.locate(self.calib, dets, c["point_mode"], c["cam_height"], c["cam_pos"])
        self.last_dets = dets
        self.voter.update(dets, self.has_calib)
        return dets

    def objects(self):
        """확정/미확정 물체 목록. 보정이 있으면 x, y, r, θ, 색종이 위 여부, 놓을 곳까지."""
        objs = self.voter.objects()
        c = self.cfg
        for o in objs:
            o["group"] = SORT_GROUP.get(o["cls"], "unknown")
            o["drop_to"] = PAPER_FOR_GROUP.get(o["group"])
            o["on_paper"] = None
            if self.has_calib:
                x, y = o["pos"]
                o["x"], o["y"] = x, y
                o["r"], o["theta"] = tc.polar(x, y)
                cx, cy = self.points["center"]
                o["in_work_area"] = math.hypot(x - cx, y - cy) <= c["work_radius"] + 3.0
                near = [k for k in tc.PAPER_KEYS
                        if math.hypot(x - self.points[k][0], y - self.points[k][1]) <= c["paper_radius_cm"]]
                o["on_paper"] = near[0] if near else None
        return objs

    def pick_order(self):
        """집을 목표 순서: 확정 + 색종이 위 아님 + 점수 기준 이상, 가까운 것부터 (보정 없으면 점수순)."""
        objs = [o for o in self.objects()
                if o["confirmed"] and not o["on_paper"] and o["score"] >= self.cfg["conf"]]
        if self.has_calib:
            # 작업 영역 밖(헛상자일 가능성) → 애매한 종류 → 거리 순으로 뒤로 보냄
            return sorted(objs, key=lambda o: (not o["in_work_area"], o["ambiguous"], o["r"]))
        return sorted(objs, key=lambda o: (o["ambiguous"], -o["score"]))

    def observe(self, read_frame, seconds=2.0, max_frames=30, reset=True):
        """팔을 치운 상태에서 몇 초 동안 프레임을 모아 판단한다. (집을 순서, 전체 물체)를 돌려준다.

        read_frame: () -> (ok, frame) 함수 (예: CameraStream.read)
        """
        if reset:
            self.reset()
        t0, n = time.time(), 0
        while time.time() - t0 < seconds and n < max_frames:
            ok, frame = read_frame()
            if ok and frame is not None:
                self.step(frame)
                n += 1
            else:
                time.sleep(0.02)
        return self.pick_order(), self.objects()

    # --- 그림 ---
    def draw(self, img, show_grid=True):
        if self.has_calib and show_grid:
            tc.draw_grid(img, self.calib, center=self.points["center"], sector_r=self.cfg["work_radius"])
            tc.draw_papers(img, self.calib, self.points)
        for d in self.last_dets:                                   # 이번 프레임 검출: 얇은 회색
            x, y, w, h = d["box"]
            cv.rectangle(img, (x, y), (x + w, y + h), (170, 170, 170), 1)
        order = {o["id"]: i + 1 for i, o in enumerate(self.pick_order())}
        colors = {"carton": (255, 120, 0), "vinyl": (255, 0, 255), "yogurt": (0, 220, 220), "yakult": (0, 160, 255), "a4": (255, 255, 255)}
        for o in self.objects():
            x, y, w, h = o["box"]
            col = colors.get(o["cls"], (0, 255, 0)) if o["confirmed"] else (150, 150, 150)
            thick = 3 if o["id"] in order else 1
            cv.rectangle(img, (x, y), (x + w, y + h), col, thick)
            tag = "%s%s %.2f" % (("#%d " % order[o["id"]]) if o["id"] in order else "", o["cls"], o["score"])
            if o["ambiguous"]:
                tag += " ?"
            if o.get("on_paper"):
                tag += " (placed)"
            cv.putText(img, tag, (x, max(15, y - 6)), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv.putText(img, tag, (x, max(15, y - 6)), cv.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        return img


def describe(o):
    """물체 한 줄 설명 (화면 표시용)."""
    s = "#%d %s (%s) 점수 %.2f, %d프레임" % (o["id"], o["cls"], o["group"], o["score"], o["seen"])
    if "x" in o:
        s += " | x=%.1f, y=%.1f cm, r=%.1f cm, θ=%.0f°" % (o["x"], o["y"], o["r"], o["theta"])
    if o.get("on_paper"):
        s += " | 이미 %s 위" % o["on_paper"]
    elif o.get("drop_to"):
        s += " | 놓을 곳: %s" % o["drop_to"]
    if not o["confirmed"]:
        s += " | 확인 중"
    if o["ambiguous"]:
        s += " | 종류 애매 %s" % o["votes"]
    if "in_work_area" in o and not o["in_work_area"]:
        s += " | 작업 영역 밖"
    return s


def save_result(objs, path="top_observation.json"):
    """관찰 결과를 JSON으로 저장 (과제 실행 코드에서 읽기용)."""
    keep = ("id", "cls", "group", "drop_to", "score", "seen", "confirmed", "ambiguous", "votes",
            "x", "y", "r", "theta", "on_paper", "in_work_area", "box")
    data = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in o.items() if k in keep} for o in objs]
    with open(path, "w") as f:
        json.dump({"time": time.time(), "objects": data}, f, indent=2, ensure_ascii=False)
    return data
