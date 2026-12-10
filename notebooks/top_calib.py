"""탑뷰 카메라 화면 좌표(픽셀) ↔ 책상 좌표(cm) 변환 (호모그래피).

책상 좌표 정의 (로봇 기준)
- 원점: Dofbot 바닥(J1 회전축) 중심
- x: 로봇 앞쪽 (J1 = 90°일 때 팔이 향하는 방향), cm
- y: 로봇 왼쪽 (로봇 뒤에서 앞을 볼 때 왼쪽), cm
- r = √(x² + y²): J1 축에서 물체까지 거리, θ = atan2(y, x): 앞쪽 기준 각도 (왼쪽이 +)

책상 위 실제 위치를 아는 점 4개 이상을 화면에서 찍으면 변환 행렬 H를 구한다.
책상 평면 위의 점만 정확하다. 높은 물체의 윗면은 카메라 쪽으로 기울어 보이므로
위치는 상자 중심보다 "바닥에 닿은 부분"에 가까운 점을 쓰는 것이 좋다 (box_point 참고).
Python 3.8 이상.
"""
import json
import math
import os

import cv2 as cv
import numpy as np

CALIB_FILE = "top_calib.json"


class TopCalib:
    def __init__(self, H=None, image_size=None, img_pts=None, world_pts=None):
        self.H = None if H is None else np.asarray(H, np.float64)
        self.Hinv = None if H is None else np.linalg.inv(self.H)
        self.image_size = image_size          # (W, H)
        self.img_pts = [tuple(map(float, p)) for p in (img_pts or [])]
        self.world_pts = [tuple(map(float, p)) for p in (world_pts or [])]

    @property
    def ready(self):
        return self.H is not None

    # --- 보정 ---
    @classmethod
    def fit(cls, img_pts, world_pts, image_size=None):
        """화면 점(픽셀)과 책상 점(cm) 4쌍 이상으로 H를 구한다."""
        if len(img_pts) < 4 or len(img_pts) != len(world_pts):
            raise ValueError("점이 4개 이상, 화면 점과 책상 점의 개수가 같아야 해요 (지금 %d, %d)"
                             % (len(img_pts), len(world_pts)))
        src = np.asarray(img_pts, np.float64).reshape(-1, 1, 2)
        dst = np.asarray(world_pts, np.float64).reshape(-1, 1, 2)
        H, _ = cv.findHomography(src, dst, 0)
        if H is None:
            raise ValueError("변환을 구하지 못했어요. 점들이 한 줄 위에 있지 않게 넓게 퍼뜨려 주세요.")
        return cls(H, image_size, img_pts, world_pts)

    def errors(self):
        """보정에 쓴 점마다 (예측 책상 좌표, 오차 cm)."""
        out = []
        for (u, v), (x, y) in zip(self.img_pts, self.world_pts):
            px, py = self.img_to_world(u, v)
            out.append(((px, py), math.hypot(px - x, py - y)))
        return out

    def mean_error(self):
        e = [err for _, err in self.errors()]
        return float(np.mean(e)) if e else float("nan")

    # --- 변환 ---
    def img_to_world(self, u, v):
        p = self.H @ np.array([u, v, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def world_to_img(self, x, y):
        p = self.Hinv @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    # --- 저장 ---
    def save(self, path=CALIB_FILE):
        data = {"H": self.H.tolist(), "image_size": list(self.image_size) if self.image_size else None,
                "img_pts": self.img_pts, "world_pts": self.world_pts, "mean_error_cm": self.mean_error()}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return data

    @classmethod
    def load(cls, path=CALIB_FILE):
        """저장된 보정을 불러온다. 파일이 없으면 None."""
        if not os.path.exists(path):
            return None
        with open(path) as f:
            d = json.load(f)
        return cls(d["H"], tuple(d["image_size"]) if d.get("image_size") else None,
                   d.get("img_pts"), d.get("world_pts"))


def polar(x, y):
    """책상 좌표 → (r cm, θ 도). θ는 로봇 앞쪽 기준, 왼쪽이 +."""
    return math.hypot(x, y), math.degrees(math.atan2(y, x))


def box_point(det, mode="bottom"):
    """검출 상자에서 위치로 쓸 화면 점.

    "center": 상자 중심. 카메라가 거의 바로 위에서 볼 때.
    "bottom": 상자 아래쪽 가운데에서 조금 위 (높이 4/5 지점). 카메라가 비스듬히 볼 때 바닥 위치에 더 가깝다.
    """
    x, y, w, h = det["box"]
    if mode == "center":
        return x + w / 2.0, y + h / 2.0
    return x + w / 2.0, y + h * 0.8


# 물체 종류별 대략적인 높이 (cm). 실제 물체를 재서 고칠 것
OBJ_HEIGHT = {"a4": 1.0, "carton": 7.0, "vinyl": 1.0, "yakult": 4.0, "yogurt": 7.0}


def camera_ground_point(calib, cam_pos="center"):
    """탑뷰 카메라 바로 아래 책상 지점 (cm).

    cam_pos="center": 카메라가 거의 수직으로 내려다본다고 보고 화면 가운데를 쓴다.
    (x, y)를 주면 그 값을 쓴다 (실을 늘어뜨려 카메라 바로 아래를 재면 정확하다).
    """
    if cam_pos is None:
        return None
    if isinstance(cam_pos, str):
        W, H = calib.image_size or (640, 480)
        return calib.img_to_world(W / 2.0, H / 2.0)
    return float(cam_pos[0]), float(cam_pos[1])


def correct_height(x, y, ground, cam_height, h):
    """높이 h(cm)인 점이 책상 위 (x, y)에 있는 것처럼 보일 때, 실제 바닥 위치.

    카메라에서 보면 높은 점일수록 카메라 바로 아래 지점(ground)에서 바깥쪽으로 밀려 보인다.
    실제 위치 = ground + (보이는 위치 - ground) × (1 - h / cam_height)
    """
    if ground is None or not cam_height or not h:
        return x, y
    k = 1.0 - float(h) / float(cam_height)
    return ground[0] + (x - ground[0]) * k, ground[1] + (y - ground[1]) * k


def locate(calib, dets, mode="center", cam_height=None, cam_pos="center", heights=None):
    """검출 목록에 책상 좌표를 붙인다: d["world"]=(x, y), d["polar"]=(r, θ).

    cam_height(cm)를 주면 물체 높이에 따른 어긋남을 고친다 (높이차 보정).
    상자 중심은 대략 물체 높이의 절반 지점이 보인 것이라고 보고 h/2로 보정한다.
    heights: {클래스: 높이 cm}. 없으면 OBJ_HEIGHT.
    """
    heights = OBJ_HEIGHT if heights is None else heights
    ground = camera_ground_point(calib, cam_pos) if cam_height else None
    out = []
    for d in dets:
        d = dict(d)
        x, y = calib.img_to_world(*box_point(d, mode))
        if ground is not None:
            h = heights.get(d.get("cls"), 0.0)
            if mode == "center":
                h = h / 2.0
            d["raw_world"] = (x, y)
            x, y = correct_height(x, y, ground, cam_height, h)
        d["world"], d["polar"] = (x, y), polar(x, y)
        out.append(d)
    return out


def _poly(calib, pts):
    q = [calib.world_to_img(x, y) for x, y in pts]
    return np.array([[int(round(u)), int(round(v))] for u, v in q], np.int32)


def draw_grid(img, calib, radii=(10, 20, 30), center=None, sector_r=23.0, step_cm=10, extent=40):
    """책상 좌표 격자를 화면에 겹쳐 그린다 (보정이 맞는지 눈으로 확인용).

    - 회색: 10cm 간격 격자, 노란 선: x축(앞쪽)·y축(왼쪽)
    - 하늘색 원호: J1 축에서 radii(cm) 거리
    - 분홍 원호: 작업 영역 (center를 중심으로 반지름 sector_r인 반원, 로봇 앞쪽)
    """
    H_, W_ = img.shape[:2]

    def inside(p):
        return -W_ < p[0] < 2 * W_ and -H_ < p[1] < 2 * H_

    for g in range(-extent, extent + 1, step_cm):
        for a, b in ((((g, -extent), (g, extent))), (((0, g), (extent, g)))):
            line = [(a[0] + (b[0] - a[0]) * t / 20.0, a[1] + (b[1] - a[1]) * t / 20.0) for t in range(21)]
            line = [p for p in line if p[0] >= 0]
            if len(line) > 1:
                poly = _poly(calib, line)
                if all(inside(p) for p in poly):
                    cv.polylines(img, [poly], False, (120, 120, 120), 1)
    for r in radii:
        arc = [(r * math.cos(math.radians(t)), r * math.sin(math.radians(t))) for t in range(-90, 91, 5)]
        poly = _poly(calib, arc)
        if all(inside(p) for p in poly):
            cv.polylines(img, [poly], False, (255, 200, 0), 1)
            u, v = poly[len(poly) // 2]
            cv.putText(img, "%dcm" % r, (int(u) + 3, int(v) - 3), cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)
    if center is not None:
        cx, cy = center
        arc = [(cx + sector_r * math.cos(math.radians(t)), cy + sector_r * math.sin(math.radians(t)))
               for t in range(-90, 91, 5)]
        cv.polylines(img, [_poly(calib, arc)], True, (255, 0, 255), 2)
    o = _poly(calib, [(0, 0), (10, 0), (0, 10)])
    if all(inside(p) for p in o):
        cv.arrowedLine(img, tuple(map(int, o[0])), tuple(map(int, o[1])), (0, 255, 255), 2)
        cv.arrowedLine(img, tuple(map(int, o[0])), tuple(map(int, o[2])), (0, 255, 255), 2)
        cv.putText(img, "x", tuple(map(int, o[1])), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv.putText(img, "y", tuple(map(int, o[2])), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return img


def draw_points(img, img_pts, world_pts, calib=None):
    """보정에 쓴 점들을 번호와 함께 그린다. calib이 있으면 예측 위치(빨간 x)도 그린다."""
    for i, ((u, v), (x, y)) in enumerate(zip(img_pts, world_pts)):
        cv.circle(img, (int(u), int(v)), 6, (0, 255, 0), 2)
        cv.putText(img, "%d (%.0f,%.0f)" % (i + 1, x, y), (int(u) + 8, int(v) - 8),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv.putText(img, "%d (%.0f,%.0f)" % (i + 1, x, y), (int(u) + 8, int(v) - 8),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if calib is not None and calib.ready:
            pu, pv = calib.world_to_img(x, y)
            cv.drawMarker(img, (int(pu), int(pv)), (0, 0, 255), cv.MARKER_TILTED_CROSS, 12, 2)
    return img


def zoom_view(frame, u, v, half=40, scale=4):
    """(u, v) 주변을 확대한 그림 (점을 정확히 맞추기용). 가운데에 십자."""
    H_, W_ = frame.shape[:2]
    pad = cv.copyMakeBorder(frame, half, half, half, half, cv.BORDER_CONSTANT, value=(0, 0, 0))
    u, v = int(round(u)), int(round(v))
    crop = pad[v:v + 2 * half, u:u + 2 * half]
    z = cv.resize(crop, (2 * half * scale, 2 * half * scale), interpolation=cv.INTER_NEAREST)
    c = half * scale
    cv.line(z, (c, 0), (c, 2 * c), (0, 0, 255), 1)
    cv.line(z, (0, c), (2 * c, c), (0, 0, 255), 1)
    return z


def task_points(base_front=7.0, radius=23.0):
    """과제 배치의 기준점들 (로봇 기준 책상 좌표, cm).

    base_front: J1 축 중심에서 로봇 바닥 앞 가장자리 가운데(= 작업 반원의 중심)까지 거리
    - center      : 작업 반원의 중심
    - paper_front : 정면 23cm 색종이
    - paper_left  : 왼쪽 23cm 색종이 (반원 지름의 왼쪽 끝)
    - paper_right : 오른쪽 23cm 색종이 (반원 지름의 오른쪽 끝)
    - arc_left45 / arc_right45 : 반원 위 앞쪽 45° 지점 (보정 점을 늘릴 때)
    """
    c, R = float(base_front), float(radius)
    d = R * math.cos(math.radians(45))
    return {
        "center": (c, 0.0),
        "paper_front": (c + R, 0.0),
        "paper_left": (c, R),
        "paper_right": (c, -R),
        "arc_left45": (c + d, d),
        "arc_right45": (c + d, -d),
    }


PAPER_KEYS = ("paper_front", "paper_left", "paper_right")


def draw_papers(img, calib, points, size_cm=3.0):
    """색종이 위치(정면·왼쪽·오른쪽)를 화면에 사각형으로 표시한다."""
    for k in PAPER_KEYS:
        x, y = points[k]
        s = size_cm
        poly = _poly(calib, [(x - s, y - s), (x + s, y - s), (x + s, y + s), (x - s, y + s)])
        cv.polylines(img, [poly], True, (0, 165, 255), 2)
        u, v = poly.mean(0)
        label = k.replace("paper_", "")
        cv.putText(img, label, (int(u) - 20, int(v) - 12), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv.putText(img, label, (int(u) - 20, int(v) - 12), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
    return img
