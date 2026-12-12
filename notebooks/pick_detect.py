"""탑뷰 + 학습한 인식 모델(best.onnx)로 물체를 찾고, 상자 중심 픽셀 → 학습한 관절 모델(pixel_ik_model.npz)로 집는다.

다른 .py 파일은 필요 없다. 같은 폴더에 best.onnx, pixel_ik_model.npz만 있으면 된다.
- 인식: YOLO(best.onnx) → 상자 중심 (u, v). 최근 몇 프레임의 중심 중앙값을 써서 흔들림을 줄인다
- 관절: (u, v) → 극좌표 (φ, d) → MLP (pixel_train.py로 학습) → J1~J4, J5·J6는 시연 중앙값
- 동작: 초기 자세 → 위에서 접근 → 내려가기 → 집기 → 살짝 들어 올리기 → 바로 초기 자세 (잡은 채)
  (팔을 똑바로 세우는 자세는 탑뷰 카메라에 부딪히므로 거치지 않는다)
- 팔이 움직이는 동안은 인식을 멈춘다 (팔이 화면에 들어와 오인식하지 않게)
필요: numpy, opencv(cv2), ipywidgets, (onnxruntime 있으면 더 빠름), Arm_Lib, 탑뷰 영상 (rpicam-vid tcp)
"""
import ast
import json
import math
import socket
import threading
import time

import cv2 as cv
import numpy as np

JOINT_LIMITS = [(0, 180), (0, 180), (0, 180), (0, 180), (0, 270)]
COLORS = {"carton": (255, 120, 0), "vinyl": (255, 0, 255), "yogurt": (0, 220, 220), "yakult": (0, 160, 255),
          "a4": (255, 255, 255)}
UI = {}                                  # 화면 위젯·버튼 함수 (다른 셀에서 확인용)


# ---------------------------------------------------------------------------
# 인식 모델 (YOLO ONNX)
# ---------------------------------------------------------------------------
class Detector:
    def __init__(self, path, conf=0.47, iou=0.5):
        self.names, self.size, self.conf, self.iou = {}, 640, conf, iou
        try:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self.inp = self.sess.get_inputs()[0].name
            meta = self.sess.get_modelmeta().custom_metadata_map
            if "names" in meta:
                self.names = {int(k): v for k, v in ast.literal_eval(meta["names"]).items()}
            if "imgsz" in meta:
                self.size = int(ast.literal_eval(meta["imgsz"])[0])
        except ImportError:                       # onnxruntime이 없으면 OpenCV로 실행
            self.sess = None
            self.net = cv.dnn.readNetFromONNX(path)
            data = open(path, "rb").read()                    # 모델 안의 names, imgsz 정보 읽기
            import re
            m = re.search(rb"\x0a\x05names\x12[\x00-\xff]{1,2}?(\{[^{}]*\})", data)
            if m:
                self.names = {int(k): v for k, v in ast.literal_eval(m.group(1).decode()).items()}
            m = re.search(rb"\x0a\x05imgsz\x12[\x00-\xff]{1,2}?(\[[^\]]*\])", data)
            if m:
                self.size = int(ast.literal_eval(m.group(1).decode())[0])
        print("모델:", path, "| 클래스:", self.names, "| 입력 크기:", self.size,
              "| 실행:", "onnxruntime" if self.sess else "opencv-dnn")

    def detect(self, frame):
        H, W = frame.shape[:2]
        s = self.size
        r = min(s / W, s / H)
        nw, nh = int(round(W * r)), int(round(H * r))
        dx, dy = (s - nw) // 2, (s - nh) // 2
        img = np.full((s, s, 3), 114, np.uint8)               # 비율 유지 + 회색 여백
        img[dy:dy + nh, dx:dx + nw] = cv.resize(frame, (nw, nh))
        blob = cv.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)
        if self.sess is not None:
            out = self.sess.run(None, {self.inp: blob})[0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()
        pred = out[0].T                                        # (후보 수, 4 + 클래스 수 [+ 각도])
        nc = len(self.names) or pred.shape[1] - 4
        obb = pred.shape[1] == 4 + nc + 1                      # 회전 상자(OBB) 모델: 마지막 값 = 각도(라디안)
        sc = pred[:, 4:4 + nc]
        cls = sc.argmax(1)
        score = sc[np.arange(len(pred)), cls]
        keep = score >= self.conf
        pred, cls, score = pred[keep], cls[keep], score[keep]
        if obb:
            return self._obb_dets(pred, cls, score, r, dx, dy, W, H)
        boxes = []
        for cx, cy, w, h in pred[:, :4]:
            boxes.append([(cx - w / 2 - dx) / r, (cy - h / 2 - dy) / r, w / r, h / r])
        dets = []
        for i in np.array(cv.dnn.NMSBoxes(boxes, score.tolist(), self.conf, self.iou)).reshape(-1):
            x, y, w, h = boxes[i]
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(W, int(x + w)), min(H, int(y + h))
            dets.append({"cls": self.names.get(int(cls[i]), str(int(cls[i]))), "score": float(score[i]),
                         "box": (x0, y0, x1 - x0, y1 - y0), "center": ((x0 + x1) / 2, (y0 + y1) / 2)})
        return dets

    def _obb_dets(self, pred, cls, score, r, dx, dy, W, H):
        """회전 상자 후보 → 회전 NMS → [{cls, score, center, box(감싸는 상자), obb, corners, long_axis}]."""
        rects = [(((cx - dx) / r, (cy - dy) / r), (w / r, h / r), float(np.degrees(a)))
                 for cx, cy, w, h, a in pred[:, [0, 1, 2, 3, -1]]]
        dets = []
        if not rects:
            return dets
        for i in np.array(cv.dnn.NMSBoxesRotated(rects, score.tolist(), self.conf, self.iou)).reshape(-1):
            (cx, cy), (w, h), a = rects[i]
            corners = cv.boxPoints(rects[i])
            x0, y0 = max(0, int(corners[:, 0].min())), max(0, int(corners[:, 1].min()))
            x1, y1 = min(W, int(corners[:, 0].max())), min(H, int(corners[:, 1].max()))
            dets.append({"cls": self.names.get(int(cls[i]), str(int(cls[i]))), "score": float(score[i]),
                         "box": (x0, y0, x1 - x0, y1 - y0), "center": (float(cx), float(cy)),
                         "obb": (float(cx), float(cy), float(w), float(h), float(a)), "corners": corners,
                         "long_axis": float((a if w >= h else a + 90.0) % 180.0),
                         "aspect": float(max(w, h) / max(min(w, h), 1e-6))})
        return dets

# ---------------------------------------------------------------------------
# 관절 모델 · 팔 · 카메라
# ---------------------------------------------------------------------------
IK_MODEL_DEFAULT = "pixel_ik_cls.npz"   # (노트북 설정의 MODEL_FILE을 덮어쓰지 않게 다른 이름)


class PixelIK:
    def __init__(self, path=IK_MODEL_DEFAULT):
        d = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(d["meta"]))
        self.u0, self.v0, self.a, self.b = self.meta["feat"]
        n = len(d["hidden"]) + 1
        self.layers = [(d["W%d" % i], d["b%d" % i]) for i in range(n)]
        self.x_mean, self.x_std = d["x_mean"], d["x_std"]
        self.y_mean, self.y_std = d["y_mean"], d["y_std"]
        self.j1_source = self.meta["j1_source"]
        self.j5, self.j6 = float(self.meta["j5"]), float(self.meta["j6"])
        self.d_range, self.phi_range = self.meta["d_range"], self.meta["phi_range"]
        self.classes = list(self.meta.get("classes", []))     # 클래스 입력 모델이면 클래스 목록
        self.counts = self.meta.get("counts", {})
        self.base_class = self.meta.get("base_class")
        self.out_names = self.meta.get("outputs", ["j1", "j2", "j3", "j4"])

    def resolve(self, cls):
        """시연에 있던 클래스면 그대로, 아니면 기본 클래스. → (쓸 클래스, 시연에 있었는지)"""
        if not self.classes:
            return None, True
        return (cls, True) if cls in self.classes else (self.base_class, False)

    def polar(self, u, v):
        phi = math.degrees(math.atan2(self.u0 - u, self.v0 - v))
        return phi, math.hypot(u - self.u0, v - self.v0)

    def in_range(self, u, v, margin_px=8, margin_deg=10):
        phi, d = self.polar(u, v)
        return (self.d_range[0] - margin_px <= d <= self.d_range[1] + margin_px and
                self.phi_range[0] - margin_deg <= phi <= self.phi_range[1] + margin_deg)

    def predict(self, u, v, cls=None):
        """→ ([J1..J6], φ, d). J6는 그리퍼 닫힘 값. 클래스 입력 모델이면 cls(인식된 클래스 이름)를 준다."""
        phi, d = self.polar(u, v)
        x = [phi, d]
        if self.classes:
            c, _ = self.resolve(cls)
            x += [1.0 if k == c else 0.0 for k in self.classes]
        h = (np.array(x) - self.x_mean) / self.x_std
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        y = h * self.y_std + self.y_mean
        if self.j1_source == "formula":
            y[0] = self.a * phi + self.b
        val = dict(zip(self.out_names, y))                   # 모델 출력 이름으로 (없는 관절은 저장된 고정값)
        j = [float(np.clip(val.get("j%d" % (i + 1), self.j5), *JOINT_LIMITS[i])) for i in range(5)]
        j6 = float(np.clip(val["j6"], 0, 180)) if "j6" in val else self.j6
        return j + [j6], phi, d

    def summary(self):
        s = ("모델: MLP %s | 회전축 화면 위치 (%.0f, %.0f) | J1: %s | 갈 수 있는 거리 d %.0f~%.0f px, 각도 %.0f~%.0f°"
             % (list(self.meta["hparams"]["hidden"]), self.u0, self.v0,
                "방향 각도 식" if self.j1_source == "formula" else "MLP", *self.d_range, *self.phi_range))
        if self.classes:
            s += "\n클래스 입력 모델: %s (시연 없는 클래스는 %s로 계산)" % (
                ", ".join("%s(시연 %d)" % (c, self.counts.get(c, 0)) for c in self.classes), self.base_class)
        return s


class Arm:
    """Arm_Lib으로 팔을 움직인다. Arm_Lib이 없으면 움직이지 않고 값만 돌려준다."""

    def __init__(self, grip_open=30, move_ms=1500, approach_up=15, lift_pose=(90, 90, 90, 90)):
        self.grip_open, self.move_ms, self.approach_up = grip_open, move_ms, approach_up
        self.lift_pose = list(lift_pose)
        try:
            from Arm_Lib import Arm_Device
            self.dev = Arm_Device()
            time.sleep(0.1)
        except Exception as e:
            print("※ Arm_Lib을 쓸 수 없어요 (팔은 안 움직이고 값만 보여 줘요):", e)
            self.dev = None

    def write(self, joints, ms=None):
        ms = int(ms or self.move_ms)
        j = [int(round(x)) for x in joints]
        if self.dev is not None:
            self.dev.Arm_serial_set_torque(1)
            self.dev.Arm_serial_servo_write6_array(j, ms)
            time.sleep(ms / 1000.0 + 0.2)
        return j

    def goto(self, joints, grasp=False, grip_close=None, home=None):
        """위쪽에서 접근 → 그리퍼 연 채 내려가기 (→ grasp면 닫고 들어 올리기 → home이 있으면 그 자세로,
        그리퍼는 닫은 채). [(단계, 관절), ...]"""
        steps = []
        up = list(joints)
        up[1] = min(up[1] + self.approach_up, 180)
        up[5] = self.grip_open
        steps.append(("접근 (위쪽)", self.write(up)))
        down = list(joints)
        down[5] = self.grip_open
        steps.append(("내려가기", self.write(down, self.move_ms // 2 + 300)))
        if grasp:
            down[5] = joints[5] if grip_close is None else grip_close
            steps.append(("집기", self.write(down, 600)))
            lift = list(up[:5]) + [down[5]]                  # 접근 높이까지만 (똑바로 세우면 탑뷰 카메라에 부딪힘)
            steps.append(("살짝 들어 올리기", self.write(lift, self.move_ms // 2 + 300)))
            if home is not None:
                steps.append(("초기 자세 (잡은 채)", self.write(list(home[:5]) + [down[5]])))
        return steps

    def grip(self, value, ms=500):
        """그리퍼만 움직이기 (6번 서보)."""
        if self.dev is not None:
            self.dev.Arm_serial_servo_write(6, int(value), int(ms))
            time.sleep(ms / 1000.0 + 0.1)
        return int(value)


# ---------------------------------------------------------------------------
# 카메라 (가장 최근 화면만 유지)
# ---------------------------------------------------------------------------
class TcpMjpeg:
    def __init__(self, url):
        host, port = url[len("tcp://"):].split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=5)
        self.buf = b""

    def read(self):
        try:
            while True:
                a = self.buf.find(b"\xff\xd8")
                b = self.buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                if a >= 0 and b >= 0:
                    jpg, self.buf = self.buf[a:b + 2], self.buf[b + 2:]
                    f = cv.imdecode(np.frombuffer(jpg, np.uint8), cv.IMREAD_COLOR)
                    if f is not None:
                        return True, f
                    continue
                chunk = self.sock.recv(65536)
                if not chunk:
                    return False, None
                self.buf = (self.buf[a:] if a >= 0 else self.buf[-1:]) + chunk
        except OSError:
            return False, None

    def release(self):
        self.sock.close()


def open_camera(src):
    if isinstance(src, str) and src.startswith("tcp://"):
        return TcpMjpeg(src)
    cap = cv.VideoCapture(int(src), cv.CAP_V4L2)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


class LatestFrame:
    """카메라를 별도 스레드로 계속 읽어서 '가장 최근 프레임'만 들고 있는다.

    인식이 카메라보다 느리면(라즈베리파이) 순서대로 읽을 때 오래된 프레임이 쌓여 화면이 점점 늦어진다.
    이렇게 하면 인식은 항상 지금 화면으로 한다 (실시간).
    """

    def __init__(self, cam):
        self.cam, self.frame, self.n, self.fps = cam, None, 0, 0.0
        self.ok, self._stop = True, False
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        t_last = time.time()
        while not self._stop:
            ok, f = self.cam.read()
            if not ok or f is None:
                self.ok = False
                time.sleep(0.05)
                continue
            now = time.time()
            with self._lock:
                self.frame, self.n, self.ok = f, self.n + 1, True
                self.fps = 0.9 * self.fps + 0.1 / max(now - t_last, 1e-3)
            t_last = now

    def latest(self, last_n=-1, timeout=1.0):
        """last_n 이후의 새 프레임을 기다렸다가 (번호, 프레임)을 돌려준다. 없으면 (last_n, None)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                if self.frame is not None and self.n != last_n:
                    return self.n, self.frame.copy()
            time.sleep(0.005)
        return last_n, None

    def release(self):
        self._stop = True
        time.sleep(0.1)
        self.cam.release()


def connect_camera(src, wait_s=10):
    """카메라 연결. tcp면 127.0.0.1 / 172.17.0.1을 번갈아 wait_s초 동안 다시 시도. 실패하면 안내 출력 후 None."""
    if not (isinstance(src, str) and src.startswith("tcp://")):
        return open_camera(src)
    port = src.rsplit(":", 1)[1]
    hosts = [src] + [u for u in ("tcp://127.0.0.1:" + port, "tcp://172.17.0.1:" + port) if u != src]
    t_end, err = time.time() + wait_s, None
    while time.time() < t_end:
        for url in hosts:
            try:
                cam = TcpMjpeg(url)
                if url != src:
                    print("카메라 연결:", url, "(CAMERA를 이 주소로 바꾸면 다음부터 바로 연결돼요)")
                return cam
            except OSError as e:
                err = e
        time.sleep(1.0)
    print("탑뷰 카메라(%s)에 연결하지 못했어요: %s" % (src, err))
    print("  1) 다른 노트북(top_detect_simple, pixel_joint_collect 등)이 카메라를 쓰고 있으면 [종료] 또는 커널 종료"
          " (rpicam-vid --listen은 한 번에 한 연결만 받아요)")
    print("  2) 호스트 터미널에서 rpicam-vid 반복 실행 명령이 돌고 있는지 확인 ('no cameras available'이면 케이블 재연결)")
    print("  3) 그다음 이 셀만 다시 실행")
    return None


def draw_reach(view, ik, color=(0, 200, 0)):
    """모델이 배운 범위 (회전축 거리 d, 각도 φ)를 화면에 초록 테두리로 그린다."""
    (d0, d1), (p0, p1) = ik.d_range, ik.phi_range
    ph = np.radians(np.linspace(p0, p1, 40))
    outer = [(ik.u0 - d1 * math.sin(a), ik.v0 - d1 * math.cos(a)) for a in ph]
    inner = [(ik.u0 - d0 * math.sin(a), ik.v0 - d0 * math.cos(a)) for a in ph[::-1]]
    pts = np.array(outer + inner, np.int32)
    cv.polylines(view, [pts], True, color, 1)
    cv.drawMarker(view, (int(ik.u0), int(min(ik.v0, view.shape[0] - 3))), color, cv.MARKER_TRIANGLE_UP, 14, 2)


# ---------------------------------------------------------------------------
# 집기 동작
# ---------------------------------------------------------------------------
class Picker:
    """초기 자세 ↔ 물체 위치를 오간다. (90,90,90,90,90) 같은 똑바로 선 자세는 탑뷰 카메라에 부딪히므로 거치지 않는다.

    가는 길: 초기 자세 → (via_pose가 있으면 경유) → 위에서 접근 → 내려가기
    오는 길: 집기 → 살짝 들어 올리기 (접근 높이) → 바로 초기 자세
    """

    def __init__(self, arm, init_pose, via_pose, grip_close, hold_after_grasp=True):
        self.arm, self.init = arm, list(init_pose)
        self.via = list(via_pose) if via_pose else None
        self.grip_close, self.hold = grip_close, hold_after_grasp
        self.at_init = False

    def go_init(self, grip=None):
        g = self.init[5] if grip is None else grip
        steps = [("초기 자세", self.arm.write(self.init[:5] + [g]))]
        self.at_init = True
        return steps

    def pick(self, joints, grasp=True, drop=None):
        """drop: 버릴 위치 관절 [J1..J5(,J6)] — 있으면 집은 뒤 그 위로 가서 놓고 초기 자세로 (그리퍼 연 채)."""
        a = self.arm
        steps = []
        if self.at_init and self.via is not None:
            steps.append(("경유 자세", a.write(self.via[:5] + [a.grip_open])))
        self.at_init = False
        up = list(joints[:5]) + [a.grip_open]
        up[1] = min(up[1] + a.approach_up, 180)
        steps.append(("접근 (위쪽)", a.write(up)))
        down = list(joints[:5]) + [a.grip_open]
        steps.append(("내려가기", a.write(down, a.move_ms // 2 + 300)))
        if not grasp:
            return steps
        g = joints[5] if self.grip_close is None else self.grip_close   # None이면 모델 예측 (클래스별 쥐는 세기)
        down[5] = g
        steps.append(("집기", a.write(down, 600)))
        lift = list(up[:5]) + [g]
        steps.append(("살짝 들어 올리기", a.write(lift, a.move_ms // 2 + 300)))
        if drop is not None:
            steps.append(("버릴 위치 위로", a.write(list(drop[:5]) + [g])))
            steps.append(("놓기", [*map(int, drop[:5]), a.grip(a.grip_open)]))
            steps += self.go_init(None)
            return steps
        steps += self.go_init(g if self.hold else None)
        return steps


# 클래스별 처리 규칙 (인식된 클래스마다 잡는 방식을 다르게)
#   rotate: 회전 상자의 긴 변 방향에 맞춰 손목(J5)을 돌릴지 (길쭉한 물체만)
#   extra_close: 모델이 예측한 그리퍼 닫힘 값(J6)에 더 닫을 양 (물체에 닿으면 서보가 멈추고 힘을 유지)
#   drop: 집은 뒤 버릴 곳. None = 잡은 채 초기 자세에서 대기, (u, v) = 탑뷰 픽셀 (예: 색종이 위치),
#         [J1, J2, J3, J4, J5] = 직접 잰 관절값
CLASS_RULES = {
    "carton": dict(rotate=True, extra_close=10, drop=None),    # 우유곽: 눕혀 있으면 좁은 쪽을 쥐게 손목 회전
    "yakult": dict(rotate=True, extra_close=8, drop=None),     # 요구르트병: 눕혀 있으면 손목 회전
    "yogurt": dict(rotate=False, extra_close=8, drop=None),    # 요거트(컵): 위에서 보면 원형 → 회전 안 함
    "vinyl": dict(rotate=False, extra_close=5, drop=None),     # 비닐: 얇아서 방향 상관없음
    "a4": dict(rotate=False, extra_close=5, drop=None),        # 종이
}
DEFAULT_RULE = dict(rotate=False, extra_close=5, drop=None)


def wrap90(a):
    """각도를 (-90, 90]으로 (긴 변 방향은 180도 주기)."""
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


def arm_direction(ik, u, v):
    """화면에서 회전축 → 물체 방향 각도 (0~180, x축 기준 시계 방향 = 회전 상자 각도와 같은 기준)."""
    return math.degrees(math.atan2(v - ik.v0, u - ik.u0)) % 180.0


def wrist_j5(j5_base, long_axis, u, v, ik, sign=1.0, offset=0.0):
    """물체 긴 변이 팔 방향과 나란하면 손목 그대로(시연 기준), 틀어진 만큼 J5를 돌린다.
    sign: 손목이 반대로 돌면 -1, offset: 시연 기준이 '긴 변 ⟂ 팔'이었다면 90."""
    delta = wrap90(long_axis - arm_direction(ik, u, v) + offset)
    j5 = j5_base + sign * delta
    if j5 < 0:                          # 그리퍼는 180도 돌려도 같으므로 범위 안으로
        j5 += 180.0
    elif j5 > 180:
        j5 -= 180.0
    return float(np.clip(j5, 0, 180)), delta


def stable_angle(history, ref, max_px=25):
    """최근 프레임들에서 같은 물체의 긴 변 각도 중앙값 (180도 주기라 2배 각도 벡터로 평균)."""
    vs = []
    for dets in history:
        same = [d for d in dets if d["cls"] == ref["cls"] and "long_axis" in d and
                math.hypot(d["center"][0] - ref["center"][0], d["center"][1] - ref["center"][1]) <= max_px]
        if same:
            a = math.radians(2 * min(same, key=lambda d: math.hypot(d["center"][0] - ref["center"][0],
                                                                    d["center"][1] - ref["center"][1]))["long_axis"])
            vs.append((math.cos(a), math.sin(a)))
    if not vs:
        return ref.get("long_axis")
    c, s_ = np.mean(vs, axis=0)
    return (math.degrees(math.atan2(s_, c)) / 2.0) % 180.0


def plan_grasp(ik, det, u, v, rule, angle=None, wrist_sign=1.0, wrist_offset=0.0, aspect_min=1.25):
    """인식 결과 + 클래스 규칙 → (관절 [J1..J6], 설명). 관절 모델 예측에 손목 회전·더 닫기를 더한다."""
    j, phi, d = ik.predict(u, v, det["cls"])
    notes = []
    angle = det.get("long_axis") if angle is None else angle
    if rule.get("rotate") and angle is not None:
        if det.get("aspect", 1.0) >= aspect_min:
            j5, delta = wrist_j5(j[4], angle, u, v, ik, wrist_sign, wrist_offset)
            notes.append("손목 J5 %d→%d (물체 %.0f°, 팔 방향과 %+.0f°)" % (round(j[4]), round(j5), angle, delta))
            j[4] = j5
        else:
            notes.append("거의 정사각형(%.2f)이라 손목 그대로" % det.get("aspect", 1.0))
    if rule.get("extra_close"):
        j6 = min(180.0, j[5] + rule["extra_close"])
        notes.append("그리퍼 %d→%d (+%d)" % (round(j[5]), round(j6), rule["extra_close"]))
        j[5] = j6
    return j, notes


def drop_joints(ik, drop, approach_up=15):
    """규칙의 drop → 버릴 위치 관절. (u, v) 픽셀이면 관절 모델로 계산하고 조금 위에서 놓는다."""
    if drop is None:
        return None
    if len(drop) == 2:
        j, _, _ = ik.predict(drop[0], drop[1], ik.base_class)
        j[1] = min(j[1] + approach_up * 2, 180)
        return j[:5]
    return list(drop[:5])


def pick_target(dets, ik, want="자동"):
    """집을 물체 고르기: want가 클래스 이름이면 그 클래스만. 범위 안 → 점수 높은 순."""
    cand = [d for d in dets if want in ("자동", d["cls"])]
    cand = [d for d in cand if ik.in_range(*d["center"])]
    return max(cand, key=lambda d: d["score"]) if cand else None


def stable_center(history, ref, max_px=25):
    """최근 여러 프레임의 인식 결과에서 ref와 같은 물체(같은 클래스, 중심 max_px 이내)의 중심 중앙값."""
    pts = []
    for dets in history:
        same = [d for d in dets if d["cls"] == ref["cls"] and
                math.hypot(d["center"][0] - ref["center"][0], d["center"][1] - ref["center"][1]) <= max_px]
        if same:
            pts.append(min(same, key=lambda d: math.hypot(d["center"][0] - ref["center"][0],
                                                          d["center"][1] - ref["center"][1]))["center"])
    if not pts:
        return ref["center"], 1
    p = np.median(np.array(pts), axis=0)
    return (float(p[0]), float(p[1])), len(pts)


def draw_dets(frame, dets, ik, target=None):
    for d in dets:
        x, y, w, h = d["box"]
        inr = ik.in_range(*d["center"])
        col = COLORS.get(d["cls"], (0, 255, 0)) if inr else (128, 128, 128)
        th = 4 if target is d else 2
        if "corners" in d:                                   # 회전 상자 + 긴 변 방향 선
            cv.polylines(frame, [d["corners"].astype(np.int32)], True, col, th)
            a = math.radians(d["long_axis"])
            L = max(d["obb"][2], d["obb"][3]) / 2
            p = np.array(d["center"])
            q = np.array([math.cos(a), math.sin(a)]) * L
            cv.line(frame, tuple(map(int, p - q)), tuple(map(int, p + q)), (255, 255, 255), 1)
        else:
            cv.rectangle(frame, (x, y), (x + w, y + h), col, th)
        cx, cy = int(d["center"][0]), int(d["center"][1])
        cv.drawMarker(frame, (cx, cy), (0, 0, 255), cv.MARKER_CROSS, 16, 2)
        t = "%s %.2f%s%s" % (d["cls"], d["score"], (" %.0fdeg" % d["long_axis"]) if "long_axis" in d else "",
                             "" if inr else " (out)")
        cv.putText(frame, t, (x, max(15, y - 6)), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv.putText(frame, t, (x, max(15, y - 6)), cv.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return frame


# ---------------------------------------------------------------------------
# 실행 (Jupyter 화면)
# ---------------------------------------------------------------------------
def run_pick(detector_file="best.onnx", model_file="pixel_ik_cls.npz", camera="tcp://127.0.0.1:8554",
             init_pose=(90, 150, 0, 0, 90, 30), via_pose=None, grip_open=30, grip_close=None,
             move_ms=1500, approach_up=15, conf=0.47, hold_after_grasp=True, init_at_start=True, n_vote=5,
             class_rules=None, wrist_sign=1.0, wrist_offset=0.0, aspect_min=1.25):
    import collections
    import ipywidgets as widgets
    from IPython.display import display

    det = Detector(detector_file, conf)
    ik = PixelIK(model_file)
    print(ik.summary())
    if ik.classes:                                          # 인식 클래스 중 관절 모델에 시연이 없는 것 알려 주기
        miss = [n for n in det.names.values() if ik.resolve(n)[1] is False]
        if miss:
            print("※ 시연이 없어 %s 자세로 잡는 클래스: %s" % (ik.base_class, ", ".join(miss)))
    arm = Arm(grip_open, move_ms, approach_up)
    picker = Picker(arm, init_pose, via_pose, grip_close, hold_after_grasp)
    rules = dict(CLASS_RULES, **(class_rules or {}))
    print("클래스별 처리:", "; ".join("%s(손목회전 %s, 더 닫기 +%d, 버리기 %s)" % (
        c, "O" if r.get("rotate") else "X", r.get("extra_close", 0), "없음" if r.get("drop") is None else r["drop"])
        for c, r in rules.items() if c in det.names.values()))
    raw = connect_camera(camera)
    if raw is None:
        return
    cam = LatestFrame(raw)

    classes = ["자동"] + [det.names[k] for k in sorted(det.names)]
    lay = widgets.Layout(width='150px', height='38px')
    img_w = widgets.Image(format='jpg', width=640, height=480)
    want_w = widgets.Dropdown(options=classes, value="자동", description='집을 물체', layout=widgets.Layout(width='240px'))
    b_pick = widgets.Button(description='집기 → 초기 자세', button_style='warning', layout=lay)
    b_check = widgets.Button(description='이동만 (확인)', button_style='info', layout=lay)
    b_init = widgets.Button(description='초기 자세', layout=lay)
    b_release = widgets.Button(description='놓기 (그리퍼 열기)', layout=lay)
    b_exit = widgets.Button(description='종료', button_style='danger', layout=widgets.Layout(width='100px', height='38px'))
    info = widgets.HTML()
    status = widgets.HTML()
    st = {"exit": False, "busy": False, "dets": [], "target": None, "click": None, "fps": 0.0,
          "hist": collections.deque(maxlen=n_vote)}

    def in_background(name, fn):
        if st["busy"]:
            status.value = "<b>아직 움직이는 중이에요</b>"
            return
        st["busy"] = True
        status.value = name + " 중... (팔이 움직이는 동안은 인식을 멈춰요)"

        def work():
            try:
                status.value = fn()
            except Exception as e:
                status.value = "<b style='color:red'>오류: %s</b>" % e
            finally:
                st["hist"].clear()                                  # 움직인 뒤 화면으로 다시 인식
                st["busy"] = False
        threading.Thread(target=work, daemon=True).start()

    def cls_note(c):
        """클래스 입력 모델일 때, 시연에 없던 클래스면 대신 쓴 클래스를 알려 준다."""
        if not ik.classes:
            return ""
        used, known = ik.resolve(c)
        return "" if known else " <span style='color:orange'>(%s 시연 없음 → %s 자세로 계산)</span>" % (c, used)

    def do_pick(grasp):
        tgt = st["target"]
        if tgt is None:
            status.value = "<b style='color:red'>집을 물체가 없어요</b> (초록 테두리 안에서 인식된 물체가 있어야 해요)"
            return
        (u, v), n = stable_center(list(st["hist"]), tgt)
        if not ik.in_range(u, v):
            status.value = "<b style='color:red'>(%d, %d)는 배운 범위 밖이에요</b>" % (u, v)
            return
        rule = rules.get(tgt["cls"], DEFAULT_RULE)
        ang = stable_angle(list(st["hist"]), tgt)
        j, notes = plan_grasp(ik, tgt, u, v, rule, ang, wrist_sign, wrist_offset, aspect_min)
        drop = drop_joints(ik, rule.get("drop"), approach_up) if grasp else None
        head = "%s (점수 %.2f) 중심 (u=%.0f, v=%.0f, 최근 %d프레임 중앙값) → 관절 %s%s%s" % (
            tgt["cls"], tgt["score"], u, v, n, [int(round(x)) for x in j], cls_note(tgt["cls"]),
            ("<br>처리: " + ", ".join(notes)) if notes else "")
        tail = ""
        if grasp:
            tail = "<br>버릴 위치에 놓고 초기 자세로" if drop is not None else (
                "<br>잡은 채로 초기 자세. [놓기]로 그리퍼를 여세요" if hold_after_grasp else "")
        in_background("집기" if grasp else "이동", lambda: head + "<br>" + "<br>".join(
            "%s: %s" % s for s in picker.pick(j, grasp, drop)) + tail)

    b_pick.on_click(lambda _: do_pick(True))
    b_check.on_click(lambda _: do_pick(False))
    b_init.on_click(lambda _: in_background("초기 자세", lambda: "<br>".join("%s: %s" % s for s in picker.go_init())))
    b_release.on_click(lambda _: in_background("놓기", lambda: "그리퍼 열기: %d" % arm.grip(grip_open)))
    b_exit.on_click(lambda _: st.update(exit=True))

    try:                                                  # ipyevents가 있으면 상자를 클릭해서 고르기
        from ipyevents import Event
        ev = Event(source=img_w, watched_events=['click'])

        def on_click(e):
            st["click"] = (e["relativeX"] * 640 / max(e.get("boundingRectWidth", 640), 1),
                           e["relativeY"] * 480 / max(e.get("boundingRectHeight", 480), 1))
        ev.on_dom_event(on_click)
        hint = "물체 상자를 클릭하거나, '집을 물체'에서 고르세요 (자동 = 범위 안에서 점수 가장 높은 것)"
    except ImportError:
        hint = "'집을 물체'에서 고르세요 (자동 = 범위 안에서 점수 가장 높은 것). 상자 클릭: pip install ipyevents"

    def choose(dets):
        c = st["click"]
        if c is not None:                                  # 클릭한 점을 포함하는 상자 (다음 프레임에도 따라감)
            hit = [d for d in dets if d["box"][0] <= c[0] <= d["box"][0] + d["box"][2]
                   and d["box"][1] <= c[1] <= d["box"][1] + d["box"][3]]
            if hit:
                best = min(hit, key=lambda d: math.hypot(d["center"][0] - c[0], d["center"][1] - c[1]))
                st["click"] = best["center"]
                return best
            if not dets:
                return None
            st["click"] = None
        return pick_target(dets, ik, want_w.value)

    want_w.observe(lambda ch: st.update(click=None), names="value")

    def loop():
        n, t_last = -1, time.time()
        try:
            while not st["exit"]:
                n, frame = cam.latest(n)
                if frame is None:
                    continue
                view = frame.copy()
                draw_reach(view, ik)
                if st["busy"]:                              # 팔이 화면에 들어오므로 인식하지 않음
                    st["dets"], st["target"] = [], None
                    cv.putText(view, "MOVING", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                else:
                    dets = det.detect(frame)
                    st["hist"].append(dets)
                    st["dets"], st["target"] = dets, choose(dets)
                    draw_dets(view, dets, ik, st["target"])
                now = time.time()
                st["fps"] = 0.8 * st["fps"] + 0.2 / max(now - t_last, 1e-3)
                t_last = now
                img_w.value = cv.imencode('.jpg', view)[1].tobytes()
                t = st["target"]
                if st["busy"]:
                    info.value = "팔 이동 중 (인식 멈춤)"
                elif t is None:
                    info.value = "인식 %d개 | 집을 물체 없음 (범위 안에 없음) | %.1f FPS" % (len(st["dets"]), st["fps"])
                else:
                    j, notes = plan_grasp(ik, t, t["center"][0], t["center"][1], rules.get(t["cls"], DEFAULT_RULE),
                                          None, wrist_sign, wrist_offset, aspect_min)
                    info.value = ("인식 %d개 | 선택: <b>%s</b> %.2f, 중심 (%.0f, %.0f) → 관절 <b>%s</b>%s%s | %.1f FPS" % (
                        len(st["dets"]), t["cls"], t["score"], t["center"][0], t["center"][1],
                        [int(round(x)) for x in j], cls_note(t["cls"]),
                        ("<br>처리: " + ", ".join(notes)) if notes else "", st["fps"]))
        finally:
            cam.release()
            status.value += " | 카메라 닫힘"

    UI.update(img=img_w, info=info, status=status, want=want_w, rules=rules, pick=lambda: do_pick(True),
              check=lambda: do_pick(False), init=lambda: b_init.click(), release=lambda: b_release.click(),
              stop=lambda: st.update(exit=True), busy=lambda: st["busy"], state=st, arm=arm, ik=ik)
    display(widgets.VBox([img_w, info, widgets.HBox([want_w, b_pick, b_check]),
                          widgets.HBox([b_init, b_release, b_exit]), status]))
    status.value = hint
    if init_at_start:                                       # 시작할 때 초기 자세로 (탑뷰를 가리지 않게)
        in_background("초기 자세", lambda: hint + "<br>" + "<br>".join("%s: %s" % s for s in picker.go_init()))
    threading.Thread(target=loop, daemon=True).start()
