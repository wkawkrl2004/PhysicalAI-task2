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
        self.last = None                            # 마지막으로 보낸 자세 (초기 자세로 단계별 복귀할 때 사용)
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
        self.last = list(j)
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
        if self.last is not None:
            self.last[5] = int(value)
        return int(value)

    def torque(self, on):
        if self.dev is not None:
            self.dev.Arm_serial_set_torque(1 if on else 0)
        if not on:
            self.last = None                    # 손으로 움직일 수 있으니 마지막 자세는 더 이상 모름

    def current(self):
        """지금 자세 [J1..J6]: 마지막으로 보낸 값, 모르면 읽기. 둘 다 안 되면 None."""
        if getattr(self, "last", None) is not None:
            return list(self.last)
        j = self.read()
        return None if any(x is None for x in j) else [float(x) for x in j]

    def read(self, tries=3, timeout=2.0):
        """관절 6개 읽기. 서보 읽기는 가끔 None이 나와서, 못 읽은 관절만 timeout초 동안 계속 다시 읽는다.
        팔이 없으면 None 6개."""
        if self.dev is None:
            return [None] * 6
        out = [None] * 6
        t_end = time.time() + timeout
        while True:
            for i in range(6):
                if out[i] is not None:
                    continue
                for _ in range(tries):
                    try:
                        v = self.dev.Arm_serial_servo_read(i + 1)
                    except Exception:
                        v = None
                    if v is not None:
                        out[i] = v
                        break
                    time.sleep(0.03)
                time.sleep(0.02)
            if all(v is not None for v in out) or time.time() > t_end:
                return out
            time.sleep(0.05)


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

    STAGES = {"J3J4": (2, 3, 4), "J3": (2,), "J4": (3, 4), "J1": (0,), "J2": (1,)}   # 단계 → 맞추는 관절 (J5는 J4와 같이)
    # "J2up": 어깨(J2)만 return_lift도 들어 올림 (수직 90은 넘지 않음) — 앞으로 뻗은 채 접으면 바닥에 닿아서 먼저 띄움
    # "J2=100" 처럼 쓰면 어깨를 그 각도로 (중간 경유). 손목(J4)은 앞쪽에서 접으면 바닥을 긁고, 편 채로 어깨를 뒤로
    # 넘기면 카메라 쪽을 쓸고 지나가서, 기본 순서는 어깨를 수직 조금 뒤(100)까지 세운 상태에서 손목을 접은 뒤 넘김

    def __init__(self, arm, init_pose, via_pose, grip_close, hold_after_grasp=True,
                 return_order=("J2up", "J3", "J1", "J2=100", "J4", "J2"), return_lift=30, drop_lift=30,
                 approach_j3=0.0, drop_hover=15):
        self.arm, self.init = arm, list(init_pose)
        # 접근 자세: 어깨(J2)만 들면 팔 전체가 어깨를 축으로 돌아서, 먼 물체는 내려갈 때 앞으로 쓸며 대각선으로 박힘.
        # approach_j3 = -1 이면 어깨를 든 만큼 팔꿈치(J3)를 반대로 접어 팔뚝·그리퍼 방향을 유지 → 거의 수직으로 내려감
        self.approach_j3 = approach_j3
        self.drop_lift = drop_lift
        self.drop_hover = drop_hover        # 놓는 자세보다 어깨(J2)를 이만큼 든 곳까지 먼저 가서 위에서 내려놓음
        self.return_order = tuple(return_order or ())
        self.return_lift = return_lift
        self.via = list(via_pose) if via_pose else None
        self.grip_close, self.hold = grip_close, hold_after_grasp
        self.at_init = False

    @staticmethod
    def safe_lift(pose, lift):
        """어깨(J2)를 lift만큼 들되 수직 90까지만. 팔꿈치가 펴져 있으면(J3 ≥ 60) 75까지만 —
        펴진 팔로 어깨를 세우면 똑바로 서서 탑뷰 카메라에 닿음."""
        cap = 90 if pose[2] < 60 else 75
        return min(pose[1] + lift, max(pose[1], cap))

    def go_init(self, grip=None):
        """초기 자세로. 관절을 한꺼번에 움직이면 가는 도중 팔이 위로 똑바로 서서 탑뷰 카메라에 닿을 수 있어서,
        return_order 순서대로 나눠 움직인다 (기본: 팔꿈치·손목 접기 → 몸통 회전 → 어깨 뒤로)."""
        g = self.init[5] if grip is None else grip
        cur = getattr(self.arm, "current", lambda: None)()
        steps = []
        if cur is not None and self.return_order:
            pose = list(cur[:5]) + [g]
            ms = max(400, int(self.arm.move_ms * 0.7))
            for name in self.return_order:
                if name == "J2up":
                    up = self.safe_lift(pose, self.return_lift)
                    if up - pose[1] >= 2:
                        pose[1] = up
                        steps.append(("초기 자세로: 어깨 들기", self.arm.write(pose, ms)))
                    continue
                if "=" in name:                                     # 예: "J2=100" → 그 관절을 그 각도로
                    jn, val = name.split("=", 1)
                    i = int(jn.strip().upper().lstrip("J")) - 1
                    lo, hi = sorted((pose[i], self.init[i])) if 0 <= i < 5 else (0, -1)
                    if 0 <= i < 5 and lo <= float(val) <= hi and abs(pose[i] - float(val)) >= 2:   # 가는 길 위일 때만
                        pose[i] = float(val)
                        steps.append(("초기 자세로: %s" % name, self.arm.write(pose, ms)))
                    continue
                idx = self.STAGES.get(name, ())
                if all(abs(pose[i] - self.init[i]) < 2 for i in idx):
                    continue
                for i in idx:
                    pose[i] = self.init[i]
                steps.append(("초기 자세로: %s" % name, self.arm.write(pose, ms)))
            if steps and all(abs(a - b) < 1 for a, b in zip(pose[:5], self.init[:5])):
                self.at_init = True
                return steps
        steps.append(("초기 자세", self.arm.write(self.init[:5] + [g])))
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
        if self.approach_j3:
            up[2] = float(np.clip(up[2] + self.approach_j3 * (up[1] - joints[1]), 0, 180))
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
            # 한 번에 놓는 자세로 가면 낮은 높이로 몸통이 돌면서 바닥을 긁고 다른 물체를 밀어냄 →
            # ① 들기 (수직 90까지만) ② 높은 채로 몸통 회전 ③ 놓는 자세로 (팔 모양과 어깨를 함께 — 어깨를 세운 채
            #    팔을 먼저 펴면 똑바로 서서 카메라에 닿음)
            ms = max(400, int(a.move_ms * 0.7))
            pose = list(lift)
            hi = self.safe_lift(pose, self.drop_lift)
            if hi - pose[1] >= 2:
                pose[1] = hi
                steps.append(("들고 옮길 높이", a.write(pose, ms)))
            pose[0] = drop[0]
            steps.append(("색종이 쪽으로 회전", a.write(pose)))
            # 놓는 자세로 바로 가면 내려가면서 옮겨서 색종이 위 물체나 바닥을 쓸고 감 →
            # 놓는 자세보다 조금 높은 곳(어깨 drop_hover만큼 듦)까지 옮긴 뒤 그 자리에서 내려놓기
            dp = list(drop[:5]) + [g]
            if self.drop_hover:
                hov = list(dp)
                hov[1] = self.safe_lift(dp, self.drop_hover)
                if hov[1] - dp[1] >= 2:
                    steps.append(("색종이 위 (조금 높게)", a.write(hov)))
            steps.append(("버릴 위치로 내리기", a.write(dp, a.move_ms // 2 + 300)))
            steps.append(("놓기", [*map(int, drop[:5]), a.grip(a.grip_open)]))
            # 놓은 자리에서 바로 접으면 그리퍼가 작업 구역 위를 낮게 지나가 다른 물체와 부딪힘 →
            # 들어올 때 지나온 높은 자세로 먼저 되돌아가서 빠진 뒤 초기 자세로
            back = list(pose[:5]) + [a.grip_open]
            steps.append(("색종이에서 위로 빠지기", a.write(back)))
            steps += self.go_init(None)
            return steps
        steps += self.go_init(g if self.hold else None)
        return steps


# 클래스별 처리 규칙 (인식된 클래스마다 잡는 방식을 다르게)
#   rotate: 회전 상자의 긴 변 방향에 맞춰 손목(J5)을 돌릴지 (길쭉한 물체만)
#   extra_close: 모델이 예측한 그리퍼 닫힘 값(J6)에 더 닫을 양 (물체에 닿으면 서보가 멈추고 힘을 유지)
#   grip: 그리퍼 값을 이 값으로 고정 (예: 180 = 끝까지 닫기). 있으면 extra_close 대신 씀
#   drop: 집은 뒤 버릴 곳. None = 잡은 채 초기 자세에서 대기, (u, v) = 탑뷰 픽셀 (예: 색종이 위치),
#         [J1, J2, J3, J4, J5] = 직접 잰 관절값
#   rotate_lift: 손목을 90도 돌릴 때 어깨(J2)를 들어 올릴 각도 (돌린 만큼 비례). 손목을 돌리면 비스듬한 그리퍼의
#                한쪽 손가락이 내려가 바닥에 박혀서 그만큼 높임. rotate_max: 손목 회전 최대 각도 (None = 90)
#   rotate_scale: 계산한 손목 회전의 몇 배만 돌릴지 (1 = 긴 변에 수직으로 다 맞춤, 0.6 = 60%만 돌려 살짝 틀어 잡음).
#                 덜 돌리면 손가락이 덜 내려가 바닥에 덜 박힘. 부드러운 비닐에 알맞고 딱딱한 상자에는 안 맞음
#   offset: 모델이 예측한 집는 자세에 더할 각도 {"J2": -3, ...} — 늘 조금 높게/낮게 잡으면 여기서 보정
#           (J2를 줄이면 팔이 앞·아래로 숙여져 그리퍼 끝이 내려감. 약 3도 ≈ 1 cm)
CLASS_RULES = {
    "carton": dict(rotate=True, grip=180, drop=None, rotate_lift=2),         # 우유곽: 눕혀 있으면 좁은 쪽을 쥐게 손목 회전.
                                                                             #   모서리를 잡으면 미끄러져서 그리퍼를 끝까지 닫음
    "yakult": dict(rotate=True, extra_close=8, drop=None, rotate_lift=2),    # 요구르트병: 눕혀 있으면 손목 회전
    "yogurt": dict(rotate=True, grip=180, drop=None, rotate_lift=2,   # 요거트(컵): 놓인 모양이 제각각 →
                   upright=dict(aspect_max=1.25, edge_cm=2.5, square=True, offset={})),
    #   눕힘(길쭉함): 긴 변에 맞춰 손목 회전, 몸통을 끝까지 닫아 쥠
    #   세움(위에서 정사각형 테두리): 회전축 쪽 테두리 가장자리를 집음 (몸통은 비어서 찌그러짐). 테두리가 높으면
    #   upright의 offset에 {"J2": +n}을 넣어 높여 잡기
    "vinyl": dict(rotate=True, extra_close=5, drop=None, rotate_lift=1,      # 비닐: 가로/세로에 따라 잡히는 게 달라 손목 회전.
                  rotate_scale=0.6,                                          #   60%만 돌려 살짝 틀어 잡음 (바닥에 덜 박힘)
                  offset={"J2": -2}),                                        #   얇아서 살짝 높으면 놓침 → 조금 내림
    "a4": dict(rotate=False, extra_close=10, drop=None, offset={"J2": -3}),  # 종이: 얇아서 1 cm 높으면 못 잡음 → 조금 더 내림
}
DEFAULT_RULE = dict(rotate=False, extra_close=5, drop=None)


def wrap90(a):
    """각도를 (-90, 90]으로 (긴 변 방향은 180도 주기)."""
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


def arm_direction(ik, u, v):
    """화면에서 회전축 → 물체 방향 각도 (0~180, x축 기준 시계 방향 = 회전 상자 각도와 같은 기준)."""
    return math.degrees(math.atan2(v - ik.v0, u - ik.u0)) % 180.0


def wrist_j5(j5_base, long_axis, u, v, ik, sign=1.0, offset=0.0, period=180):
    """물체 긴 변이 팔 방향과 나란하면 손목 그대로(시연 기준), 틀어진 만큼 J5를 돌린다.
    sign: 손목이 반대로 돌면 -1, offset: 시연 기준이 '긴 변 ⟂ 팔'이었다면 90.
    period=90: 정사각형 물체 — 가장 가까운 변에 맞춤 (최대 ±45도)."""
    x = long_axis - arm_direction(ik, u, v) + offset
    delta = wrap90(x) if period == 180 else ((x + period / 2.0) % period) - period / 2.0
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


def plan_grasp(ik, det, u, v, rule, angle=None, wrist_sign=1.0, wrist_offset=0.0, aspect_min=1.25, px_per_cm=None):
    """인식 결과 + 클래스 규칙 → (관절 [J1..J6], 설명). 관절 모델 예측에 손목 회전·더 닫기를 더한다.

    rule["upright"]가 있고 위에서 본 모양이 거의 정사각형(비율 < aspect_max)이면 '세워진 물체'로 보고
    (예: 입구가 위인 요거트 컵) 회전축 쪽 테두리 가장자리를 집는다: 목표점을 회전축 쪽으로 edge_cm 옮기고,
    손목은 정사각형 테두리의 가장 가까운 변에 맞추고(90도 주기), upright 안의 offset·grip 등을 쓴다."""
    notes = []
    square = False
    up = rule.get("upright")
    if up and det.get("aspect", 1.0) < up.get("aspect_max", aspect_min):
        s = px_per_cm or up.get("px_per_cm", 10.0)
        e = up.get("edge_cm", 2.5) * s
        L = math.hypot(ik.u0 - u, ik.v0 - v)
        if L > 1e-6:
            u, v = u + (ik.u0 - u) / L * e, v + (ik.v0 - v) / L * e
        notes.append("세워짐(비율 %.2f) → 회전축 쪽 테두리 %.1f cm 앞을 집음" % (det.get("aspect", 1.0), up.get("edge_cm", 2.5)))
        rule = dict(rule, **{k: up[k] for k in ("offset", "grip", "extra_close", "rotate_lift") if k in up})
        rule["rotate"] = up.get("square", True)
        square = rule["rotate"]
    j, phi, d = ik.predict(u, v, det["cls"])
    angle = det.get("long_axis") if angle is None else angle
    if rule.get("rotate") and angle is not None:
        if square or det.get("aspect", 1.0) >= aspect_min:
            base5 = j[4]
            j5, delta = wrist_j5(base5, angle, u, v, ik, wrist_sign, wrist_offset, 90 if square else 180)
            scale = rule.get("rotate_scale", 1.0)            # 1 미만: 긴 변에 다 맞추지 않고 일부만 돌림
            if scale != 1.0:
                delta = delta * scale
                j5 = float(np.clip(base5 + wrist_sign * delta, 0, 180))
            cap = rule.get("rotate_max")                     # 손목을 너무 크게 돌리지 않게
            if cap is not None and abs(delta) > cap:
                delta = math.copysign(cap, delta)
                j5 = float(np.clip(base5 + wrist_sign * delta, 0, 180))
            notes.append("손목 J5 %d→%d (물체 %.0f°, 팔 방향과 %+.0f°)" % (round(base5), round(j5), angle, delta))
            j[4] = j5
            # 그리퍼가 비스듬히 내려가서, 손목을 돌리면 한쪽 손가락이 아래로 내려가 바닥에 박힘 →
            # 돌린 만큼 어깨(J2)를 들어 그리퍼를 조금 높임 (90도 돌리면 rotate_lift도, 안 돌리면 0)
            rl = rule.get("rotate_lift", 0)
            if rl:
                up = rl * abs(math.sin(math.radians(delta)))
                if up >= 0.5:
                    j[1] = float(np.clip(j[1] + up, *JOINT_LIMITS[1]))
                    notes.append("손목 회전으로 J2 +%.1f (바닥 안 닿게)" % up)
        else:
            notes.append("거의 정사각형(%.2f)이라 손목 그대로" % det.get("aspect", 1.0))
    off = rule.get("offset") or {}
    if off:
        changed = []
        for name, deg in off.items():
            i = int(str(name).upper().lstrip("J")) - 1
            if 0 <= i < 5 and deg:
                j[i] = float(np.clip(j[i] + deg, *JOINT_LIMITS[i]))
                changed.append("J%d %+g" % (i + 1, deg))
        if changed:
            notes.append("보정 " + ", ".join(changed))
    if rule.get("grip") is not None:                     # 그리퍼 값 고정 (예: 180 = 끝까지 닫기)
        notes.append("그리퍼 %d→%d (고정)" % (round(j[5]), round(rule["grip"])))
        j[5] = float(np.clip(rule["grip"], 0, 180))
    elif rule.get("extra_close"):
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


# 분리수거: 클래스 → 분류 → 색종이 (top_perception.py와 같은 규칙)
CLASS_TO_PAPER = {"vinyl": "front",                         # 비닐 → 정면 색종이
                  "yakult": "left", "yogurt": "left",       # 플라스틱 → 왼쪽 색종이
                  "a4": "right", "carton": "right"}         # 종이류 → 오른쪽 색종이
PAPER_LABEL = {"front": "정면", "left": "왼쪽", "right": "오른쪽"}
DROP_FILE = "drop_poses.json"


def load_drop_poses(path=DROP_FILE):
    try:
        with open(path) as f:
            return {k: [float(x) for x in v][:5] for k, v in json.load(f).items()}
    except (OSError, ValueError):
        return {}


def save_drop_poses(poses, path=DROP_FILE):
    with open(path, "w") as f:
        json.dump({k: [int(round(x)) for x in v] for k, v in poses.items()}, f, ensure_ascii=False, indent=1)


PAPER_PIX_FILE = "paper_pixels.json"


def load_paper_pixels(path=PAPER_PIX_FILE):
    try:
        with open(path) as f:
            return {k: (float(v[0]), float(v[1])) for k, v in json.load(f).items() if v}
    except (OSError, ValueError, TypeError, IndexError):
        return {}


def save_paper_pixels(papers, path=PAPER_PIX_FILE):
    with open(path, "w") as f:
        json.dump({k: [int(round(v[0])), int(round(v[1]))] for k, v in papers.items() if v}, f, indent=1)


# 과제 배치 (top_calib.task_points와 같음): 정면 색종이 (30, 0) cm, 왼쪽 (7, +23), 오른쪽 (7, -23)
PAPER_DIST_CM = {("left", "right"): 46.0, ("front", "left"): 32.53, ("front", "right"): 32.53}


def paper_px_per_cm(paper_pixels):
    """색종이 사이 화면 거리 ÷ 실제 거리 = 1 cm가 몇 픽셀인지 (색종이가 2장 이상 지정돼 있어야). 없으면 None."""
    vals = []
    for (a, b), cm in PAPER_DIST_CM.items():
        pa, pb = (paper_pixels or {}).get(a), (paper_pixels or {}).get(b)
        if pa is not None and pb is not None:
            vals.append(math.hypot(pa[0] - pb[0], pa[1] - pb[1]) / cm)
    return float(np.mean(vals)) if vals else None


def near_paper(center, paper_pixels, radius=45, half=None):
    """물체 중심이 색종이 위면 그 색종이 이름 (이미 놓은 물체).
    half(픽셀)가 있으면 색종이 정사각형(중심 ± half) 안인지, 없으면 반지름 radius 원 안인지로 본다."""
    for k, p in (paper_pixels or {}).items():
        if p is None:
            continue
        du, dv = abs(center[0] - p[0]), abs(center[1] - p[1])
        if (du <= half and dv <= half) if half else math.hypot(du, dv) <= radius:
            return k
    return None


def tries_at(tried, det, px=30):
    """det 자리(같은 클래스, px 이내)를 이미 몇 번 집었는지."""
    return sum(1 for c, u, v in tried if c == det["cls"] and math.hypot(u - det["center"][0], v - det["center"][1]) < px)


def sort_candidates(dets, ik, class_to_paper, drop_poses, paper_pixels, radius=45, skip=(), half=None,
                    order="near", tried=(), max_tries=None, give_up=None, last_classes=()):
    """자동 분리수거에서 집을 물체: 관절 모델 범위(경계) 안, 색종이 위가 아님, 놓을 색종이 자세가 있음.
    order="near": 회전축에서 가까운 순 (먼 물체를 집다가 앞의 물체를 건드리지 않게), "score": 점수 높은 순.
    tried: 지금까지 집은 자리 목록. 같은 자리를 max_tries번 이상 집은 물체는 맨 뒤로 (다른 물체를 다 처리한 뒤 다시),
    give_up번 이상이면 아예 뺌. skip: 무조건 뺄 자리 목록.
    last_classes: 이 클래스들은 다른 물체를 다 집은 뒤에 (그 안에서는 같은 순서 규칙). 못 집어 미룬 물체보다는 먼저."""
    out = []
    for d in dets:
        paper = class_to_paper.get(d["cls"])
        if paper is None or paper not in drop_poses or not ik.in_range(*d["center"]):
            continue
        if near_paper(d["center"], paper_pixels, radius, half):
            continue
        if any(d["cls"] == c and math.hypot(d["center"][0] - u, d["center"][1] - v) < 30 for c, u, v in skip):
            continue
        n = tries_at(tried, d)
        if give_up and n >= give_up:
            continue
        out.append(((bool(max_tries and n >= max_tries), d["cls"] in last_classes), d))
    if order == "score":
        out.sort(key=lambda t: (t[0], -t[1]["score"]))
    else:
        out.sort(key=lambda t: (t[0], math.hypot(t[1]["center"][0] - ik.u0, t[1]["center"][1] - ik.v0), -t[1]["score"]))
    return [d for _, d in out]


def scene_counts(dets, ik, class_to_paper, paper_pixels, radius=45, half=None):
    """화면 물체 분류: 색종이 위(완료) / 경계 밖(제외) / 경계 안(남음)."""
    on = out = left = 0
    for d in dets:
        if class_to_paper.get(d["cls"]) is None:
            continue
        if near_paper(d["center"], paper_pixels, radius, half):
            on += 1
        elif not ik.in_range(*d["center"]):
            out += 1
        else:
            left += 1
    return on, out, left


def draw_papers(frame, paper_pixels, class_to_paper, drop_poses, radius=45, side=None, half=None):
    """색종이: side(픽셀)가 있으면 실제 크기 정사각형 + '놓인 것으로 보는 범위'(half) 점선, 없으면 반지름 radius 원."""
    for k, p in (paper_pixels or {}).items():
        if p is None:
            continue
        col = (0, 200, 0) if k in drop_poses else (0, 140, 255)
        c = (int(p[0]), int(p[1]))
        if side:
            h = side / 2.0
            cv.rectangle(frame, (int(p[0] - h), int(p[1] - h)), (int(p[0] + h), int(p[1] + h)), col, 2)
            if half and half > h:
                for x0, y0, x1, y1 in ((-half, -half, half, -half), (half, -half, half, half),
                                       (half, half, -half, half), (-half, half, -half, -half)):
                    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 6))
                    for t in range(0, n, 2):
                        a0, a1 = t / n, min(1.0, (t + 1) / n)
                        cv.line(frame, (int(p[0] + x0 + (x1 - x0) * a0), int(p[1] + y0 + (y1 - y0) * a0)),
                                (int(p[0] + x0 + (x1 - x0) * a1), int(p[1] + y0 + (y1 - y0) * a1)), col, 1)
            radius = int(max(h, half or 0))
        else:
            cv.circle(frame, c, radius, col, 2)
        names = ",".join(c for c, v in class_to_paper.items() if v == k)
        t = "%s: %s%s" % (k, names, "" if k in drop_poses else " (no pose)")
        cv.putText(frame, t, (int(p[0]) - radius, int(p[1]) + radius + 16), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv.putText(frame, t, (int(p[0]) - radius, int(p[1]) + radius + 16), cv.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return frame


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
             class_rules=None, wrist_sign=1.0, wrist_offset=0.0, aspect_min=1.25,
             class_to_paper=None, paper_pixels=None, drop_file=DROP_FILE, paper_radius=None, auto_settle=1.0,
             max_picks=None, return_order=("J2up", "J3", "J1", "J2=100", "J4", "J2"), return_lift=30,
             paper_pix_file=PAPER_PIX_FILE, paper_size_cm=6.0, paper_margin_cm=1.0, drop_lift=30, drop_hover=15,
             pick_order="near", max_tries=2, empty_checks=3, give_up_tries=4, approach_j3=0.0, last_classes=()):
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
    picker = Picker(arm, init_pose, via_pose, grip_close, hold_after_grasp, return_order, return_lift, drop_lift,
                    approach_j3, drop_hover)
    rules = dict(CLASS_RULES, **(class_rules or {}))
    c2p = dict(CLASS_TO_PAPER, **(class_to_paper or {}))
    papers = {k: tuple(v) for k, v in (paper_pixels or {}).items() if v}   # 설정 셀의 PAPERS
    saved = load_paper_pixels(paper_pix_file)                              # 화면에서 지정해 저장한 값이 있으면 그걸 씀
    if saved:
        papers.update(saved)
        print("색종이 픽셀 위치 (%s): %s" % (paper_pix_file, {k: tuple(map(int, v)) for k, v in saved.items()}))
    drops = load_drop_poses(drop_file)

    def paper_geom():
        """(색종이 한 변 px, '놓인 것' 판정 반폭 px, 원 반지름 px). 크기는 색종이 사이 거리로 계산 (2장 이상 지정 시).
        paper_radius를 직접 주면 원으로만 판정."""
        if paper_radius:
            return None, None, paper_radius
        s_ = paper_px_per_cm(papers)
        if s_ is None:
            return None, None, 45
        return paper_size_cm * s_, (paper_size_cm / 2.0 + paper_margin_cm) * s_, 45

    sz = paper_px_per_cm(papers)
    if sz:
        print("색종이 크기: 1 cm = %.1f px → %.0f cm 정사각형 = %.0f px (색종이 사이 거리로 계산)" % (sz, paper_size_cm, sz * paper_size_cm))
    print("분리수거:", "; ".join("%s → %s 색종이%s" % (c, PAPER_LABEL.get(k, k), "" if k in drops else " (놓는 자세 없음)")
                              for c, k in c2p.items() if c in det.names.values()))
    if not papers:
        print("※ 색종이 픽셀 위치가 없어요. 화면의 [색종이 위치 지정]으로 정해 주세요 (자동 분리수거에 필요)")
    print("클래스별 처리:", "; ".join("%s(손목회전 %s, %s%s)" % (
        c, "O" if r.get("rotate") else "X",
        ("그리퍼 %d 고정" % r["grip"]) if r.get("grip") is not None else "더 닫기 +%d" % r.get("extra_close", 0),
        (", 보정 " + ", ".join("%s %+g" % kv for kv in r["offset"].items())) if r.get("offset") else "")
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
    paper_w = widgets.Dropdown(options=[("%s 색종이" % PAPER_LABEL[k], k) for k in ("front", "left", "right")],
                               description='색종이', layout=widgets.Layout(width='240px'))
    b_free = widgets.Button(description='토크 끄기 (자세 잡기)', button_style='warning', layout=lay)
    b_hold = widgets.Button(description='토크 켜기', layout=lay)
    b_savedrop = widgets.Button(description='지금 자세 = 놓는 자세', button_style='success', layout=lay)
    b_godrop = widgets.Button(description='놓는 자세로 가 보기', layout=lay)
    b_auto = widgets.Button(description='자동 분리수거 시작', button_style='danger', layout=widgets.Layout(width='170px', height='38px'))
    b_stop = widgets.Button(description='자동 정지', layout=lay)
    pmode_w = widgets.ToggleButton(value=False, description='색종이 위치 지정', icon='crosshairs',
                                   layout=widgets.Layout(width='160px', height='38px'))
    pu_w = widgets.IntSlider(value=320, min=0, max=639, description='u (가로)', layout=widgets.Layout(width='420px'))
    pv_w = widgets.IntSlider(value=80, min=0, max=479, description='v (세로)', layout=widgets.Layout(width='420px'))
    b_setpix = widgets.Button(description='여기 = 이 색종이 위치', button_style='success', layout=widgets.Layout(width='170px', height='38px'))
    pix_box = widgets.VBox([widgets.HBox([pu_w, pv_w]), widgets.HBox([b_setpix,
                            widgets.HTML("목록에서 색종이를 고르고 십자를 그 색종이 <b>가운데</b>에 맞춘 뒤 저장 (화면 클릭도 가능)")])],
                           layout=widgets.Layout(display='none'))
    info = widgets.HTML()
    status = widgets.HTML()
    st = {"exit": False, "busy": False, "dets": [], "target": None, "click": None, "fps": 0.0,
          "hist": collections.deque(maxlen=n_vote), "auto": False, "skip": [], "tried": [], "done": []}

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

    def plan_for(tgt, grasp, to_paper):
        """목표 → (관절, 버릴 자세, 설명). to_paper면 클래스의 색종이 놓는 자세로."""
        (u, v), n = stable_center(list(st["hist"]), tgt)
        if not ik.in_range(u, v):
            return None, None, "<b style='color:red'>(%d, %d)는 배운 범위 밖이에요</b>" % (u, v)
        rule = rules.get(tgt["cls"], DEFAULT_RULE)
        ang = stable_angle(list(st["hist"]), tgt)
        j, notes = plan_grasp(ik, tgt, u, v, rule, ang, wrist_sign, wrist_offset, aspect_min, paper_px_per_cm(papers))
        drop = None
        if grasp:
            paper = c2p.get(tgt["cls"])
            if to_paper and paper in drops:
                drop = drops[paper]
                notes.append("%s 색종이에 놓기" % PAPER_LABEL.get(paper, paper))
            elif rule.get("drop") is not None:
                drop = drop_joints(ik, rule.get("drop"), approach_up)
        head = "%s (점수 %.2f) 중심 (u=%.0f, v=%.0f, 최근 %d프레임 중앙값) → 관절 %s%s%s" % (
            tgt["cls"], tgt["score"], u, v, n, [int(round(x)) for x in j], cls_note(tgt["cls"]),
            ("<br>처리: " + ", ".join(notes)) if notes else "")
        return j, drop, head

    def execute(tgt, grasp, to_paper=True):
        """집기 실행 (호출한 스레드에서 끝까지). 결과 글을 돌려준다."""
        j, drop, head = plan_for(tgt, grasp, to_paper)
        if j is None:
            return head
        steps = picker.pick(j, grasp, drop)
        tail = ""
        if grasp:
            tail = "<br>색종이에 놓고 초기 자세로" if drop is not None else (
                "<br>잡은 채로 초기 자세. [놓기]로 그리퍼를 여세요" if hold_after_grasp else "")
        return head + "<br>" + "<br>".join("%s: %s" % s_ for s_ in steps) + tail

    def do_pick(grasp):
        tgt = st["target"]
        if tgt is None:
            status.value = "<b style='color:red'>집을 물체가 없어요</b> (초록 테두리 안에서 인식된 물체가 있어야 해요)"
            return
        in_background("집기" if grasp else "이동", lambda: execute(tgt, grasp))

    # --- 색종이 놓는 자세 가르치기 ---
    def on_free(_):
        if st["busy"] or st["auto"]:
            status.value = "<b>움직이는 중에는 토크를 끌 수 없어요</b>"
            return
        arm.torque(False)
        status.value = ("<b style='color:orange'>토크 꺼짐</b>: 팔을 손으로 받치고 %s 색종이 위, 물체를 놓을 높이로 맞춘 뒤 "
                        "[지금 자세 = 놓는 자세]" % PAPER_LABEL[paper_w.value])

    def on_hold(_):
        arm.torque(True)
        status.value = "토크 켜짐 (저장하지 않음)"

    def on_savedrop(_):
        if st["busy"] or st["auto"]:
            status.value = "<b>움직이는 중이에요</b>"
            return
        st["busy"] = True                                    # 읽는 동안 인식을 멈춰서 서보 읽기가 덜 실패하게
        status.value = "관절값 읽는 중..."
        try:
            time.sleep(0.15)
            j = arm.read()
        finally:
            st["busy"] = False
        bad = [i + 1 for i in range(5) if j[i] is None]
        if bad:
            status.value = ("<b style='color:red'>J%s 값을 못 읽었어요 %s</b> — 팔을 받친 채로 잠깐 가만히 두고 다시 누르세요. "
                            "계속 안 되면 그 관절 서보 선(연결)을 확인하세요" % (", J".join(map(str, bad)), j))
            return
        drops[paper_w.value] = [float(x) for x in j[:5]]
        save_drop_poses(drops, drop_file)
        arm.torque(True)
        status.value = "%s 색종이 놓는 자세 저장: %s (%s) · 토크 켜짐" % (PAPER_LABEL[paper_w.value], [int(x) for x in j[:5]], drop_file)

    def on_godrop(_):
        k = paper_w.value
        if k not in drops:
            status.value = "<b style='color:red'>%s 색종이 놓는 자세가 아직 없어요</b>" % PAPER_LABEL[k]
            return
        in_background("놓는 자세로", lambda: "%s 색종이 놓는 자세: %s → 초기 자세 버튼으로 돌아가세요" % (
            PAPER_LABEL[k], arm.write(list(drops[k]) + [grip_open])))

    # --- 자동 분리수거 ---
    def auto_loop():
        empty, done = 0, 0
        status.value = "자동 분리수거 시작"
        try:
            if not picker.at_init:
                st["busy"] = True
                picker.go_init()
                st["busy"] = False
            # 경계 안에 집을 물체가 없을 때까지 계속 (max_picks가 숫자면 그만큼만)
            while st["auto"] and not st["exit"] and (not max_picks or done < max_picks):
                st["hist"].clear()
                time.sleep(auto_settle)                         # 팔이 빠진 화면으로 몇 프레임 인식
                while st["auto"] and len(st["hist"]) < st["hist"].maxlen:
                    time.sleep(0.05)
                side, half, rad = paper_geom()
                cands = sort_candidates(st["dets"], ik, c2p, drops, papers, rad, (), half, pick_order,
                                        st["tried"], max_tries, give_up_tries, tuple(last_classes or ()))
                on, out, left = scene_counts(st["dets"], ik, c2p, papers, rad, half)
                if not cands:
                    empty += 1                                  # 인식이 한두 번 놓칠 수 있어서 몇 번 확인하고 끝냄
                    status.value = "경계 안에 집을 물체 없음 확인 중... (%d/%d) | 색종이 위(완료) %d, 경계 밖(제외) %d" % (
                        empty, empty_checks, on, out)
                    if empty >= empty_checks:
                        break
                    continue
                empty = 0
                tgt = cands[0]
                st["busy"] = True
                try:
                    msg = execute(tgt, True, to_paper=True)
                finally:
                    st["busy"] = False
                done += 1
                st["done"].append((tgt["cls"], c2p.get(tgt["cls"])))
                # 같은 자리를 두 번 집었는데도 또 보이면 (집기 실패) 그 물체는 건너뜀
                key = (tgt["cls"], tgt["center"][0], tgt["center"][1])
                n = tries_at(st["tried"], tgt) + 1
                st["tried"].append(key)
                if give_up_tries and n >= give_up_tries:
                    st["skip"].append(key)
                    msg += ("<br><span style='color:red'>같은 자리를 %d번 집어도 그대로라 이 물체는 포기해요</span>" % n)
                elif max_tries and n >= max_tries:
                    msg += ("<br><span style='color:orange'>같은 자리를 %d번 집어서 이 물체는 맨 뒤로 미뤄요 "
                            "(다른 물체를 다 처리한 뒤 다시)</span>" % n)
                status.value = "%d번째 처리 (남은 물체 약 %d, 색종이 위 %d, 경계 밖 %d)<br>%s" % (
                    done, max(0, left - 1), on, out, msg)
            on, out, left = scene_counts(st["dets"], ik, c2p, papers, *paper_geom()[2:0:-1])
            status.value += ("<br><b>자동 분리수거 끝: %d번 집음</b> %s<br>색종이 위(완료) %d개, 경계 밖(제외) %d개%s" % (
                done, ", ".join("%s→%s" % (c, PAPER_LABEL.get(k, k)) for c, k in st["done"][-done:]) if done else "",
                on, out, (", 포기한 물체 %d개" % len(st["skip"])) if st["skip"] else ""))
        except Exception as e:
            status.value = "<b style='color:red'>자동 분리수거 오류: %s</b>" % e
        finally:
            st["auto"], st["busy"] = False, False

    def on_auto(_):
        if st["auto"] or st["busy"]:
            return
        if not papers:
            status.value = ("<b style='color:red'>색종이 화면 위치를 먼저 정하세요</b> ([색종이 위치 지정]) — 없으면 이미 "
                            "놓은 물체를 다시 집어요")
            return
        missing = sorted({PAPER_LABEL[k] for k in c2p.values() if k not in drops})
        if missing:
            status.value = "<b style='color:red'>놓는 자세가 없는 색종이: %s</b> (먼저 가르쳐 주세요)" % ", ".join(missing)
            return
        st["auto"], st["skip"], st["tried"] = True, [], []
        threading.Thread(target=auto_loop, daemon=True).start()

    def on_stop(_):
        st["auto"] = False
        status.value += "<br>정지 요청 (지금 동작이 끝나면 멈춰요)"

    def on_pmode(ch):
        pix_box.layout.display = '' if ch["new"] else 'none'
        if ch["new"]:
            k = paper_w.value
            if k in papers:
                pu_w.value, pv_w.value = int(papers[k][0]), int(papers[k][1])
            status.value = "%s 색종이 가운데에 십자를 맞추고 [여기 = 이 색종이 위치]" % PAPER_LABEL[paper_w.value]

    def on_setpix(_):
        k = paper_w.value
        papers[k] = (float(pu_w.value), float(pv_w.value))
        save_paper_pixels(papers, paper_pix_file)
        s_ = paper_px_per_cm(papers)
        status.value = "%s 색종이 위치 저장: (%d, %d) → %s. 다른 색종이도 목록에서 골라 같은 방법으로%s" % (
            PAPER_LABEL[k], pu_w.value, pv_w.value, paper_pix_file,
            ("<br>크기 계산: 1 cm = %.1f px, 색종이 %.0f cm = %.0f px" % (s_, paper_size_cm, s_ * paper_size_cm)) if s_ else
            "<br>(색종이를 2장 이상 지정하면 크기를 계산해 정사각형으로 보여 줘요)")

    pmode_w.observe(on_pmode, names="value")
    paper_w.observe(lambda ch: (setattr(pu_w, "value", int(papers[ch["new"]][0])), setattr(pv_w, "value", int(papers[ch["new"]][1])))
                    if pmode_w.value and ch["new"] in papers else None, names="value")

    b_pick.on_click(lambda _: do_pick(True))
    b_check.on_click(lambda _: do_pick(False))
    b_init.on_click(lambda _: in_background("초기 자세", lambda: "<br>".join("%s: %s" % s for s in picker.go_init())))
    b_release.on_click(lambda _: in_background("놓기", lambda: "그리퍼 열기: %d" % arm.grip(grip_open)))
    b_exit.on_click(lambda _: st.update(exit=True, auto=False))
    b_setpix.on_click(on_setpix)
    for b, f in ((b_free, on_free), (b_hold, on_hold), (b_savedrop, on_savedrop), (b_godrop, on_godrop), (b_auto, on_auto),
                 (b_stop, on_stop)):
        b.on_click(f)

    try:                                                  # ipyevents가 있으면 상자를 클릭해서 고르기
        from ipyevents import Event
        ev = Event(source=img_w, watched_events=['click'])

        def on_click(e):
            xy = (e["relativeX"] * 640 / max(e.get("boundingRectWidth", 640), 1),
                  e["relativeY"] * 480 / max(e.get("boundingRectHeight", 480), 1))
            if pmode_w.value:                                 # 색종이 위치 지정 중이면 십자를 그 자리로
                pu_w.value, pv_w.value = int(xy[0]), int(xy[1])
            else:
                st["click"] = xy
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
                side, half, rad = paper_geom()
                draw_papers(view, papers, c2p, drops, rad, side, half)
                if pmode_w.value:                             # 색종이 위치 지정 십자 (+ 크기를 알면 색종이 정사각형)
                    cv.drawMarker(view, (pu_w.value, pv_w.value), (0, 0, 255), cv.MARKER_CROSS, 40, 2)
                    if side:
                        h = int(side / 2)
                        cv.rectangle(view, (pu_w.value - h, pv_w.value - h), (pu_w.value + h, pv_w.value + h), (0, 0, 255), 1)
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
                                          None, wrist_sign, wrist_offset, aspect_min, paper_px_per_cm(papers))
                    info.value = ("인식 %d개 | 선택: <b>%s</b> %.2f, 중심 (%.0f, %.0f) → 관절 <b>%s</b>%s%s | %.1f FPS" % (
                        len(st["dets"]), t["cls"], t["score"], t["center"][0], t["center"][1],
                        [int(round(x)) for x in j], cls_note(t["cls"]),
                        ("<br>처리: " + ", ".join(notes)) if notes else "", st["fps"]))
        finally:
            cam.release()
            status.value += " | 카메라 닫힘"

    UI.update(img=img_w, info=info, status=status, want=want_w, rules=rules, pick=lambda: do_pick(True),
              check=lambda: do_pick(False), init=lambda: b_init.click(), release=lambda: b_release.click(),
              stop=lambda: st.update(exit=True, auto=False), busy=lambda: st["busy"], state=st, arm=arm, ik=ik,
              paper=paper_w, free=lambda: on_free(None), hold=lambda: on_hold(None), savedrop=lambda: on_savedrop(None),
              godrop=lambda: on_godrop(None), auto=lambda: on_auto(None), auto_stop=lambda: on_stop(None),
              drops=drops, papers=papers, pmode=pmode_w, pu=pu_w, pv=pv_w, setpix=lambda: on_setpix(None))
    display(widgets.VBox([img_w, info, widgets.HBox([want_w, b_pick, b_check]),
                          widgets.HBox([b_init, b_release, b_exit]),
                          widgets.HTML("<b>분리수거</b>: 색종이마다 놓는 자세를 한 번 가르친 뒤 [자동 분리수거 시작]"),
                          widgets.HBox([paper_w, b_free, b_hold, b_savedrop, b_godrop]),
                          widgets.HBox([pmode_w]), pix_box,
                          widgets.HBox([b_auto, b_stop]), status]))
    status.value = hint
    if init_at_start:                                       # 시작할 때 초기 자세로 (탑뷰를 가리지 않게)
        in_background("초기 자세", lambda: hint + "<br>" + "<br>".join("%s: %s" % s for s in picker.go_init()))
    threading.Thread(target=loop, daemon=True).start()
