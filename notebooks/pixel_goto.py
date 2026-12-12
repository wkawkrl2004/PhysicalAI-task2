"""학습한 모델(pixel_ik_model.npz)로 탑뷰 픽셀 좌표 (u, v)에 팔을 보낸다. 다른 .py 파일은 필요 없다.

- 실시간 탑뷰 화면에서 클릭(ipyevents) 또는 슬라이더로 지점을 고르면, 모델이 관절값을 예측해 보여 준다
- [이동]: 위에서 접근 → 그리퍼 연 채 내려가기 (위치 확인용)
- [집기]: 내려가서 닫기 → 살짝 들어 올리기 → 바로 초기 자세 (그리퍼는 닫은 채) → [놓기]로 그리퍼 열기
필요: numpy, opencv(cv2), ipywidgets, Arm_Lib, 탑뷰 영상 (호스트 rpicam-vid ... tcp://0.0.0.0:8554)

모델 구조 (pixel_train.py로 학습)
- (u, v) → 극좌표 특징 φ = atan2(u0-u, v0-v) [도], d = |(u, v) - (u0, v0)| [px]
- MLP (tanh) → J1~J4. J1은 j1_source가 'formula'면 a·φ + b 식을 쓴다
- J5, J6(그리퍼 닫힘)은 시연 중앙값
"""
import json
import math
import socket
import threading
import time

import numpy as np

try:
    import cv2 as cv
except ImportError:          # 모델 계산만 쓸 때는 opencv 없어도 됨
    cv = None

IK_MODEL_DEFAULT = "pixel_ik_cls.npz"   # (노트북 설정의 MODEL_FILE을 덮어쓰지 않게 다른 이름)
UI = {}                                  # 화면 위젯·버튼 함수 (다른 셀에서 확인용)
JOINT_LIMITS = [(0, 180), (0, 180), (0, 180), (0, 180), (0, 270)]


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
    def __init__(self, cam):
        self.cam, self.frame, self._stop = cam, None, False
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            ok, f = self.cam.read()
            if ok and f is not None:
                with self._lock:
                    self.frame = f
            else:
                time.sleep(0.05)

    def read(self):
        with self._lock:
            return (self.frame is not None), (None if self.frame is None else self.frame.copy())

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
# 실시간 화면 + 좌표 지정 + 이동
# ---------------------------------------------------------------------------
def run_live(model_file=IK_MODEL_DEFAULT, camera="tcp://127.0.0.1:8554", init_pose=(90, 150, 0, 0, 90, 30),
             grip_open=30, grip_close=None, move_ms=1500, approach_up=15):
    import ipywidgets as widgets
    from IPython.display import display

    ik = PixelIK(model_file)
    arm = Arm(grip_open, move_ms, approach_up)
    print(ik.summary())
    raw = connect_camera(camera)
    if raw is None:
        return
    cam = LatestFrame(raw)
    for _ in range(50):
        ok, first = cam.read()
        if ok:
            break
        time.sleep(0.1)
    if not ok:
        print("탑뷰 화면이 안 들어와요. 호스트의 rpicam-vid가 켜져 있는지, CAMERA 주소가 맞는지 확인하세요.")
        cam.release()
        return
    Hh, Ww = first.shape[:2]

    lay = widgets.Layout(width='130px', height='38px')
    img_w = widgets.Image(format='jpg', width=Ww, height=Hh)
    su = widgets.IntSlider(value=int(ik.u0), min=0, max=Ww - 1, description='u (가로)', layout=widgets.Layout(width='640px'))
    sv = widgets.IntSlider(value=int(max(ik.v0 - sum(ik.d_range) / 2, 0)), min=0, max=Hh - 1, description='v (세로)',
                           layout=widgets.Layout(width='640px'))
    b_move = widgets.Button(description='이동 (확인)', button_style='info', layout=lay)
    b_grasp = widgets.Button(description='집기 → 초기 자세', button_style='warning', layout=widgets.Layout(width='160px', height='38px'))
    b_release = widgets.Button(description='놓기 (그리퍼 열기)', layout=widgets.Layout(width='150px', height='38px'))
    b_init = widgets.Button(description='초기 자세', layout=lay)
    b_exit = widgets.Button(description='종료', button_style='danger', layout=lay)
    cls_w = widgets.Dropdown(options=ik.classes or ["(없음)"], description='물체', layout=widgets.Layout(width='220px'),
                             disabled=not ik.classes)            # 클래스 입력 모델일 때 어떤 물체로 계산할지
    pred_lbl = widgets.HTML()
    status = widgets.HTML("초록 테두리 안을 고르세요 (모델이 배운 범위)")
    st = {"exit": False, "busy": False, "last": None}

    def predict_now():
        u, v = su.value, sv.value
        j, phi, d = ik.predict(u, v, cls_w.value if ik.classes else None)
        return u, v, j, phi, d, ik.in_range(u, v)

    def in_background(name, fn):
        if st["busy"]:
            status.value = "<b>아직 움직이는 중이에요</b>"
            return
        st["busy"] = True
        status.value = name + " 중..."

        def work():
            try:
                status.value = fn()
            except Exception as e:                       # 화면 스레드는 살려 둔다
                status.value = "<b style='color:red'>오류: %s</b>" % e
            finally:
                st["busy"] = False
        threading.Thread(target=work, daemon=True).start()

    def do_move(grasp):
        u, v, j, phi, d, ok = predict_now()
        if not ok:
            status.value = "<b style='color:red'>(%d, %d)는 배운 범위 밖이라 움직이지 않아요</b>" % (u, v)
            return
        st["last"] = (u, v)

        def fn():
            steps = arm.goto(j, grasp=grasp, grip_close=grip_close, home=init_pose if grasp else None)
            return "(%d, %d) %s 완료<br>%s" % (u, v, "집기" if grasp else "이동",
                                              "<br>".join("%s: %s" % s for s in steps))
        in_background("집기" if grasp else "이동", fn)

    b_move.on_click(lambda _: do_move(False))
    b_grasp.on_click(lambda _: do_move(True))
    b_release.on_click(lambda _: in_background("놓기", lambda: "그리퍼 열기: %d" % arm.grip(grip_open)))
    b_init.on_click(lambda _: in_background("초기 자세", lambda: "초기 자세: %s" % arm.write(init_pose)))
    b_exit.on_click(lambda _: st.update(exit=True))

    try:                                                 # ipyevents가 있으면 화면 클릭으로 지점 선택
        from ipyevents import Event
        ev = Event(source=img_w, watched_events=['click'])

        def on_click(e):
            su.value = int(np.clip(e["relativeX"] * Ww / max(e.get("boundingRectWidth", Ww), 1), 0, Ww - 1))
            sv.value = int(np.clip(e["relativeY"] * Hh / max(e.get("boundingRectHeight", Hh), 1), 0, Hh - 1))
        ev.on_dom_event(on_click)
        status.value = "화면을 클릭하거나 슬라이더로 지점을 고르세요 (초록 테두리 안)"
    except ImportError:
        status.value = "슬라이더로 지점을 고르세요 (화면 클릭으로 고르려면: pip install ipyevents)"

    def loop():
        try:
            while not st["exit"]:
                ok, frame = cam.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                view = frame.copy()
                draw_reach(view, ik)
                u, v, j, phi, d, inr = predict_now()
                if st["last"] is not None:
                    cv.circle(view, st["last"], 6, (255, 0, 255), 2)        # 마지막으로 보낸 지점
                cv.drawMarker(view, (u, v), (0, 0, 255) if inr else (0, 140, 255), cv.MARKER_CROSS, 30, 2)
                img_w.value = cv.imencode('.jpg', view)[1].tobytes()
                pred_lbl.value = ("지점 <b>(u=%d, v=%d)</b> | φ=%.0f°, d=%.0f px → 예측 관절 <b>%s</b>%s" % (
                    u, v, phi, d, [int(round(x)) for x in j],
                    "" if inr else " <b style='color:red'>(범위 밖)</b>"))
                time.sleep(1 / 15)
        finally:
            cam.release()
            status.value += " | 카메라 닫힘"

    UI.update(su=su, sv=sv, status=status, pred=pred_lbl, img=img_w, move=lambda: do_move(False), grasp=lambda: do_move(True),
              release=lambda: b_release.click(), init=lambda: b_init.click(), stop=lambda: st.update(exit=True),
              busy=lambda: st["busy"], arm=arm, ik=ik)
    display(widgets.VBox([img_w, su, sv, pred_lbl,
                          widgets.HBox([cls_w, b_move, b_grasp, b_release, b_init, b_exit]), status]))
    threading.Thread(target=loop, daemon=True).start()
