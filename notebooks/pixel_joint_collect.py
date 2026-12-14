"""탑뷰 화면에서 고른 지점의 픽셀 좌표 (u, v)와 그때의 로봇 관절값 (J1~J6)을 CSV로 저장한다.

사용 (Jupyter 셀): %run pixel_joint_collect.py   (또는 이 파일 내용을 셀에 붙여 넣고 실행)
필요: 탑뷰 영상 보내기 (호스트에서 rpicam-vid ... tcp://0.0.0.0:8554), Arm_Lib (Dofbot)
다른 .py 파일은 필요 없다. top_calib.json이 같은 폴더에 있으면 책상 좌표 (x, y, r, θ)도 같이 저장한다.

한 점 저장하는 순서
1. 슬라이더(또는 화면 클릭)로 빨간 십자를 원하는 지점에 맞춘다 (오른쪽 확대 화면 참고)
2. [토크 끄기] → 팔을 손으로 받친 채 그 지점을 집는 자세로 맞춘다
3. [저장] → (u, v)와 관절값 6개가 CSV에 한 줄로 저장된다 (note 칸 = 고른 클래스 이름)
4. [토크 켜기] → 다음 지점으로

클래스(물체 종류): 비닐(vinyl) / 종이(a4) / 우유곽(carton) / 요구르트(yakult) / 요거트(yogurt)
- 저장할 때 고른 클래스가 note 칸에 영어 이름으로 들어간다 (best.onnx 클래스 이름과 같음 → pixel_train_cls 학습에 바로 사용)
- 실시간 화면에 저장한 점이 클래스마다 다른 색으로 표시된다 (예전에 '종이' 등 한글로 저장한 점도 같은 클래스로 인식)
"""
import csv
import json
import math
import os
import socket
import threading
import time

import cv2 as cv
import numpy as np

# ---------------- 설정 ----------------
CAMERA = "tcp://127.0.0.1:8554"     # 안 되면 "tcp://172.17.0.1:8554". USB 카메라면 숫자 (예: 8)
CSV_FILE = "pixel_joints.csv"       # 저장 파일 (있으면 뒤에 이어서 저장)
CALIB_FILE = "top_calib.json"       # 있으면 책상 좌표도 저장 (없어도 됨)
UI = {}                             # 화면 위젯·버튼 함수 (다른 셀에서 확인용)
# 클래스: (화면 이름, 저장 이름, 점 색 BGR)
CLASSES = [("비닐", "vinyl", (255, 0, 255)), ("종이", "a4", (255, 255, 255)), ("우유곽", "carton", (255, 140, 0)),
           ("요구르트", "yakult", (0, 140, 255)), ("요거트", "yogurt", (0, 230, 230))]
CLASS_ALIAS = {"비닐": "vinyl", "종이": "a4", "A4": "a4", "우유곽": "carton", "요구르트": "yakult",
               "요거트": "yogurt", "요플레": "yogurt"}     # 예전에 한글 메모로 저장한 점도 같은 클래스로
CLASS_COLOR = {c: col for _, c, col in CLASSES}
FIELDS = ["time", "u", "v", "j1", "j2", "j3", "j4", "j5", "j6", "x", "y", "r", "theta", "note"]


# ---------------- 카메라 (가장 최근 화면만 유지) ----------------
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


# ---------------- 팔 ----------------
def open_arm():
    try:
        from Arm_Lib import Arm_Device
        return Arm_Device()
    except Exception as e:
        print("※ Arm_Lib을 쓸 수 없어요 (관절값 없이 픽셀만 저장돼요):", e)
        return None


def read_joints(arm, tries=3):
    """관절 6개 읽기. 못 읽은 관절은 몇 번 더 시도하고, 끝내 못 읽으면 None."""
    if arm is None:
        return [None] * 6
    out = []
    for i in range(1, 7):
        v = None
        for _ in range(tries):
            v = arm.Arm_serial_servo_read(i)
            if v is not None:
                break
            time.sleep(0.02)
        out.append(v)
        time.sleep(0.01)
    return out


# ---------------- 책상 좌표 (top_calib.json이 있을 때만) ----------------
def load_homography(path=CALIB_FILE):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return np.array(json.load(f)["H"], float)


def pixel_to_world(H, u, v):
    p = H @ np.array([u, v, 1.0])
    x, y = p[0] / p[2], p[1] / p[2]
    return x, y, math.hypot(x, y), math.degrees(math.atan2(y, x))


# ---------------- CSV ----------------
def append_row(row, path=CSV_FILE):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        w.writerow([row.get(k, "") if row.get(k) is not None else "" for k in FIELDS])


def load_rows(path=CSV_FILE):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def delete_last(path=CSV_FILE):
    if not os.path.exists(path):
        return False
    lines = open(path).read().splitlines()
    if len(lines) <= 1:
        return False
    with open(path, "w") as f:
        f.write("\n".join(lines[:-1]) + "\n")
    return True


def row_class(row):
    note = (row.get("note") or "").strip()
    return CLASS_ALIAS.get(note, note)


def class_counts(rows):
    cnt = {c: 0 for _, c, _ in CLASSES}
    other = 0
    for r in rows:
        c = row_class(r)
        if c in cnt:
            cnt[c] += 1
        else:
            other += 1
    return cnt, other


def draw_points(view, rows, only=None):
    """저장한 점을 클래스 색으로 (검은 테두리). only를 주면 그 클래스만."""
    for row in rows:
        c = row_class(row)
        if only is not None and c != only:
            continue
        try:
            p = (int(float(row["u"])), int(float(row["v"])))
        except (ValueError, KeyError, TypeError):
            continue
        cv.circle(view, p, 6, (0, 0, 0), -1)
        cv.circle(view, p, 4, CLASS_COLOR.get(c, (160, 160, 160)), -1)
    return view


def draw_legend(view, counts, current):
    y = 18
    for name, c, col in CLASSES:
        cv.circle(view, (14, y - 5), 6, (0, 0, 0), -1)
        cv.circle(view, (14, y - 5), 4, col, -1)
        t = "%s %d" % (c, counts.get(c, 0))
        thick = 2 if c == current else 1
        cv.putText(view, t, (26, y), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), thick + 2)
        cv.putText(view, t, (26, y), cv.FONT_HERSHEY_SIMPLEX, 0.5, col, thick)
        if c == current:
            cv.putText(view, "<", (26 + 9 * len(t) + 4, y), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        y += 20
    return view


def zoom_view(frame, u, v, half=40, scale=4):
    pad = cv.copyMakeBorder(frame, half, half, half, half, cv.BORDER_CONSTANT, value=(0, 0, 0))
    crop = pad[int(v):int(v) + 2 * half, int(u):int(u) + 2 * half]
    z = cv.resize(crop, (2 * half * scale, 2 * half * scale), interpolation=cv.INTER_NEAREST)
    c = half * scale
    cv.line(z, (c, 0), (c, 2 * c), (0, 0, 255), 1)
    cv.line(z, (0, c), (2 * c, c), (0, 0, 255), 1)
    return z


# ---------------- 화면 ----------------
def run():
    import ipywidgets as widgets
    from IPython.display import display

    cam = LatestFrame(open_camera(CAMERA))
    arm = open_arm()
    H = load_homography()
    print("책상 좌표 변환:", "있음 (x, y, r, θ도 저장)" if H is not None else "없음 (픽셀과 관절값만 저장)")
    for _ in range(50):                                  # 첫 화면 기다리기
        ok, first = cam.read()
        if ok:
            break
        time.sleep(0.1)
    if not ok:
        print("탑뷰 화면이 안 들어와요. 호스트의 rpicam-vid가 켜져 있는지 확인하세요.")
        cam.release()
        return
    Hh, Ww = first.shape[:2]

    lay = widgets.Layout(width='130px', height='38px')
    img_w = widgets.Image(format='jpg', width=Ww, height=Hh)
    zoom_w = widgets.Image(format='jpg', width=320, height=320)
    su = widgets.IntSlider(value=Ww // 2, min=0, max=Ww - 1, description='u (가로 px)', layout=widgets.Layout(width='640px'))
    sv = widgets.IntSlider(value=Hh // 2, min=0, max=Hh - 1, description='v (세로 px)', layout=widgets.Layout(width='640px'))
    b_off = widgets.Button(description='토크 끄기', button_style='warning', layout=lay)
    b_on = widgets.Button(description='토크 켜기', button_style='success', layout=lay)
    b_save = widgets.Button(description='저장', button_style='primary', layout=lay)
    b_undo = widgets.Button(description='마지막 삭제', layout=lay)
    b_clear = widgets.Button(description='화면 점 초기화', button_style='info', layout=lay,
                             tooltip='화면에서만 지워요 (CSV 데이터는 그대로)')
    b_showall = widgets.Button(description='전체 점 보기', layout=lay)
    b_exit = widgets.Button(description='종료', button_style='danger', layout=lay)
    cls_w = widgets.ToggleButtons(options=[("%s (%s)" % (n, c), c) for n, c, _ in CLASSES], value="a4",
                                  description='클래스', style={'button_width': '115px'})
    only_w = widgets.Checkbox(value=False, description='고른 클래스 점만 보기', indent=False)
    pos_lbl = widgets.Label()
    status = widgets.HTML()
    st = {"exit": False, "hide_before": 0}       # hide_before: 이 줄 수까지는 화면에 안 그림 (데이터는 그대로)

    def show_status(msg=""):
        rows = load_rows()
        cnt, other = class_counts(rows)
        per = " · ".join("%s %d" % (n, cnt[c]) for n, c, _ in CLASSES) + (" · 기타 %d" % other if other else "")
        status.value = "저장된 점 <b>%d</b>개 (%s) [%s]%s" % (len(rows), CSV_FILE, per, ("<br>" + msg) if msg else "")

    def on_off(_):
        if arm is not None:
            arm.Arm_serial_set_torque(0)
        show_status("<b style='color:orange'>토크 꺼짐: 팔을 손으로 받치고 자세를 맞추세요</b>")

    def on_on(_):
        if arm is not None:
            arm.Arm_serial_set_torque(1)
        show_status("토크 켜짐")

    def on_save(_):
        u, v = su.value, sv.value
        j = read_joints(arm)
        if arm is not None and any(x is None for x in j[:5]):
            show_status("<b style='color:red'>관절값을 읽지 못했어요 %s. 다시 [저장]을 눌러 보세요</b>" % j)
            return
        row = {"time": "%.3f" % time.time(), "u": u, "v": v, "note": cls_w.value}
        row.update({"j%d" % (i + 1): j[i] for i in range(6)})
        if H is not None:
            x, y, r, th = pixel_to_world(H, u, v)
            row.update({"x": "%.2f" % x, "y": "%.2f" % y, "r": "%.2f" % r, "theta": "%.2f" % th})
        append_row(row)
        show_status("저장: <b>%s</b> (u=%d, v=%d) → 관절 %s" % (cls_w.value, u, v, j))

    def on_undo(_):
        show_status("마지막 점 삭제" if delete_last() else "지울 점이 없어요")

    def on_clear(_):
        st["hide_before"] = len(load_rows())
        show_status("화면의 점을 지웠어요 (CSV에 저장된 %d개는 그대로). 이제부터 저장하는 점만 보여요" % st["hide_before"])

    def on_showall(_):
        st["hide_before"] = 0
        show_status("저장된 점을 모두 다시 보여요")

    for b, f in ((b_off, on_off), (b_on, on_on), (b_save, on_save), (b_undo, on_undo), (b_clear, on_clear),
                 (b_showall, on_showall)):
        b.on_click(f)
    b_exit.on_click(lambda _: st.update(exit=True))

    try:                                                 # ipyevents가 있으면 화면 클릭으로도 지점 선택
        from ipyevents import Event
        ev = Event(source=img_w, watched_events=['click'])
        def on_click(e):
            su.value = int(np.clip(e["relativeX"] * Ww / max(e.get("boundingRectWidth", Ww), 1), 0, Ww - 1))
            sv.value = int(np.clip(e["relativeY"] * Hh / max(e.get("boundingRectHeight", Hh), 1), 0, Hh - 1))
        ev.on_dom_event(on_click)
        click_msg = "화면을 클릭하거나 슬라이더로 지점을 고르세요"
    except ImportError:
        click_msg = "슬라이더로 지점을 고르세요 (클릭 선택: pip install ipyevents)"

    def loop():
        try:
            while not st["exit"]:
                ok, frame = cam.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                view = frame.copy()
                rows = load_rows()                       # 저장한 점: 클래스 색
                draw_points(view, rows[min(st["hide_before"], len(rows)):], cls_w.value if only_w.value else None)
                draw_legend(view, class_counts(rows)[0], cls_w.value)
                u, v = su.value, sv.value
                cv.drawMarker(view, (u, v), (0, 0, 255), cv.MARKER_CROSS, 30, 2)
                img_w.value = cv.imencode('.jpg', view)[1].tobytes()
                zoom_w.value = cv.imencode('.jpg', zoom_view(frame, u, v))[1].tobytes()
                txt = "선택 지점: u=%d, v=%d" % (u, v)
                if H is not None:
                    x, y, r, th = pixel_to_world(H, u, v)
                    txt += " | 책상 x=%.1f, y=%.1f cm (r=%.1f cm, θ=%.1f°)" % (x, y, r, th)
                pos_lbl.value = txt
                time.sleep(1 / 15)
        finally:
            cam.release()
            status.value += " | 카메라 닫힘"

    UI.update(su=su, sv=sv, status=status, pos=pos_lbl, cls=cls_w, only=only_w, img=img_w, save=on_save, undo=on_undo, clear=on_clear, showall=on_showall,
              torque_off=on_off, torque_on=on_on, stop=lambda: st.update(exit=True))
    show_status(click_msg)
    display(widgets.VBox([
        widgets.HBox([img_w, widgets.VBox([widgets.Label("십자 주변 확대"), zoom_w])]),
        su, sv, pos_lbl,
        cls_w, widgets.HBox([b_off, b_on, b_save, b_undo, b_exit]),
        widgets.HBox([b_clear, b_showall, only_w]),
        status,
    ]))
    threading.Thread(target=loop, daemon=True).start()


run()
