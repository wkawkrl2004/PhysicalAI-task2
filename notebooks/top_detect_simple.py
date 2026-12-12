"""탑뷰 카메라 + 학습 모델(best.onnx)로 물체 인식만 하는 단독 코드.

다른 파일(object_tracker.py, top_calib.py 등)이 필요 없다. 이 파일과 best.onnx만 있으면 된다.
Jupyter 셀에서:
    %run top_detect_simple.py
또는 이 파일 내용을 셀에 그대로 붙여 넣고 실행. [종료] 버튼으로 멈춘다.

탑뷰 영상은 호스트에서 보내는 rpicam-vid MJPEG(tcp)를 받는다:
    while true; do rpicam-vid -t 0 -n --width 640 --height 480 --framerate 15 --codec mjpeg --listen -o tcp://0.0.0.0:8554; sleep 1; done
"""
import ast
import socket
import threading
import time

import cv2 as cv
import numpy as np

# ---------------- 설정 ----------------
MODEL = "best.onnx"                 # 탑뷰로 학습한 모델 (Colab에서 받은 best.onnx)
CAMERA = "tcp://127.0.0.1:8554"     # 안 되면 "tcp://172.17.0.1:8554". USB 카메라면 숫자 (예: 8)
CONF = 0.47                         # 점수 기준 (학습 결과 F1 최대값)
IOU = 0.5                           # 겹친 상자 정리 기준
COLORS = {"carton": (255, 120, 0), "vinyl": (255, 0, 255), "yogurt": (0, 220, 220), "yakult": (0, 160, 255), "a4": (255, 255, 255)}
STATE = {"dets": [], "fps": 0.0}    # 가장 최근 인식 결과 (다른 셀에서 STATE["dets"]로 읽을 수 있음)


# ---------------- 모델 ----------------
class Detector:
    def __init__(self, path):
        self.names, self.size = {}, 640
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
        pred = out[0].T                                        # (후보 수, 4 + 클래스 수)
        cls = pred[:, 4:].argmax(1)
        score = pred[np.arange(len(pred)), 4 + cls]
        keep = score >= CONF
        pred, cls, score = pred[keep], cls[keep], score[keep]
        boxes = []
        for cx, cy, w, h in pred[:, :4]:
            boxes.append([(cx - w / 2 - dx) / r, (cy - h / 2 - dy) / r, w / r, h / r])
        dets = []
        for i in np.array(cv.dnn.NMSBoxes(boxes, score.tolist(), CONF, IOU)).reshape(-1):
            x, y, w, h = boxes[i]
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(W, int(x + w)), min(H, int(y + h))
            dets.append({"cls": self.names.get(int(cls[i]), str(int(cls[i]))), "score": float(score[i]),
                         "box": (x0, y0, x1 - x0, y1 - y0), "center": ((x0 + x1) / 2, (y0 + y1) / 2)})
        return dets


# ---------------- 카메라 ----------------
class TcpMjpeg:
    """rpicam-vid의 MJPEG tcp 영상을 직접 받는다 (OpenCV FFMPEG 필요 없음)."""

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


def draw(frame, dets):
    for d in dets:
        x, y, w, h = d["box"]
        col = COLORS.get(d["cls"], (0, 255, 0))
        cv.rectangle(frame, (x, y), (x + w, y + h), col, 2)
        t = "%s %.2f" % (d["cls"], d["score"])
        cv.putText(frame, t, (x, max(15, y - 6)), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv.putText(frame, t, (x, max(15, y - 6)), cv.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return frame


# ---------------- 실행 (Jupyter 화면) ----------------
def run():
    import ipywidgets as widgets
    from IPython.display import display

    det = Detector(MODEL)
    cam = LatestFrame(open_camera(CAMERA))            # 항상 가장 최근 화면으로 인식
    img_w = widgets.Image(format="jpg", width=640, height=480)
    info = widgets.Label()
    stop = widgets.Button(description="종료", button_style="danger")
    flag = {"stop": False}
    stop.on_click(lambda _: flag.update(stop=True))
    display(widgets.VBox([img_w, info, stop]))

    def loop():
        t_last, fps, n = time.time(), 0.0, -1
        try:
            while not flag["stop"]:
                n, frame = cam.latest(n)
                if frame is None:
                    info.value = "카메라 화면을 읽지 못함 (rpicam-vid가 켜져 있는지 확인)"
                    continue
                t0 = time.time()
                dets = det.detect(frame)
                ms = (time.time() - t0) * 1000
                STATE["dets"] = dets
                img_w.value = cv.imencode(".jpg", draw(frame, dets))[1].tobytes()
                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-3)
                t_last = now
                STATE["fps"] = fps
                info.value = "인식 %.1f FPS (%.0f ms) | 카메라 %.1f FPS | %s" % (fps, ms, cam.fps, ", ".join(
                    "%s %.2f (%d,%d)" % (d["cls"], d["score"], d["center"][0], d["center"][1]) for d in dets) or "물체 없음")
        except Exception as e:
            info.value = "에러로 정지: %r" % (e,)
        finally:
            cam.release()
            info.value += " | 종료됨"

    threading.Thread(target=loop, daemon=True).start()


run()
