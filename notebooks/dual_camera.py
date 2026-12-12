"""카메라 2대(손목 USB 카메라 + 탑뷰 CSI 카메라)를 동시에 켜는 도구.

카메라 지정 방법 (source)
- 숫자 (예: 0)          : USB 카메라 /dev/video0 (OpenCV V4L2)
- "csi" 또는 "csi:0"    : 라즈베리파이 CSI 카메라. Picamera2 → GStreamer libcamerasrc 순서로 시도
- "picam" / "picam:1"   : Picamera2로만 열기 (Pi 5에 CSI 포트가 2개라 번호 0, 1)
- "tcp://호스트:포트"     : 호스트에서 rpicam-vid로 보내는 영상 받기 (Docker 안에서 CSI가 안 열릴 때)
- 그 밖의 문자열         : OpenCV에 그대로 전달 (GStreamer 파이프라인, rtsp 주소 등)

Pi 5의 CSI 카메라는 /dev/video*를 OpenCV로 직접 열 수 없고 libcamera를 거쳐야 한다.

- list_cameras(): 라즈베리파이에서 실제 카메라만 골라 (번호, 이름) 목록을 돌려준다.
  (pispbe, rpivid, rp1-cfe 같은 카메라가 아닌 장치와 메타데이터 장치는 뺀다)
- CameraStream: 카메라마다 스레드 하나가 계속 읽어서 "가장 최근 프레임"만 들고 있다.
  화면 처리나 YOLO가 느려도 오래된 프레임이 쌓이지 않는다.
- save_camera_config / load_camera_config: 어느 번호가 손목·탑뷰인지 cameras.json에 저장한다.

USB 2.0 카메라 2대를 YUYV(비압축)로 쓰면 USB 대역폭이 부족할 수 있어서,
기본으로 초당 프레임 수(fps)를 15로 낮춰서 연다.
Python 3.8 이상.
"""
import glob
import json
import os
import re
import socket
import threading
import time

import cv2 as cv
import numpy as np

from object_tracker import open_camera

CAMERA_FILE = "cameras.json"
NOT_CAMERA = ("pispbe", "rpivid", "rp1-cfe", "hevc", "bcm2835", "unicam", "isp", "codec")


def _video_devices():
    """/sys에서 (번호, 장치 이름) 목록. 읽을 수 없으면 /dev/video*의 번호만."""
    out = []
    for p in sorted(glob.glob("/sys/class/video4linux/video*")):
        m = re.search(r"video(\d+)$", p)
        if not m:
            continue
        try:
            with open(os.path.join(p, "name")) as f:
                name = f.read().strip()
        except OSError:
            name = ""
        out.append((int(m.group(1)), name))
    if not out:
        for p in sorted(glob.glob("/dev/video*")):
            m = re.search(r"video(\d+)$", p)
            if m:
                out.append((int(m.group(1)), ""))
    return sorted(out)


def list_cameras(verbose=True):
    """프레임이 실제로 읽히는 카메라 [(번호, 이름)]. 다른 프로그램이 쓰는 카메라는 안 잡힌다."""
    found = []
    for idx, name in _video_devices():
        if any(k in name.lower() for k in NOT_CAMERA):
            continue
        cap = open_camera(idx, verbose=False)
        if cap is None:            # 메타데이터 장치(예: video1) 등
            continue
        cap.release()
        found.append((idx, name))
        if verbose:
            print("카메라 %d: %s" % (idx, name or "(이름 없음)"))
    if verbose and not found:
        print("카메라를 찾지 못했어요. ls /dev/video* 확인, 카메라를 쓰는 다른 노트북 종료, "
              "Docker에 카메라 장치가 연결됐는지 확인하세요.")
    return found


class PiCam2Cap:
    """Picamera2(libcamera)로 CSI 카메라를 열고 OpenCV VideoCapture처럼 read()를 제공한다."""

    def __init__(self, num=0, width=640, height=480, fps=15):
        from picamera2 import Picamera2       # Raspberry Pi OS: sudo apt install python3-picamera2
        self.cam = Picamera2(num)
        # Picamera2의 "RGB888"은 메모리 순서가 B,G,R이라 OpenCV에 바로 쓸 수 있다
        cfg = self.cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"},
                                                  controls={"FrameRate": float(fps or 30)})
        self.cam.configure(cfg)
        self.cam.start()
        time.sleep(0.5)

    def read(self):
        try:
            return True, self.cam.capture_array()
        except Exception:
            return False, None

    def set(self, *args):
        return False

    def release(self):
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass


class TcpMjpegCap:
    """rpicam-vid --codec mjpeg --listen -o tcp://0.0.0.0:포트 로 보내는 영상을 직접 받는다.

    OpenCV의 FFMPEG 지원 여부와 관계없이 동작하도록, 소켓에서 JPEG 시작(FFD8)·끝(FFD9) 표시로
    한 장씩 잘라 cv.imdecode로 푼다.
    """

    def __init__(self, host, port, timeout=5.0):
        self.host, self.port = host, port
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.buf = b""

    def read(self):
        try:
            while True:
                start = self.buf.find(b"\xff\xd8")
                if start >= 0:
                    end = self.buf.find(b"\xff\xd9", start + 2)
                    if end >= 0:
                        jpg, self.buf = self.buf[start:end + 2], self.buf[end + 2:]
                        f = cv.imdecode(np.frombuffer(jpg, np.uint8), cv.IMREAD_COLOR)
                        if f is not None:
                            return True, f
                        continue
                    self.buf = self.buf[start:]          # 시작 앞의 쓰레기 버림
                elif len(self.buf) > 1:
                    self.buf = self.buf[-1:]
                chunk = self.sock.recv(65536)
                if not chunk:                            # 보내는 쪽이 끊음
                    return False, None
                self.buf += chunk
                if len(self.buf) > 8 * 1024 * 1024:      # 비정상적으로 쌓이면 비움
                    self.buf = b""
        except (socket.timeout, OSError):
            return False, None

    def set(self, *args):
        return False

    def isOpened(self):
        return True

    def release(self):
        try:
            self.sock.close()
        except OSError:
            pass


def _default_gateway():
    """Docker 컨테이너에서 본 호스트 주소(기본 게이트웨이). 모르면 None."""
    try:
        with open("/proc/net/route") as f:
            for line in f.readlines()[1:]:
                parts = line.split()
                if parts[1] == "00000000":
                    g = int(parts[2], 16)
                    return ".".join(str((g >> (8 * i)) & 255) for i in range(4))
    except (OSError, IndexError, ValueError):
        pass
    return None


def open_tcp(url, verbose=True):
    """tcp://호스트:포트 연결. 실패하면 컨테이너의 호스트 주소들(게이트웨이, 172.17.0.1)로도 시도."""
    m = re.match(r"tcp://([^:/]+):(\d+)", url)
    if not m:
        return None
    host, port = m.group(1), int(m.group(2))
    hosts = [host]
    for h in (_default_gateway(), "172.17.0.1"):
        if h and h not in hosts:
            hosts.append(h)
    for h in hosts:
        try:
            cap = _check(TcpMjpegCap(h, port))
            if cap is not None:
                if verbose:
                    print("[camera %s] %s:%d 에 연결됨" % (url, h, port))
                return cap
            reason = "연결은 됐는데 영상이 안 옴 (rpicam-vid에 --codec mjpeg가 있는지 확인)"
        except ConnectionRefusedError:
            reason = "연결 거부: 이 주소에서 기다리는 프로그램이 없음 (rpicam-vid가 안 켜졌거나 주소가 다름)"
        except (socket.timeout, OSError) as e:
            reason = "연결 실패: %s" % (e,)
        if verbose:
            print("[camera %s] %s:%d → %s" % (url, h, port, reason))
    return None


def _has_libcamerasrc():
    """GStreamer libcamerasrc 플러그인이 있는지 (gst-inspect-1.0로 확인, 최대 5초)."""
    import subprocess
    try:
        r = subprocess.run(["gst-inspect-1.0", "libcamerasrc"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _gst_libcamera(width, height, fps):
    return ("libcamerasrc ! video/x-raw,width=%d,height=%d,framerate=%d/1 ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1" % (width, height, int(fps or 30)))


def _check(cap):
    """열린 캡처가 실제로 프레임을 주는지 확인. 아니면 닫고 None."""
    if cap is None:
        return None
    if hasattr(cap, "isOpened") and not cap.isOpened():
        cap.release()
        return None
    for _ in range(20):
        ok, f = cap.read()
        if ok and f is not None:
            return cap
        time.sleep(0.1)
    cap.release()
    return None


def open_source(source, width=640, height=480, fps=15, verbose=True):
    """source(숫자/"csi"/"picam:N"/"tcp://..."/파이프라인)를 열어 read()가 되는 객체를 돌려준다. 실패하면 None."""
    def log(msg):
        if verbose:
            print("[camera %s] %s" % (source, msg))

    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        cap = open_camera(int(source), width, height, verbose=False)
        if cap is not None and fps:
            cap.set(cv.CAP_PROP_FPS, fps)
        log("USB 카메라 " + ("열림" if cap is not None else "실패"))
        return cap

    s = str(source).strip()
    kind, _, num = s.partition(":")
    if kind.lower() in ("csi", "picam") and (num == "" or num.isdigit()):
        n = int(num) if num.isdigit() else 0
        try:
            cap = _check(PiCam2Cap(n, width, height, fps))
            if cap is not None:
                log("Picamera2로 열림")
                return cap
        except Exception as e:  # picamera2 없음, 카메라 없음, 다른 프로그램이 사용 중
            log("Picamera2 실패: %s" % (e,))
        if kind.lower() == "picam":
            return None
        if not _has_libcamerasrc():
            # 없는 플러그인으로 파이프라인을 열면 OpenCV가 한참 멈출 수 있어서 미리 확인한다
            log("GStreamer libcamerasrc 없음 → 호스트에서 rpicam-vid로 보내고 'tcp://...'로 받으세요")
            return None
        cap = _check(cv.VideoCapture(_gst_libcamera(width, height, fps), cv.CAP_GSTREAMER))
        log("GStreamer libcamerasrc " + ("열림" if cap is not None else "실패"))
        return cap

    if s.lower().startswith("tcp://"):
        return open_tcp(s, verbose)

    backend = cv.CAP_GSTREAMER if "!" in s else cv.CAP_FFMPEG
    cap = _check(cv.VideoCapture(s, backend))
    log(("열림" if cap is not None else "실패"))
    return cap


def list_csi_cameras():
    """연결된 CSI 카메라 정보 목록 (Picamera2가 있을 때). 없으면 빈 목록."""
    try:
        from picamera2 import Picamera2
        return Picamera2.global_camera_info()
    except Exception:
        return []


class CameraStream:
    """카메라 하나를 백그라운드 스레드로 계속 읽고, 가장 최근 프레임만 들고 있는다."""

    def __init__(self, index, width=640, height=480, fps=15, name=None, cap=None):
        """index: 카메라 지정 (숫자, "csi", "picam:0", "tcp://..." 등. 파일 맨 위 설명 참고)."""
        self.index, self.name = index, name or "cam%s" % (index,)
        self.cap = cap if cap is not None else open_source(index, width, height, fps, verbose=True)
        if self.cap is None:
            if isinstance(index, int) or str(index).isdigit():
                hint = "번호 확인, 카메라를 쓰는 다른 노트북 종료"
            elif str(index).lower().startswith("tcp://"):
                hint = ("위에 주소별 실패 이유가 있어요. 호스트 터미널에서 rpicam-vid ... --listen -o tcp://0.0.0.0:포트 가 "
                        "켜져서 기다리고 있는지, 포트 번호가 같은지 확인하세요")
            else:
                hint = ("CSI 카메라라면: 리본 케이블 방향·연결 확인, 다른 프로그램(rpicam-*)이 쓰고 있지 않은지 확인. "
                        "Docker 안에서 Picamera2가 없으면 호스트에서 rpicam-vid로 영상을 보내고 'tcp://...'로 받으세요")
            raise RuntimeError("%s(%s) 카메라를 열지 못했어요. %s." % (self.name, index, hint))
        self.frame = None
        self.frame_id = 0           # 새 프레임이 들어올 때마다 1씩 증가
        self.fps = 0.0
        self.fail = 0
        self._lock = threading.Lock()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        t_last = time.time()
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self.fail += 1
                time.sleep(0.05)
                continue
            now = time.time()
            dt, t_last = now - t_last, now
            with self._lock:
                self.frame = frame
                self.frame_id += 1
                self.fail = 0
                if dt > 0:
                    self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt

    def read(self):
        """(ok, 가장 최근 프레임 복사본). 아직 프레임이 없으면 (False, None)."""
        with self._lock:
            if self.frame is None:
                return False, None
            return True, self.frame.copy()

    def stop(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        self.cap.release()

    release = stop


def _norm(src):
    return int(src) if isinstance(src, int) or (isinstance(src, str) and src.isdigit()) else str(src)


def save_camera_config(wrist, top, path=CAMERA_FILE):
    """손목·탑뷰 카메라 지정값 저장 (숫자 또는 "csi", "tcp://..." 같은 문자열)."""
    data = {"wrist": _norm(wrist), "top": _norm(top)}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return data


def load_camera_config(path=CAMERA_FILE):
    """{"wrist": 지정값, "top": 지정값}. 파일이 없으면 빈 dict."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def side_by_side(frames, labels, height=360):
    """여러 프레임을 같은 높이로 맞춰 가로로 붙이고 왼쪽 위에 이름을 쓴다. 없는 프레임은 검은 화면."""
    import numpy as np
    tiles = []
    for f, label in zip(frames, labels):
        if f is None:
            tile = np.zeros((height, height * 4 // 3, 3), np.uint8)
        else:
            h, w = f.shape[:2]
            tile = cv.resize(f, (int(w * height / h), height))
        cv.putText(tile, label, (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv.putText(tile, label, (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(tile)
    return np.hstack(tiles)


def draw_detections(img, dets, color=(0, 255, 0)):
    """검출 상자와 "클래스 점수"를 그린다 (img를 직접 고친다)."""
    for d in dets:
        x, y, w, h = d["box"]
        cv.rectangle(img, (x, y), (x + w, y + h), color, 2)
        label = "%s %.2f" % (d.get("cls", "obj"), d.get("score", 1.0))
        cv.putText(img, label, (x, max(15, y - 5)), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv.putText(img, label, (x, max(15, y - 5)), cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def summarize(dets):
    """검출 목록을 "vinyl 2개 (최고 0.85)" 같은 글로 요약."""
    if not dets:
        return "없음"
    by = {}
    for d in dets:
        by.setdefault(d.get("cls", "obj"), []).append(d.get("score", 1.0))
    return ", ".join("%s %d개 (최고 %.2f)" % (k, len(v), max(v)) for k, v in sorted(by.items()))
