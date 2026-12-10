"""카메라 2대(손목 카메라 + 탑뷰 카메라)를 동시에 켜는 도구.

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
import threading
import time

import cv2 as cv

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


class CameraStream:
    """카메라 하나를 백그라운드 스레드로 계속 읽고, 가장 최근 프레임만 들고 있는다."""

    def __init__(self, index, width=640, height=480, fps=15, name=None, cap=None):
        self.index, self.name = index, name or "cam%d" % index
        self.cap = cap if cap is not None else open_camera(index, width, height, verbose=False)
        if self.cap is None:
            raise RuntimeError(
                "%s(%d번) 카메라를 열지 못했어요. 번호 확인, 다른 노트북 종료, "
                "두 카메라를 서로 다른 USB 포트(가능하면 파란 USB 3.0 포트)에 꽂아 보세요." % (self.name, index))
        if fps and cap is None:
            self.cap.set(cv.CAP_PROP_FPS, fps)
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


def save_camera_config(wrist, top, path=CAMERA_FILE):
    data = {"wrist": int(wrist), "top": int(top)}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return data


def load_camera_config(path=CAMERA_FILE):
    """{"wrist": 번호, "top": 번호}. 파일이 없으면 빈 dict."""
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
