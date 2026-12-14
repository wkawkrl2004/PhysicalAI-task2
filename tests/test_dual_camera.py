"""dual_camera.py 테스트 (실제 카메라 없이 가짜 카메라로)."""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
import dual_camera  # noqa: E402


class FakeCap:
    def __init__(self, value):
        self.value, self.n, self.released = value, 0, False

    def read(self):
        time.sleep(0.01)
        self.n += 1
        return True, np.full((480, 640, 3), self.value, np.uint8)

    def set(self, *a):
        return True

    def release(self):
        self.released = True


def test_stream_latest_frame():
    cap = FakeCap(50)
    s = dual_camera.CameraStream(0, cap=cap, name="wrist")
    time.sleep(0.2)
    ok, f = s.read()
    assert ok and f.shape == (480, 640, 3) and f[0, 0, 0] == 50
    assert s.frame_id > 5 and s.fps > 0
    s.stop()
    assert cap.released


def test_two_streams_independent():
    a = dual_camera.CameraStream(0, cap=FakeCap(10))
    b = dual_camera.CameraStream(2, cap=FakeCap(200))
    time.sleep(0.15)
    assert a.read()[1][0, 0, 0] == 10 and b.read()[1][0, 0, 0] == 200
    a.stop(); b.stop()


def test_open_failure_message():
    orig = dual_camera.open_camera
    dual_camera.open_camera = lambda *a, **k: None
    try:
        dual_camera.CameraStream(5, name="top")
        assert False
    except RuntimeError as e:
        assert "top" in str(e) and "5" in str(e)
    finally:
        dual_camera.open_camera = orig


def test_list_cameras_filters_non_cameras():
    orig_dev, orig_open = dual_camera._video_devices, dual_camera.open_camera
    dual_camera._video_devices = lambda: [(0, "USB 2.0 Camera"), (1, "USB 2.0 Camera"),
                                          (2, "HD Webcam"), (19, "pispbe"), (30, "rpivid")]
    dual_camera.open_camera = lambda i, *a, **k: FakeCap(0) if i in (0, 2, 19) else None
    try:
        assert dual_camera.list_cameras(verbose=False) == [(0, "USB 2.0 Camera"), (2, "HD Webcam")]
    finally:
        dual_camera._video_devices, dual_camera.open_camera = orig_dev, orig_open


def test_camera_config_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cameras.json")
        assert dual_camera.load_camera_config(p) == {}
        dual_camera.save_camera_config(0, 2, p)
        assert dual_camera.load_camera_config(p) == {"wrist": 0, "top": 2}


def test_side_by_side():
    out = dual_camera.side_by_side([np.zeros((480, 640, 3), np.uint8), None], ["a", "b"], height=240)
    assert out.shape == (240, 640, 3)


def test_tcp_mjpeg_stream():
    import socket, threading
    import cv2 as cv
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0)); srv.listen(1); port = srv.getsockname()[1]

    def serve():
        c, _ = srv.accept()
        try:
            for i in range(60):
                data = cv.imencode(".jpg", np.full((48, 64, 3), 100, np.uint8))[1].tobytes()
                for k in range(0, len(data), 333):          # 잘게 나눠 보내도 한 장씩 잘라야 함
                    c.sendall(data[k:k + 333])
                time.sleep(0.01)
        except OSError:
            pass
        c.close()
    threading.Thread(target=serve, daemon=True).start()
    s = dual_camera.CameraStream("tcp://127.0.0.1:%d" % port, name="top")
    time.sleep(0.3)
    ok, f = s.read()
    assert ok and f.shape == (48, 64, 3) and abs(int(f[0, 0, 0]) - 100) < 5
    s.stop(); srv.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
