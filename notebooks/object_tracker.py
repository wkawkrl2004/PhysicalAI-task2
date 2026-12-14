"""손목 카메라로 물체를 추적하는 코드 (클래스 구분 없음).

동작 방식
---------
1. 검출: 책상 색을 학습해 두고, 책상 색이 아닌 덩어리를 "물체"로 본다. 학습 모델이 필요 없다.
   (선택) COCO로 사전학습된 YOLO를 클래스 구분 없이 쓸 수도 있다.
2. 목표 고정: 처음에는 가장 큰 물체를 고른다. 이후 프레임에서는 직전 위치와 가장 가까운 물체를
   같은 목표로 본다.
3. 제어: 목표 중심이 화면 가운데에 오도록 PID로 J1(좌우, 팬)과 J4(손목, 틸트)만 움직인다.
   J2, J3는 관찰 자세에 고정한다. Yahboom 얼굴 추적 예제와 같은 원리다.

Arm_Lib이 없는 PC에서도 실행된다. 이때는 팔을 움직이지 않고 검출·추적·제어값 계산만 한다.
Python 3.8 이상에서 동작하도록 작성했다.
"""
import time

import cv2 as cv
import numpy as np

# ---------------------------------------------------------------------------
# 설정값: 실제 장비에서 확인하고 조정할 것
# ---------------------------------------------------------------------------
CONFIG = {
    # 카메라
    "cam_index": 0,            # ls /dev/video* 로 손목 카메라 번호 확인
    "width": 640,
    "height": 480,

    # 관찰 자세 [J1..J6]: 카메라가 바닥(책상)의 작업 영역을 내려다보는 자세.
    # 기본값은 Yahboom 쓰레기 분리수거 예제의 시작 자세. 노트북의 "관찰 자세 맞추기"로 조정·저장할 것
    "obs_pose": [90, 135, 0, 0, 90, 30],
    "pan_joint": 1,            # 좌우를 맡는 관절
    "tilt_joint": 4,           # 위아래를 맡는 관절
    "pan_sign": -1,            # 물체가 화면 오른쪽일 때 J1이 반대로 돌면 부호를 바꿀 것
    "tilt_sign": 1,            # 물체가 화면 아래쪽일 때 J4가 반대로 움직이면 부호를 바꿀 것
    # 추적 중 J1·J4가 움직일 수 있는 범위. 작업 영역 바닥만 보이도록 노트북에서 측정해 저장할 것
    # (J1: 왼쪽 끝~오른쪽 끝, J4: 가장 가까운 바닥~가장 먼 바닥)
    "joint_limits": {1: (0, 180), 4: (0, 180)},

    # PID (출력 단위: 도/프레임)
    "kp": 0.02,
    "ki": 0.0,
    "kd": 0.005,
    "max_step": 3.0,           # 한 프레임에 움직일 최대 각도
    "deadband": 8,             # 이 픽셀 이내 오차는 무시
    "servo_time_ms": 80,       # 서보 이동 시간

    # 검출
    "detector": "contrast",    # "contrast"(색·밝기 차이, 기본), "onnx"(학습한 모델), "table", "yolo"
    "chroma_thr": 14,          # [contrast] 책상과 색 차이가 이보다 크면 물체 (Lab a·b 거리)
    "bright_thr": 30,          # [contrast] 주변 책상보다 이만큼 밝으면 물체 (흰 부분)
    "dark_thr": 60,            # [contrast] 주변 책상보다 이만큼 어두우면 물체 (그림자와 구분하려고 크게)
    "merge_px": 15,            # [contrast] 이 거리 안의 조각은 한 물체로 합침
    "line_px": 9,              # [contrast] 밝기로만 잡힌 것 중 이보다 가는 선(책상 이음매 등)은 무시
    "paper_tol": 12,           # [contrast] 색종이 색과 이 거리 안이면 제외
    "min_area": 800,           # 이보다 작은 덩어리는 잡음으로 보고 무시 (px²)
    "max_area_ratio": 0.5,     # 화면의 50%보다 큰 덩어리는 무시
    "bp_threshold": 40,        # 책상 색 일치도가 이 값보다 낮으면 물체 (0~255)
    "ignore_rect": None,       # (x, y, w, h) 그리퍼가 보이는 영역 등 검출에서 뺄 영역
    "ignore_top_px": 0,        # 화면 위쪽 이 픽셀까지는 검출 제외 (작업 영역 밖 먼 바닥·벽이 보일 때)
    "color_roi_size": 100,     # [색종이 색 추가] 때 학습하는 화면 가운데 상자 크기 (px)
    "yolo_weights": "yolo11n.pt",   # [yolo] ultralytics로 불러올 모델 (.pt 또는 _ncnn_model 폴더)
    "onnx_path": "best.onnx",       # [onnx] 학습한 모델 파일 (노트북과 같은 폴더 기준)
    "yolo_conf": 0.4,               # [onnx/yolo] 이 점수 이상만 물체로 봄
    "yolo_iou": 0.5,                # [onnx] 겹친 상자 정리(NMS) 기준
    "yolo_contain": 0.7,            # [onnx] 작은 상자가 이 비율 이상 큰 상자 안에 들어 있으면 같은 물체로 보고 하나로 합침 (None이면 끔)
    "yolo_max_det": None,           # [onnx] 점수 높은 순으로 최대 몇 개만 남길지 (None이면 전부)
    "yolo_classes": None,           # [onnx] 추적할 클래스 이름 목록 (예: ["vinyl"]). None이면 전부
    "yolo_imgsz": None,             # [onnx] 입력 크기. None이면 모델 정보에서 읽음
    "yolo_names": None,             # [onnx] 클래스 이름. None이면 모델 정보에서 읽음

    # 목표 고정
    "max_jump": 150,           # 프레임 사이 목표가 이보다 멀리 뛰면 다른 물체로 봄 (px)
    "lost_max": 10,            # 이 프레임 수만큼 연속으로 놓치면 목표 해제
    "smooth": 0.5,             # 중심 좌표 지수평활 계수 (1이면 평활 없음)
    "switch_margin": 0.2,      # [학습 모델] 고정한 목표보다 점수가 이만큼 높은 물체가 보이면
    "switch_frames": 5,        #   이 프레임 수만큼 연속일 때 그쪽으로 목표를 바꿈
    "min_track_score": 0.3,    # [학습 모델] 목표의 평균 점수가 이보다 낮아지면 놓고 다시 고름
    "center_frames": 5,        # 연속으로 이 프레임 수만큼 가운데면 "정렬 완료"
}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# 검출기
# ---------------------------------------------------------------------------
class TableColorDetector:
    """책상 색이 아닌 영역을 물체로 검출한다.

    책상 색(H, S) 히스토그램을 학습한 뒤 역투영(back projection)해서,
    책상 색과 잘 맞지 않는 픽셀 덩어리를 물체로 본다.
    팔이 움직여 시야가 바뀌어도 책상 색은 같으므로 계속 쓸 수 있다.

    색종이(분리수거 위치)처럼 물체가 아닌 색도 "배경 색"으로 추가해서 무시할 수 있다 (add=True).

    주의: 흰 책상 위의 흰 물체(A4, 요플레 용기)는 구분이 안 된다.
    책상에 색이 진한 천이나 매트를 깔 것.
    배경 색으로 추가한 색종이와 같은 색인 물체 부분도 함께 무시된다.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.hists = []        # [0] 책상 색, [1:] 색종이 등 추가 배경 색

    @property
    def calibrated(self):
        return bool(self.hists)

    @property
    def n_extra(self):
        """책상 외에 추가한 배경 색 개수."""
        return max(0, len(self.hists) - 1)

    def calibrate(self, frame, roi=None, add=False):
        """책상 색 학습. 가능하면 빈 책상이 보일 때 호출한다.

        물체가 조금 보여도 책상이 화면 대부분이면 동작한다 (드문 색은 히스토그램 값이 낮다).
        roi=(x, y, w, h)를 주면 그 영역만 학습한다.
        add=False: 책상 색을 새로 학습한다 (이전에 추가한 배경 색은 지움).
        add=True : 지금 색을 배경 색으로 추가한다 (색종이 등). roi로 색종이 부분만 주는 것이 좋다.
        """
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        if roi is not None:
            x, y, w, h = roi
            hsv = hsv[y:y + h, x:x + w]
        hist = cv.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv.normalize(hist, hist, 0, 255, cv.NORM_MINMAX)
        if add and self.hists:
            self.hists.append(hist)
        else:
            self.hists = [hist]

    def mask(self, frame):
        if not self.hists:
            self.calibrate(frame)
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        # 책상·색종이 중 어느 하나라도 잘 맞으면 배경으로 본다
        bp = None
        for h in self.hists:
            b = cv.calcBackProject([hsv], [0, 1], h, [0, 180, 0, 256], 1)
            bp = b if bp is None else cv.max(bp, b)
        bp = cv.GaussianBlur(bp, (7, 7), 0)
        m = (bp < self.cfg["bp_threshold"]).astype(np.uint8) * 255
        k = np.ones((5, 5), np.uint8)
        m = cv.morphologyEx(m, cv.MORPH_OPEN, k, iterations=2)
        m = cv.morphologyEx(m, cv.MORPH_CLOSE, k, iterations=2)
        return _apply_ignore(m, self.cfg)

    def detect(self, frame):
        return mask_to_detections(self.mask(frame), self.cfg)


def mask_to_detections(m, cfg):
    """물체 마스크(흰색=물체)에서 덩어리를 찾아 검출 목록으로 바꾼다."""
    contours, _ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    H, W = m.shape[:2]
    max_area = cfg["max_area_ratio"] * H * W
    dets = []
    for c in contours:
        area = cv.contourArea(c)
        if not (cfg["min_area"] <= area <= max_area):
            continue
        x, y, w, h = cv.boundingRect(c)
        thin, long_ = min(w, h), max(w, h)
        if thin <= 2 * int(cfg.get("line_px", 9)) and long_ >= 5 * thin:
            continue                      # 가늘고 긴 선 모양 (책상 이음매, 테두리) 제외
        mm = cv.moments(c)
        cx, cy = mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]
        dets.append({"box": (x, y, w, h), "center": (cx, cy), "area": area, "score": 1.0})
    return dets


def _apply_ignore(m, cfg):
    r = cfg.get("ignore_rect")
    if r is not None:
        x, y, w, h = r
        m[y:y + h, x:x + w] = 0
    top = int(cfg.get("ignore_top_px") or 0)
    if top > 0:
        m[:top, :] = 0
    return m


class LabContrastDetector:
    """책상과 "색이 다르거나 더 밝은/어두운" 영역을 물체로 검출한다 (기본 검출기).

    - 색(채도) 차이: Lab 색공간의 a, b(색 성분)가 책상과 다른 픽셀. 그림자는 색은 그대로이고
      밝기만 바뀌므로 물체로 잡히지 않는다.
    - 밝기 차이: 주변 책상보다 확실히 밝거나 어두운 픽셀 (회색 책상 위 흰 부분, 검은 부분).
      조명 얼룩에 강하도록 "주변 밝기"를 크게 흐린 영상으로 추정해 비교한다.
    - 책상 색은 기본적으로 매 프레임 자동 추정(화면의 중앙값)이라 학습하지 않아도 된다.
      물체가 화면 절반 이상을 덮으면 [책상 색 학습]으로 고정할 것.
    - 색종이 색을 추가하면 그 색과 비슷한 픽셀은 제외한다.

    한계: 화면을 크게 덮는 흰 물체(가까이서 본 A4 등)는 밝기 기준이 흐려져 일부만 잡힐 수 있다.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.table_ab = None     # None이면 매 프레임 자동 추정
        self.papers = []         # [(a, b, 허용 거리)]

    calibrated = True

    @property
    def n_extra(self):
        return len(self.papers)

    def calibrate(self, frame, roi=None, add=False):
        lab = cv.cvtColor(frame, cv.COLOR_BGR2LAB)
        if roi is not None:
            x, y, w, h = roi
            lab = lab[y:y + h, x:x + w]
        a = lab[:, :, 1].astype(np.float32)
        b = lab[:, :, 2].astype(np.float32)
        ma, mb = float(np.median(a)), float(np.median(b))
        if add:
            spread = float(np.median(np.hypot(a - ma, b - mb)))
            self.papers.append((ma, mb, max(self.cfg["paper_tol"], 3.0 * spread)))
        else:
            self.table_ab = (ma, mb)
            self.papers = []

    def mask(self, frame):
        cfg = self.cfg
        lab = cv.cvtColor(frame, cv.COLOR_BGR2LAB)
        L = lab[:, :, 0]
        a = lab[:, :, 1].astype(np.float32)
        b = lab[:, :, 2].astype(np.float32)
        if self.table_ab is None:
            ta, tb = float(np.median(a[::4, ::4])), float(np.median(b[::4, ::4]))
        else:
            ta, tb = self.table_ab
        chroma = cv.magnitude(a - ta, b - tb)
        m = chroma > cfg["chroma_thr"]

        # 주변 밝기 추정: 작게 줄인 뒤 큰 중앙값 필터 → 물체보다 넓은 범위의 책상 밝기
        H, W = L.shape
        small = cv.resize(L, (80, 60), interpolation=cv.INTER_AREA)
        bg = cv.resize(cv.medianBlur(small, 31), (W, H), interpolation=cv.INTER_LINEAR)
        dL = L.astype(np.int16) - bg.astype(np.int16)
        # 밝기로만 잡힌 영역은 가는 선(책상 이음매, 홈의 테두리, 반사선)을 지우고 더한다.
        # 색이 있는 물체 부분은 그대로 두므로, 가는 물체 조각이 사라지지 않는다.
        lum = ((dL > cfg["bright_thr"]) | (dL < -cfg["dark_thr"])).astype(np.uint8)
        lp = int(cfg.get("line_px", 9))
        if lp > 1:
            lum = cv.morphologyEx(lum, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (lp, lp)))
        m |= lum.astype(bool)

        for pa, pb, tol in self.papers:          # 색종이 색 제외
            m &= cv.magnitude(a - pa, b - pb) > tol

        m = m.astype(np.uint8) * 255
        m = cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (cfg["merge_px"], cfg["merge_px"]))
        m = cv.morphologyEx(m, cv.MORPH_CLOSE, k, iterations=1)   # 한 물체의 조각들을 합침
        return _apply_ignore(m, cfg)

    def detect(self, frame):
        return mask_to_detections(self.mask(frame), self.cfg)


class YoloAgnosticDetector:
    """COCO 사전학습 YOLO를 클래스 구분 없이 사용한다 (ultralytics 필요).

    COCO에는 종이팩·비닐 같은 클래스가 없어서 놓치는 물체가 있을 수 있다.
    """

    def __init__(self, cfg):
        from ultralytics import YOLO  # 필요할 때만 불러온다
        self.cfg = cfg
        self.model = YOLO(cfg["yolo_weights"])

    calibrated = True
    n_extra = 0

    def calibrate(self, frame, roi=None, add=False):
        pass

    def detect(self, frame):
        r = self.model.predict(frame, conf=self.cfg["yolo_conf"], agnostic_nms=True, verbose=False)[0]
        dets = []
        for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            w, h = x2 - x1, y2 - y1
            dets.append({"box": (int(x1), int(y1), int(w), int(h)),
                         "center": (x1 + w / 2, y1 + h / 2), "area": w * h, "score": s})
        return dets


def _onnx_meta_without_ort(path):
    """onnxruntime 없이 ONNX 파일 안의 Ultralytics 메타데이터(names, imgsz)를 읽는다."""
    import ast
    import re
    data = open(path, "rb").read()
    names, imgsz = {}, None
    m = re.search(rb"\x0a\x05names\x12[\x00-\xff]{1,2}?(\{[^{}]*\})", data)
    if m:
        try:
            names = {int(k): v for k, v in ast.literal_eval(m.group(1).decode("utf-8")).items()}
        except Exception:
            names = {}
    m = re.search(rb"\x0a\x05imgsz\x12[\x00-\xff]{1,2}?(\[[^\]]*\])", data)
    if m:
        try:
            imgsz = int(ast.literal_eval(m.group(1).decode("utf-8"))[0])
        except Exception:
            imgsz = None
    return names, imgsz


class OnnxYoloDetector:
    """학습한 YOLO 모델(ONNX)로 검출한다. ultralytics·PyTorch 없이 동작한다.

    - onnxruntime이 있으면 그것을, 없으면 OpenCV DNN을 쓴다 (pip install onnxruntime 권장).
    - 클래스 이름과 입력 크기는 모델 파일 안의 정보에서 읽는다.
    - cfg["yolo_classes"]에 이름 목록을 주면 그 클래스만 검출한다 (예: ["vinyl"]). None이면 전부.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        path = cfg["onnx_path"]
        self.names, self.imgsz = {}, 416
        try:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self.input_name = self.sess.get_inputs()[0].name
            meta = self.sess.get_modelmeta().custom_metadata_map
            self.backend = "onnxruntime"
            if "names" in meta:
                import ast
                self.names = {int(k): v for k, v in ast.literal_eval(meta["names"]).items()}
            if "imgsz" in meta:
                import ast
                self.imgsz = int(ast.literal_eval(meta["imgsz"])[0])
        except ImportError:
            self.sess = None
            self.net = cv.dnn.readNetFromONNX(path)
            self.backend = "opencv-dnn"
            self.names, imgsz = _onnx_meta_without_ort(path)
            self.imgsz = imgsz or self.imgsz
        self.imgsz = int(cfg.get("yolo_imgsz") or self.imgsz)
        if cfg.get("yolo_names"):
            self.names = dict(enumerate(cfg["yolo_names"]))
        want = cfg.get("yolo_classes")
        self.keep = None if not want else {i for i, n in self.names.items() if n in want}
        print("[OnnxYolo] %s, 입력 %d, 클래스 %s%s" % (
            self.backend, self.imgsz, self.names,
            "" if self.keep is None else ", 추적 대상 %s" % sorted(self.names[i] for i in self.keep)))

    calibrated = True
    n_extra = 0

    def calibrate(self, frame, roi=None, add=False):
        pass

    def _letterbox(self, frame):
        H, W = frame.shape[:2]
        r = min(self.imgsz / float(H), self.imgsz / float(W))
        nh, nw = int(round(H * r)), int(round(W * r))
        top, left = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv.resize(frame, (nw, nh), interpolation=cv.INTER_LINEAR)
        return canvas, r, left, top

    def detect(self, frame):
        cfg = self.cfg
        img, r, dx, dy = self._letterbox(frame)
        blob = cv.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)          # (1, 3, S, S) RGB 0~1
        if self.sess is not None:
            out = self.sess.run(None, {self.input_name: blob})[0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()
        pred = out[0].T                                                   # (N, 4 + 클래스 수)
        scores_all = pred[:, 4:]
        cls = scores_all.argmax(1)
        score = scores_all[np.arange(len(cls)), cls]
        ok = score >= cfg["yolo_conf"]
        if self.keep is not None:
            ok &= np.isin(cls, list(self.keep))
        pred, cls, score = pred[ok], cls[ok], score[ok]
        if len(pred) == 0:
            return []
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = (cx - w / 2 - dx) / r
        y1 = (cy - h / 2 - dy) / r
        bw, bh = w / r, h / r
        boxes = np.stack([x1, y1, bw, bh], 1)
        idx = cv.dnn.NMSBoxes(boxes.tolist(), score.tolist(), cfg["yolo_conf"], cfg.get("yolo_iou", 0.5))
        H, W = frame.shape[:2]
        dets = []
        for i in np.array(idx).reshape(-1):
            x, y, bw_, bh_ = boxes[i]
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1_, y1_ = min(W, int(x + bw_)), min(H, int(y + bh_))
            if x1_ <= x0 or y1_ <= y0:
                continue
            dets.append({"box": (x0, y0, x1_ - x0, y1_ - y0),
                         "center": ((x0 + x1_) / 2.0, (y0 + y1_) / 2.0),
                         "area": float((x1_ - x0) * (y1_ - y0)), "score": float(score[i]),
                         "cls": self.names.get(int(cls[i]), str(int(cls[i])))})
        return _suppress_contained(dets, cfg.get("yolo_contain"), cfg.get("yolo_max_det"))


def _suppress_contained(dets, contain=0.7, max_det=None):
    """한 물체에 상자가 여러 개 나올 때 정리한다.

    점수 높은 상자부터 보면서, 이미 남긴 상자와 겹친 넓이가 작은 쪽 넓이의 contain 이상인
    (= 한쪽이 대부분 다른 쪽 안에 들어 있는) 같은 클래스 상자는 하나로 합친다.
    합친 상자는 두 상자를 모두 덮는 크기, 점수는 높은 쪽. NMS(IoU)는 크기가 많이 다른 상자를 못 지운다.
    """
    dets = sorted(dets, key=lambda d: -d.get("score", 1.0))
    keep = []
    for d in dets:
        x, y, w, h = d["box"]
        dup = False
        if contain:
            for k in keep:
                if k.get("cls") != d.get("cls"):
                    continue
                kx, ky, kw, kh = k["box"]
                iw = max(0, min(x + w, kx + kw) - max(x, kx))
                ih = max(0, min(y + h, ky + kh) - max(y, ky))
                if iw * ih >= contain * min(w * h, kw * kh):
                    x0, y0 = min(x, kx), min(y, ky)
                    x1, y1 = max(x + w, kx + kw), max(y + h, ky + kh)
                    k["box"] = (x0, y0, x1 - x0, y1 - y0)
                    k["center"] = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
                    k["area"] = float((x1 - x0) * (y1 - y0))
                    dup = True
                    break
        if not dup:
            keep.append(d)
        if max_det and len(keep) >= max_det:
            break
    return keep


def make_detector(cfg):
    if cfg["detector"] == "onnx":
        return OnnxYoloDetector(cfg)
    if cfg["detector"] == "yolo":
        return YoloAgnosticDetector(cfg)
    if cfg["detector"] == "table":
        return TableColorDetector(cfg)
    return LabContrastDetector(cfg)


# ---------------------------------------------------------------------------
# 목표 고정 (단일 물체 추적)
# ---------------------------------------------------------------------------
class TargetTracker:
    """목표 하나를 고정하고 프레임마다 같은 물체를 따라간다.

    목표 고르기
    - 학습 모델 검출(상자에 클래스·점수가 있음): **점수가 가장 높은** 물체를 고른다.
    - 색·밝기 검출(점수 없음): 가장 큰 물체를 고른다.

    목표 바꾸기 (학습 모델일 때만)
    - 고정한 목표보다 점수가 switch_margin 이상 높은 물체가 switch_frames 프레임 연속 보이면 그쪽으로 바꾼다.
      (예: 우유곽을 비닐로 잘못 본 낮은 점수 상자에 먼저 고정됐어도, 진짜 비닐이 보이면 넘어간다)
    - 고정한 목표의 평균 점수가 min_track_score 아래로 떨어지면 놓고 다시 고른다.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.center = None   # 평활된 중심 (x, y)
        self.box = None
        self.cls = None
        self.score = 0.0     # 목표 점수의 지수평균
        self.lost = 0
        self.better = 0      # 더 나은 후보가 연속으로 보인 프레임 수
        self.visible = False

    @property
    def locked(self):
        return self.center is not None

    @staticmethod
    def _scored(dets):
        return any("cls" in d for d in dets)

    def _pick(self, dets):
        if self._scored(dets):
            return max(dets, key=lambda d: (d["score"], d["area"]))
        return max(dets, key=lambda d: d["area"])

    def _lock(self, d):
        self.center, self.box, self.cls = d["center"], d["box"], d.get("cls")
        self.score = float(d.get("score", 1.0))
        self.lost, self.better, self.visible = 0, 0, True

    def update(self, dets):
        """검출 목록을 받아 목표 상태를 갱신한다. 목표가 이번 프레임에 보이면 True."""
        cfg = self.cfg
        if not self.locked:
            if not dets:
                self.visible = False
                return False
            self._lock(self._pick(dets))
            return True

        best, best_d = None, None
        for d in dets:
            dist = np.hypot(d["center"][0] - self.center[0], d["center"][1] - self.center[1])
            if best_d is None or dist < best_d:
                best, best_d = d, dist

        matched = best if (best is not None and best_d <= cfg["max_jump"]) else None
        scored = self._scored(dets)

        # 더 확실한 다른 물체가 계속 보이면 목표를 바꾼다 (학습 모델일 때만)
        if scored:
            others = [d for d in dets if d is not matched]
            cand = max(others, key=lambda d: d["score"]) if others else None
            if cand is not None and cand["score"] >= self.score + cfg.get("switch_margin", 0.2):
                self.better += 1
                if self.better >= cfg.get("switch_frames", 5):
                    self._lock(cand)
                    return True
            else:
                self.better = 0

        if matched is not None:
            a = cfg["smooth"]
            self.center = (a * matched["center"][0] + (1 - a) * self.center[0],
                           a * matched["center"][1] + (1 - a) * self.center[1])
            self.box, self.lost, self.visible = matched["box"], 0, True
            if "cls" in matched:
                self.cls = matched["cls"]
                self.score = 0.7 * self.score + 0.3 * float(matched["score"])
                if self.score < cfg.get("min_track_score", 0.3):     # 점수가 계속 낮으면 놓고 다시 고르기
                    self.reset()
                    return False
            return True

        self.lost += 1
        self.visible = False
        if self.lost > cfg["lost_max"]:
            self.reset()
        return False


# ---------------------------------------------------------------------------
# PID
# ---------------------------------------------------------------------------
class PID:
    def __init__(self, kp, ki, kd, i_limit=50.0):
        self.kp, self.ki, self.kd, self.i_limit = kp, ki, kd, i_limit
        self.reset()

    def reset(self):
        self.i = 0.0
        self.prev = None

    def __call__(self, e):
        self.i += e
        if self.ki > 0:  # 적분 기여분이 i_limit(도)를 넘지 않도록 제한
            lim = self.i_limit / self.ki
            self.i = clamp(self.i, -lim, lim)
        d = 0.0 if self.prev is None else e - self.prev
        self.prev = e
        return self.kp * e + self.ki * self.i + self.kd * d


# ---------------------------------------------------------------------------
# 팔 입출력 (Arm_Lib이 없으면 움직이지 않는 가상 팔)
# ---------------------------------------------------------------------------
class ArmIO:
    def __init__(self):
        try:
            import Arm_Lib
            self.arm = Arm_Lib.Arm_Device()
        except Exception as e:  # Arm_Lib 없음 (PC 테스트 등)
            print("[ArmIO] Arm_Lib을 쓸 수 없어 가상 팔로 실행합니다:", e)
            self.arm = None

    @property
    def dry_run(self):
        return self.arm is None

    def write6(self, joints, t_ms):
        if self.arm is not None:
            self.arm.Arm_serial_servo_write6_array([int(j) for j in joints], int(t_ms))

    def write(self, joint_id, angle, t_ms):
        if self.arm is not None:
            self.arm.Arm_serial_servo_write(joint_id, int(round(angle)), int(t_ms))


# ---------------------------------------------------------------------------
# 전체 추적 컨트롤러
# ---------------------------------------------------------------------------
class ObjectTracking:
    """검출 → 목표 고정 → PID 팬·틸트 제어를 한 프레임씩 수행한다."""

    def __init__(self, cfg=None, arm=None):
        self.cfg = dict(CONFIG)
        if cfg:
            self.cfg.update(cfg)
        self.arm = arm if arm is not None else ArmIO()
        self.detector = make_detector(self.cfg)
        self.tracker = TargetTracker(self.cfg)
        self.pid_pan = PID(self.cfg["kp"], self.cfg["ki"], self.cfg["kd"])
        self.pid_tilt = PID(self.cfg["kp"], self.cfg["ki"], self.cfg["kd"])
        self.joints = [float(j) for j in self.cfg["obs_pose"]]
        self._written = {}        # 서보에 마지막으로 보낸 정수 각도
        self.enabled = False      # True일 때만 팔을 움직인다
        self.centered_count = 0
        self._t_last = time.time()
        self.fps = 0.0

    # --- 조작 ---
    def go_observe(self, wait=True):
        """관찰 자세로 이동."""
        self.joints = [float(j) for j in self.cfg["obs_pose"]]
        self._written = {}
        self.arm.write6(self.joints, 1000)
        self.reset_target()
        if wait and not self.arm.dry_run:
            time.sleep(1.2)

    def reset_target(self):
        self.tracker.reset()
        self.pid_pan.reset()
        self.pid_tilt.reset()
        self.centered_count = 0

    def calibrate_table(self, frame, roi=None):
        """책상 색을 새로 학습한다 (추가했던 색종이 색은 지워짐)."""
        self.detector.calibrate(frame, roi)

    def add_background_color(self, frame, roi=None):
        """색종이처럼 물체가 아닌 색을 배경으로 추가한다. roi 기본값: 화면 가운데 상자."""
        if roi is None:
            roi = self.center_roi(frame)
        self.detector.calibrate(frame, roi, add=True)

    def center_roi(self, frame):
        H, W = frame.shape[:2]
        s = int(self.cfg.get("color_roi_size", 100))
        return (W // 2 - s // 2, H // 2 - s // 2, s, s)

    @property
    def aligned(self):
        """목표가 화면 가운데에 연속으로 머물렀는지."""
        return self.centered_count >= self.cfg["center_frames"]

    # --- 한 프레임 처리 ---
    def step(self, frame):
        """프레임을 처리하고 (결과 그림, 상태 dict)를 돌려준다."""
        cfg = self.cfg
        H, W = frame.shape[:2]
        dets = self.detector.detect(frame)
        top = cfg.get("ignore_top_px") or 0
        dets = [d for d in dets if d["center"][1] >= top]   # 작업 영역 밖(화면 위쪽) 제외
        seen = self.tracker.update(dets)

        ex = ey = None
        if seen:
            cx, cy = self.tracker.center
            ex, ey = cx - W / 2.0, cy - H / 2.0
            in_dead = abs(ex) <= cfg["deadband"] and abs(ey) <= cfg["deadband"]
            self.centered_count = self.centered_count + 1 if in_dead else 0
            if self.enabled:
                self._move(ex, ey)
        else:
            self.centered_count = 0

        now = time.time()
        dt = now - self._t_last
        self._t_last = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps else 1.0 / dt

        state = {
            "detections": len(dets),
            "locked": self.tracker.locked,
            "visible": seen,
            "center": self.tracker.center,
            "error": (ex, ey),
            "joints": list(self.joints),
            "aligned": self.aligned,
            "target_cls": self.tracker.cls,
            "fps": self.fps,
        }
        return self._draw(frame.copy(), dets, state), state

    def _move(self, ex, ey):
        cfg = self.cfg
        pj, tj = cfg["pan_joint"], cfg["tilt_joint"]
        ex = 0.0 if abs(ex) <= cfg["deadband"] else ex
        ey = 0.0 if abs(ey) <= cfg["deadband"] else ey
        u_pan = clamp(self.pid_pan(ex), -cfg["max_step"], cfg["max_step"])
        u_tilt = clamp(self.pid_tilt(ey), -cfg["max_step"], cfg["max_step"])
        lim = cfg["joint_limits"]
        # 관절값은 실수로 누적하고, 서보에는 정수 각도가 바뀔 때만 명령을 보낸다.
        # (작은 보정값도 누적되어 결국 반영되므로 정상상태 오차가 남지 않는다)
        for j, u, sign in ((pj, u_pan, cfg["pan_sign"]), (tj, u_tilt, cfg["tilt_sign"])):
            new = clamp(self.joints[j - 1] + sign * u, *lim[j])
            self.joints[j - 1] = new
            if int(round(new)) != self._written.get(j):
                self._written[j] = int(round(new))
                self.arm.write(j, new, cfg["servo_time_ms"])

    def _draw(self, img, dets, state):
        H, W = img.shape[:2]
        cv.drawMarker(img, (W // 2, H // 2), (255, 255, 255), cv.MARKER_CROSS, 30, 2)
        top = int(self.cfg.get("ignore_top_px") or 0)
        if top > 0:
            cv.line(img, (0, top), (W, top), (255, 0, 255), 1)
        rx, ry, rw, rh = self.center_roi(img)
        cv.rectangle(img, (rx, ry), (rx + rw, ry + rh), (255, 255, 0), 1)   # 색종이 색 학습 영역
        for d in dets:
            x, y, w, h = d["box"]
            cv.rectangle(img, (x, y), (x + w, y + h), (160, 160, 160), 1)
            if "cls" in d:
                cv.putText(img, "%s %.2f" % (d["cls"], d["score"]), (x, max(15, y - 5)),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if self.tracker.locked and self.tracker.box is not None:
            x, y, w, h = self.tracker.box
            color = (0, 255, 0) if state["visible"] else (0, 165, 255)
            cv.rectangle(img, (x, y), (x + w, y + h), color, 3)
            cx, cy = map(int, self.tracker.center)
            cv.circle(img, (cx, cy), 6, (0, 0, 255), -1)
            cv.line(img, (W // 2, H // 2), (cx, cy), (0, 0, 255), 1)
        pj, tj = self.cfg["pan_joint"], self.cfg["tilt_joint"]
        ex, ey = state["error"]
        lines = [
            "TRACK ON" if self.enabled else "TRACK OFF",
            "J%d=%.1f  J%d=%.1f" % (pj, self.joints[pj - 1], tj, self.joints[tj - 1]),
            "err=(%s, %s)" % ("-" if ex is None else "%.0f" % ex, "-" if ey is None else "%.0f" % ey),
            ("ALIGNED" if state["aligned"] else ("LOCKED" if state["locked"] else "SEARCHING")) +
            (" %s %.2f" % (self.tracker.cls, self.tracker.score) if self.tracker.locked and self.tracker.cls else ""),
            "%.1f FPS  dets=%d  bg+%d%s" % (state["fps"], state["detections"], getattr(self.detector, "n_extra", 0),
                                          "  (DRY RUN)" if self.arm.dry_run else ""),
        ]
        for i, t in enumerate(lines):
            cv.putText(img, t, (10, 25 + 24 * i), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv.putText(img, t, (10, 25 + 24 * i), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        return img


def _try_camera(index, backend, mjpg, width, height):
    cap = cv.VideoCapture(index) if backend is None else cv.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if mjpg:
        cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(10):                 # 처음 몇 프레임은 실패할 수 있어 여러 번 시도
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap
        time.sleep(0.1)
    cap.release()
    return None


def open_camera(index, width=640, height=480, verbose=True):
    """카메라를 열고 실제로 프레임이 읽히는지 확인한다.

    V4L2 + MJPG(대역폭 절약) → V4L2 기본 → OpenCV 기본(Yahboom 예제와 같은 방식) 순서로 시도한다.
    모두 실패하면 None을 돌려준다.
    """
    tries = [("V4L2 + MJPG", cv.CAP_V4L2, True),
             ("V4L2", cv.CAP_V4L2, False),
             ("기본 (Yahboom 방식)", None, False)]
    for name, backend, mjpg in tries:
        cap = _try_camera(index, backend, mjpg, width, height)
        if cap is not None:
            if verbose:
                print("[camera] %d번 카메라 열림: %s" % (index, name))
            return cap
        if verbose:
            print("[camera] %d번 카메라 실패: %s" % (index, name))
    return None


def find_cameras(max_index=10):
    """프레임이 실제로 읽히는 카메라 번호 목록을 돌려준다 (다른 프로그램이 쓰는 카메라는 안 잡힘)."""
    found = []
    for i in range(max_index):
        cap = _try_camera(i, None, False, 640, 480)
        if cap is not None:
            found.append(i)
            cap.release()
    return found


# ---------------------------------------------------------------------------
# 관찰 자세·관절 범위 저장/불러오기
# ---------------------------------------------------------------------------
POSE_FILE = "obs_pose.json"


def save_pose_config(obs_pose, joint_limits, path=POSE_FILE, ignore_top_px=None):
    """관찰 자세, 추적 범위(J1, J4), 화면 위쪽 제외 높이를 JSON 파일로 저장한다."""
    import json
    data = {"obs_pose": [int(round(j)) for j in obs_pose],
            "joint_limits": {str(k): [int(round(min(v))), int(round(max(v)))] for k, v in joint_limits.items()}}
    if ignore_top_px is not None:
        data["ignore_top_px"] = int(ignore_top_px)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return data


def load_pose_config(path=POSE_FILE):
    """저장된 관찰 자세와 추적 범위를 CONFIG 형식(dict)으로 돌려준다. 파일이 없으면 빈 dict."""
    import json
    import os
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = json.load(f)
    out = {}
    if "obs_pose" in data:
        out["obs_pose"] = list(data["obs_pose"])
    if "joint_limits" in data:
        out["joint_limits"] = {int(k): tuple(v) for k, v in data["joint_limits"].items()}
    if "ignore_top_px" in data:
        out["ignore_top_px"] = int(data["ignore_top_px"])
    return out


def union_detection(dets):
    """여러 조각을 하나의 상자로 합친다 (한 장에 물체가 하나뿐일 때 라벨용)."""
    if not dets:
        return []
    x0 = min(d["box"][0] for d in dets)
    y0 = min(d["box"][1] for d in dets)
    x1 = max(d["box"][0] + d["box"][2] for d in dets)
    y1 = max(d["box"][1] + d["box"][3] for d in dets)
    area = sum(d["area"] for d in dets)
    return [{"box": (x0, y0, x1 - x0, y1 - y0), "center": ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
             "area": area, "score": 1.0}]
