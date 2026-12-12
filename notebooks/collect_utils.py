"""손목 카메라 학습용 이미지 수집 도구.

- 사진을 세션 폴더에 저장한다: dataset/<세션>/images/00001.jpg
- (선택) 색·밝기 검출기로 찾은 상자를 YOLO 형식 라벨 초안으로 같이 저장한다:
  dataset/<세션>/labels/00001.txt  (한 줄: 클래스번호 cx cy w h, 0~1 정규화)
  초안이므로 Roboflow나 LabelImg에서 반드시 확인·수정할 것.
- 촬영 정보(시간, 관절값, 클래스, 상자 수, 선명도)를 meta.csv에 기록한다.
- YOLO 학습용 data.yaml, LabelImg용 classes.txt를 만든다.

Python 3.8 이상.
"""
import csv
import os
import random
import time

import cv2 as cv
import numpy as np

# 물체 종류별 세부 클래스 (분리수거 때 종이/비닐/플라스틱으로 묶는다)
CLASSES = ["a4", "carton", "vinyl", "yakult", "yogurt"]
SORT_GROUP = {"a4": "paper", "carton": "paper", "vinyl": "vinyl", "yakult": "plastic", "yogurt": "plastic"}


def sharpness(frame):
    """선명도 (라플라시안 분산). 값이 작을수록 흐린 사진."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    return float(cv.Laplacian(gray, cv.CV_64F).var())


def to_yolo_lines(dets, class_id, width, height):
    """검출 목록을 YOLO 라벨 줄 목록으로 바꾼다."""
    lines = []
    for d in dets:
        x, y, w, h = d["box"]
        cx, cy = (x + w / 2.0) / width, (y + h / 2.0) / height
        lines.append("%d %.6f %.6f %.6f %.6f" % (class_id, cx, cy, w / float(width), h / float(height)))
    return lines


class DatasetWriter:
    """세션 폴더를 만들고 사진·라벨 초안·메타 정보를 저장한다."""

    def __init__(self, root="dataset", session=None, classes=None):
        self.classes = list(classes or CLASSES)
        session = session or time.strftime("session_%Y%m%d_%H%M%S")
        self.dir = os.path.join(root, session)
        self.img_dir = os.path.join(self.dir, "images")
        self.lbl_dir = os.path.join(self.dir, "labels")
        os.makedirs(self.img_dir, exist_ok=True)
        os.makedirs(self.lbl_dir, exist_ok=True)
        self.meta_path = os.path.join(self.dir, "meta.csv")
        new_meta = not os.path.exists(self.meta_path)
        with open(self.meta_path, "a", newline="") as f:
            if new_meta:
                csv.writer(f).writerow(["file", "timestamp", "j1", "j2", "j3", "j4", "j5", "j6",
                                        "class", "n_boxes", "sharpness"])
        self._write_class_files()
        self.count = len([n for n in os.listdir(self.img_dir) if n.endswith(".jpg")])

    def _write_class_files(self):
        with open(os.path.join(self.lbl_dir, "classes.txt"), "w") as f:       # LabelImg용
            f.write("\n".join(self.classes) + "\n")
        with open(os.path.join(self.dir, "data.yaml"), "w") as f:              # YOLO 학습용
            f.write("path: .\ntrain: images\nval: images\n")
            f.write("names:\n")
            for i, n in enumerate(self.classes):
                f.write("  %d: %s\n" % (i, n))

    def save(self, frame, joints=None, class_name=None, dets=None, write_labels=True):
        """사진 한 장 저장. class_name이 있고 write_labels=True면 라벨 초안도 저장. 파일 이름을 돌려준다."""
        self.count += 1
        name = "%05d" % self.count
        cv.imwrite(os.path.join(self.img_dir, name + ".jpg"), frame, [cv.IMWRITE_JPEG_QUALITY, 95])
        n_boxes = 0
        if write_labels and class_name is not None and dets:
            H, W = frame.shape[:2]
            lines = to_yolo_lines(dets, self.classes.index(class_name), W, H)
            n_boxes = len(lines)
            with open(os.path.join(self.lbl_dir, name + ".txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
        j = list(joints or [None] * 6) + [None] * 6
        with open(self.meta_path, "a", newline="") as f:
            csv.writer(f).writerow([name + ".jpg", "%.3f" % time.time()] + j[:6] +
                                   [class_name or "", n_boxes, "%.1f" % sharpness(frame)])
        return name + ".jpg"


def random_pose(base_pose, joint_limits, rng=None, jitter=None):
    """저장한 추적 범위 안에서 J1·J4를 무작위로 고른 자세. jitter={관절: ±도}로 다른 관절도 조금 흔들 수 있다."""
    rng = rng or random.Random()
    pose = [float(v) for v in base_pose]
    for j in (1, 4):
        lo, hi = joint_limits.get(j, (pose[j - 1], pose[j - 1]))
        pose[j - 1] = rng.uniform(min(lo, hi), max(lo, hi))
    for j, d in (jitter or {}).items():
        pose[j - 1] = float(np.clip(pose[j - 1] + rng.uniform(-d, d), 0, 180))
    return [int(round(v)) for v in pose]


def label_existing(session_dir, class_name, start=None, end=None, one_object=True,
                   overwrite=False, cfg=None, classes=None):
    """이미 찍은 사진에 라벨 초안을 나중에 붙인다 (찍을 때 [현재 물체]를 고르지 않은 경우).

    session_dir : dataset/session_... 폴더
    class_name  : 붙일 클래스 (예: "vinyl"). 이 범위의 사진에 이 물체만 찍혀 있어야 한다
    start, end  : 사진 번호 범위 (예: 1, 120 → 00001.jpg ~ 00120.jpg). None이면 전체
    one_object  : 사진마다 물체가 하나뿐이라고 보고, 잡힌 조각들을 하나의 상자로 합쳐 저장
    overwrite   : 이미 라벨 파일이 있는 사진도 덮어쓸지
    돌려주는 값: (라벨을 쓴 사진 수, 상자를 못 찾은 사진 이름 목록)
    """
    from object_tracker import CONFIG, make_detector, load_pose_config, union_detection
    classes = list(classes or CLASSES)
    c = dict(CONFIG)
    c.update(load_pose_config())
    c.update(cfg or {})
    c["detector"] = c.get("detector") if c.get("detector") in ("contrast", "table") else "contrast"
    det = make_detector(c)
    img_dir = os.path.join(session_dir, "images")
    lbl_dir = os.path.join(session_dir, "labels")
    os.makedirs(lbl_dir, exist_ok=True)
    written, missed = 0, []
    for name in sorted(os.listdir(img_dir)):
        if not name.endswith(".jpg"):
            continue
        num = int(os.path.splitext(name)[0])
        if (start is not None and num < start) or (end is not None and num > end):
            continue
        lbl = os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt")
        if os.path.exists(lbl) and not overwrite:
            continue
        frame = cv.imread(os.path.join(img_dir, name))
        dets = det.detect(frame)
        if one_object:
            dets = union_detection(dets)
        if not dets:
            missed.append(name)
            continue
        H, W = frame.shape[:2]
        with open(lbl, "w") as f:
            f.write("\n".join(to_yolo_lines(dets, classes.index(class_name), W, H)) + "\n")
        written += 1
    return written, missed


def dataset_summary(root="dataset"):
    """세션별 사진 수와 라벨 파일 수를 출력한다."""
    for s in sorted(os.listdir(root)):
        d = os.path.join(root, s)
        if not os.path.isdir(os.path.join(d, "images")):
            continue
        n_img = len([n for n in os.listdir(os.path.join(d, "images")) if n.endswith(".jpg")])
        lbls = [n for n in os.listdir(os.path.join(d, "labels")) if n.endswith(".txt") and n != "classes.txt"]
        print("%s: 사진 %d장, 라벨 %d개" % (s, n_img, len(lbls)))


class PairWriter:
    """손목·탑뷰 사진을 같은 번호로 저장한다 (둘 다, 손목만, 탑뷰만).

    dataset/<세션>/wrist/00001.jpg, dataset/<세션>/top/00001.jpg  ← 같은 번호 = 같은 순간
    dataset/<세션>/meta.csv: 번호, 시간, 모드, 파일, 관절값, 선명도, 물체 메모
    카메라별 폴더를 그대로 Roboflow에 올리거나, 둘을 합쳐 한 데이터셋으로 쓸 수 있다.
    """

    CAMS = ("wrist", "top")

    def __init__(self, root="dataset", session=None):
        session = session or time.strftime("pairs_%Y%m%d_%H%M%S")
        self.dir = os.path.join(root, session)
        for c in self.CAMS:
            os.makedirs(os.path.join(self.dir, c), exist_ok=True)
        self.meta_path = os.path.join(self.dir, "meta.csv")
        if not os.path.exists(self.meta_path):
            with open(self.meta_path, "w", newline="") as f:
                csv.writer(f).writerow(["id", "timestamp", "mode", "wrist_file", "top_file",
                                        "j1", "j2", "j3", "j4", "j5", "j6",
                                        "wrist_sharpness", "top_sharpness", "note"])
        nums = [int(os.path.splitext(n)[0]) for c in self.CAMS
                for n in os.listdir(os.path.join(self.dir, c)) if n.endswith(".jpg") and n[:5].isdigit()]
        self.count = max(nums) if nums else 0
        self.n = {c: len([n for n in os.listdir(os.path.join(self.dir, c)) if n.endswith(".jpg")])
                  for c in self.CAMS}

    def save(self, frames, joints=None, note=""):
        """frames={"wrist": 프레임 또는 None, "top": 프레임 또는 None}. 저장한 파일 경로 dict를 돌려준다."""
        frames = {c: f for c, f in frames.items() if c in self.CAMS and f is not None}
        if not frames:
            return {}
        self.count += 1
        name = "%05d.jpg" % self.count
        paths, sharp = {}, {}
        for c, f in frames.items():
            p = os.path.join(self.dir, c, name)
            cv.imwrite(p, f, [cv.IMWRITE_JPEG_QUALITY, 95])
            paths[c], sharp[c] = p, sharpness(f)
            self.n[c] += 1
        mode = "+".join(c for c in self.CAMS if c in frames)
        j = list(joints or [None] * 6) + [None] * 6
        with open(self.meta_path, "a", newline="") as f:
            csv.writer(f).writerow([self.count, "%.3f" % time.time(), mode,
                                    name if "wrist" in frames else "", name if "top" in frames else ""] + j[:6] +
                                   ["%.1f" % sharp["wrist"] if "wrist" in sharp else "",
                                    "%.1f" % sharp["top"] if "top" in sharp else "", note])
        return paths
