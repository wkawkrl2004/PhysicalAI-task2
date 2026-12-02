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
