"""collect_utils.py 테스트. 실행: python3 tests/test_collect_utils.py"""
import os
import random
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
from collect_utils import CLASSES, DatasetWriter, random_pose, to_yolo_lines  # noqa: E402


def test_yolo_lines():
    lines = to_yolo_lines([{"box": (160, 120, 320, 240)}], 2, 640, 480)
    assert lines == ["2 0.500000 0.500000 0.500000 0.500000"], lines
    print("YOLO 라벨 변환: 정상")


def test_writer():
    root = tempfile.mkdtemp()
    try:
        w = DatasetWriter(root, session="s1")
        img = np.zeros((480, 640, 3), np.uint8)
        w.save(img, joints=[90, 135, 0, 10, 90, 30], class_name="vinyl", dets=[{"box": (0, 0, 64, 48)}])
        w.save(img, joints=[90, 135, 0, 10, 90, 30], class_name=None, dets=[{"box": (0, 0, 64, 48)}])
        d = os.path.join(root, "s1")
        assert sorted(os.listdir(os.path.join(d, "images"))) == ["00001.jpg", "00002.jpg"]
        assert sorted(os.listdir(os.path.join(d, "labels"))) == ["00001.txt", "classes.txt"]   # 라벨 없음은 txt 없음
        assert open(os.path.join(d, "labels", "00001.txt")).read().startswith("%d " % CLASSES.index("vinyl"))
        assert len(open(os.path.join(d, "meta.csv")).read().strip().splitlines()) == 3
        assert "2: vinyl" in open(os.path.join(d, "data.yaml")).read()
        assert DatasetWriter(root, session="s1").count == 2        # 같은 세션 이어서 저장
        print("저장 폴더 구조: 정상")
    finally:
        shutil.rmtree(root)


def test_random_pose_within_limits():
    rng = random.Random(0)
    for _ in range(200):
        p = random_pose([90, 135, 0, 10, 90, 30], {1: (50, 130), 4: (0, 35)}, rng, jitter={2: 5})
        assert 50 <= p[0] <= 130 and 0 <= p[3] <= 35 and 130 <= p[1] <= 140 and p[2] == 0, p
    print("무작위 자세 범위: 정상")


def test_pair_writer():
    import csv as _csv
    import tempfile
    import numpy as np
    from collect_utils import PairWriter
    with tempfile.TemporaryDirectory() as d:
        w = PairWriter(d, "s")
        f = np.full((48, 64, 3), 120, np.uint8)
        p1 = w.save({"wrist": f, "top": f}, joints=[90, 135, 0, 0, 90, 30], note="vinyl")
        p2 = w.save({"wrist": None, "top": f})
        p3 = w.save({"wrist": f})
        assert w.save({"wrist": None, "top": None}) == {}
        assert p1["wrist"].endswith("wrist/00001.jpg") and p1["top"].endswith("top/00001.jpg")
        assert list(p2) == ["top"] and p2["top"].endswith("00002.jpg") and p3["wrist"].endswith("00003.jpg")
        assert w.n == {"wrist": 2, "top": 2}
        rows = list(_csv.reader(open(w.meta_path)))
        assert [r[2] for r in rows[1:]] == ["wrist+top", "top", "wrist"] and rows[1][5] == "90" and rows[1][-1] == "vinyl"
        w2 = PairWriter(d, "s")                     # 이어서 찍으면 번호가 이어짐
        assert w2.count == 3 and w2.n == {"wrist": 2, "top": 2}


if __name__ == "__main__":
    test_yolo_lines()
    test_writer()
    test_random_pose_within_limits()
    test_pair_writer()
    print("모든 테스트 통과")
