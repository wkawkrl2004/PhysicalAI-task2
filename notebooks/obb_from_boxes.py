"""축 정렬 상자 라벨(YOLO) → 회전 상자 라벨(YOLO OBB) 자동 변환.

Roboflow에서 내보낸 YOLO 데이터셋(상자 = 화면 축에 맞춘 직사각형)을 읽어서,
지정한 클래스(예: 우유곽, 요구르트병)는 상자 안에서 물체 윤곽을 찾아 회전 상자로 바꾼다.

물체 윤곽 찾기 (상자마다)
1. 상자보다 조금 넓게 잘라 GrabCut(상자 = 전경 후보)으로 물체/배경 분리
2. 가장 큰 덩어리의 윤곽 → cv2.minAreaRect = 물체에 딱 맞는 회전 상자
3. 결과가 이상하면 (너무 작음/큼, 중심이 상자 밖) 원래 상자를 각도 0으로 쓰고 '대체'로 표시
나머지 클래스는 원래 상자를 그대로 (각도 0) 회전 상자 형식으로 쓴다.

출력: YOLO OBB 라벨 (클래스 x1 y1 x2 y2 x3 y3 x4 y4, 0~1 정규화) → Ultralytics yolo11n-obb로 학습.
필요: numpy, opencv(cv2)
"""
import glob
import math
import os
import shutil

import cv2 as cv
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


# ---------------------------------------------------------------------------
# 상자 하나 → 회전 상자
# ---------------------------------------------------------------------------
def box_corners(cx, cy, w, h, angle_deg):
    """회전 상자 꼭짓점 4개 [(x, y)] (angle_deg: 너비 방향이 x축에서 시계 방향으로 돈 각도, 영상 좌표)."""
    return cv.boxPoints(((cx, cy), (w, h), angle_deg)).astype(float)


def long_axis_deg(w, h, angle_deg):
    """회전 상자의 긴 변 방향 (0~180도, 영상 좌표에서 x축 기준 시계 방향)."""
    a = angle_deg if w >= h else angle_deg + 90.0
    return a % 180.0


def rotated_from_box(img, box, margin=0.15, iters=3, min_fill=0.2, max_fill=1.05):
    """img(BGR)와 축 정렬 상자 (x0, y0, x1, y1) 픽셀 → dict(cx, cy, w, h, angle, ok, reason).

    ok=False면 원래 상자 (각도 0)를 돌려준다."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    fallback = dict(cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, w=bw, h=bh, angle=0.0, ok=False)
    if bw < 6 or bh < 6:
        return dict(fallback, reason="상자가 너무 작음")
    mx, my = bw * margin, bh * margin
    cx0, cy0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    cx1, cy1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
    crop = img[cy0:cy1, cx0:cx1]
    g = max(3.0, 0.06 * min(bw, bh))                     # 라벨이 물체에 딱 맞아도 배경이 조금 들어가게 넓힘
    rect = (int(x0 - cx0 - g), int(y0 - cy0 - g), max(2, int(bw + 2 * g)), max(2, int(bh + 2 * g)))
    rect = (max(1, rect[0]), max(1, rect[1]), min(rect[2], crop.shape[1] - rect[0] - 1),
            min(rect[3], crop.shape[0] - rect[1] - 1))
    mask = np.zeros(crop.shape[:2], np.uint8)
    try:
        cv.grabCut(crop, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv.GC_INIT_WITH_RECT)
    except cv.error:
        return dict(fallback, reason="GrabCut 실패")
    fg = np.where((mask == cv.GC_FGD) | (mask == cv.GC_PR_FGD), 255, 0).astype(np.uint8)
    k = max(3, int(min(bw, bh) * 0.05) | 1)
    fg = cv.morphologyEx(fg, cv.MORPH_OPEN, np.ones((k, k), np.uint8))
    fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cnts, _ = cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return dict(fallback, reason="물체 윤곽 없음")
    c = max(cnts, key=cv.contourArea)
    area = cv.contourArea(c)
    fill = area / (bw * bh)
    if not (min_fill <= fill <= max_fill):
        return dict(fallback, reason="윤곽 크기 이상 (상자 대비 %.2f)" % fill)
    (rcx, rcy), (rw, rh), ang = cv.minAreaRect(c)
    rcx, rcy = rcx + cx0, rcy + cy0
    if not (x0 <= rcx <= x1 and y0 <= rcy <= y1):
        return dict(fallback, reason="회전 상자 중심이 원래 상자 밖")
    # 회전 상자가 원래 상자보다 많이 크면 배경까지 잡은 것
    pts = box_corners(rcx, rcy, rw, rh, ang)
    if (pts[:, 0].max() - pts[:, 0].min()) > bw * 1.35 or (pts[:, 1].max() - pts[:, 1].min()) > bh * 1.35:
        return dict(fallback, reason="회전 상자가 원래 상자보다 너무 큼")
    return dict(cx=rcx, cy=rcy, w=rw, h=rh, angle=float(ang), ok=True, reason="")


# ---------------------------------------------------------------------------
# YOLO 라벨 읽기/쓰기
# ---------------------------------------------------------------------------
def read_yolo(path, W, H):
    """YOLO 상자 라벨 → [(cls, x0, y0, x1, y1)] 픽셀. 다각형 줄(분할 라벨)이면 외곽 상자로."""
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path).read().split("\n"):
        p = line.split()
        if len(p) < 5:
            continue
        c, v = int(float(p[0])), [float(x) for x in p[1:]]
        if len(v) == 4:
            cx, cy, w, h = v
            out.append((c, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
        else:
            xs, ys = np.array(v[0::2]) * W, np.array(v[1::2]) * H
            out.append((c, xs.min(), ys.min(), xs.max(), ys.max()))
    return out


def obb_line(c, corners, W, H):
    q = np.clip(corners / np.array([W, H]), 0.0, 1.0)
    return "%d " % c + " ".join("%.6f" % v for v in q.reshape(-1))


# ---------------------------------------------------------------------------
# 데이터셋 전체 변환
# ---------------------------------------------------------------------------
def find_splits(src):
    """Roboflow YOLO 내보내기 폴더 → {split: (images 폴더, labels 폴더)}."""
    out = {}
    for sp in ("train", "valid", "val", "test"):
        im, lb = os.path.join(src, sp, "images"), os.path.join(src, sp, "labels")
        if os.path.isdir(im):
            out[sp] = (im, lb)
    if not out and os.path.isdir(os.path.join(src, "images")):     # images/train 형태
        for sp in os.listdir(os.path.join(src, "images")):
            out[sp] = (os.path.join(src, "images", sp), os.path.join(src, "labels", sp))
    return out


def read_names(src):
    """data.yaml의 names (리스트 또는 {번호: 이름})."""
    import ast
    import re
    p = os.path.join(src, "data.yaml")
    if not os.path.exists(p):
        return []
    txt = open(p).read()
    m = re.search(r"^names:\s*(\[.*?\])", txt, re.M | re.S)
    if m:
        return list(ast.literal_eval(m.group(1)))
    m = re.search(r"^names:\s*\n((?:\s+\d+:.*\n?)+)", txt, re.M)
    if m:
        d = {int(k): v.strip().strip("'\"") for k, v in re.findall(r"(\d+):\s*(.+)", m.group(1))}
        return [d[i] for i in sorted(d)]
    return []


def convert_dataset(src, dst, rotate_classes, names=None, verbose=True):
    """src(YOLO 상자) → dst(YOLO OBB). 돌려주는 값: 통계 dict와 상자별 기록 리스트."""
    names = names or read_names(src)
    rot_ids = {i for i, n in enumerate(names) if n in set(rotate_classes)}
    if verbose:
        print("클래스:", names, "| 회전 상자로 바꿀 클래스:", [names[i] for i in sorted(rot_ids)])
    stats = {"images": 0, "boxes": 0, "rotated": 0, "fallback": 0, "reasons": {}}
    records = []
    splits = find_splits(src)
    if not splits:
        raise FileNotFoundError("YOLO 데이터셋 폴더 구조를 찾지 못했어요: %s" % src)
    for sp, (im_dir, lb_dir) in splits.items():
        o_im, o_lb = os.path.join(dst, sp, "images"), os.path.join(dst, sp, "labels")
        os.makedirs(o_im, exist_ok=True)
        os.makedirs(o_lb, exist_ok=True)
        files = sorted(f for f in glob.glob(os.path.join(im_dir, "*")) if f.lower().endswith(IMG_EXT))
        for k, f in enumerate(files):
            img = cv.imread(f)
            if img is None:
                continue
            H, W = img.shape[:2]
            stem = os.path.splitext(os.path.basename(f))[0]
            lines = []
            for c, x0, y0, x1, y1 in read_yolo(os.path.join(lb_dir, stem + ".txt"), W, H):
                stats["boxes"] += 1
                if c in rot_ids:
                    r = rotated_from_box(img, (x0, y0, x1, y1))
                    if r["ok"]:
                        stats["rotated"] += 1
                    else:
                        stats["fallback"] += 1
                        stats["reasons"][r["reason"]] = stats["reasons"].get(r["reason"], 0) + 1
                    corners = box_corners(r["cx"], r["cy"], r["w"], r["h"], r["angle"])
                    records.append(dict(split=sp, image=os.path.join(o_im, os.path.basename(f)), cls=names[c],
                                        ok=r["ok"], reason=r["reason"], corners=corners, box=(x0, y0, x1, y1),
                                        long_axis=long_axis_deg(r["w"], r["h"], r["angle"]) if r["ok"] else None))
                else:
                    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
                lines.append(obb_line(c, corners, W, H))
            shutil.copy(f, o_im)
            with open(os.path.join(o_lb, stem + ".txt"), "w") as fo:
                fo.write("\n".join(lines) + ("\n" if lines else ""))
            stats["images"] += 1
            if verbose and (k + 1) % 200 == 0:
                print("  %s: %d / %d장" % (sp, k + 1, len(files)))
    with open(os.path.join(dst, "data.yaml"), "w") as fo:
        sp_names = list(splits)
        val = "valid" if "valid" in splits else ("val" if "val" in splits else sp_names[0])
        fo.write("path: %s\ntrain: train/images\nval: %s/images\n" % (os.path.abspath(dst), val))
        if "test" in splits:
            fo.write("test: test/images\n")
        fo.write("names: %s\n" % repr(list(names)))
    if verbose:
        print("완료: 이미지 %d장, 상자 %d개 → 회전 상자 %d개, 원래 상자로 대체 %d개"
              % (stats["images"], stats["boxes"], stats["rotated"], stats["fallback"]))
        for r, n in sorted(stats["reasons"].items(), key=lambda kv: -kv[1]):
            print("  대체 이유: %s %d개" % (r, n))
    return stats, records


def _orig_stem(path):
    """Roboflow 이름 '00012_jpg.rf.abc123.jpg' → '00012'."""
    import re
    name = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r"^(.+?)_(jpg|jpeg|png|bmp)\.rf\.[0-9A-Za-z]+$", name, re.I)
    return m.group(1) if m else name


def regroup_split(dst, val_ratio=0.2, group_size=10, seed=0, verbose=True):
    """dst의 모든 이미지를 장면 단위로 train/valid 다시 나눈다 (인식 모델 학습 노트북과 같은 방식).

    장면 = 사진 속 클래스 종류 (한 종류면 그 이름, 여러 종류면 mixed), 연속 번호 group_size장 = 한 묶음.
    같은 장면을 연속 촬영한 비슷한 사진이 학습·검증에 나뉘어 들어가지 않게 묶음 단위로 나눈다."""
    import random
    import re
    from collections import defaultdict
    names = read_names(dst)
    items = []
    for im in glob.glob(os.path.join(dst, "*", "images", "*")):
        if not im.lower().endswith(IMG_EXT):
            continue
        lb = os.path.join(os.path.dirname(os.path.dirname(im)), "labels", os.path.splitext(os.path.basename(im))[0] + ".txt")
        cls = sorted({names[int(l.split()[0])] for l in open(lb).read().split("\n") if l.split()}) if os.path.exists(lb) else []
        scene = "empty" if not cls else (cls[0] if len(cls) == 1 else "mixed")
        m = re.search(r"(\d+)$", _orig_stem(im))
        items.append(dict(im=im, lb=lb, scene=scene, group=(scene, int(m.group(1)) // group_size if m else _orig_stem(im))))
    rng = random.Random(seed)
    by_scene = defaultdict(lambda: defaultdict(int))
    for it in items:
        by_scene[it["scene"]][it["group"]] += 1
    val_groups = set()
    for scene in sorted(by_scene):
        groups = by_scene[scene]
        g = sorted(groups, key=str)
        rng.shuffle(g)
        target, taken = val_ratio * sum(groups.values()), 0
        for k in g:
            if taken >= target:
                break
            if taken + groups[k] <= target * 1.5 or (taken == 0 and scene == "mixed"):
                val_groups.add(k)
                taken += groups[k]
    tmp = dst.rstrip("/") + "_regroup"
    shutil.rmtree(tmp, ignore_errors=True)
    count = defaultdict(lambda: defaultdict(int))
    for it in items:
        sp = "valid" if it["group"] in val_groups else "train"
        for sub, src in (("images", it["im"]), ("labels", it["lb"])):
            os.makedirs(os.path.join(tmp, sp, sub), exist_ok=True)
            if os.path.exists(src):
                shutil.move(src, os.path.join(tmp, sp, sub, os.path.basename(src)))
        count[sp][it["scene"]] += 1
    shutil.rmtree(dst)
    shutil.move(tmp, dst)
    with open(os.path.join(dst, "data.yaml"), "w") as fo:
        fo.write("path: %s\ntrain: train/images\nval: valid/images\nnames: %s\n" % (os.path.abspath(dst), repr(list(names))))
    if verbose:
        for sp in ("train", "valid"):
            print("  %-5s %4d장  %s" % (sp, sum(count[sp].values()), dict(sorted(count[sp].items()))))
    return {sp: dict(v) for sp, v in count.items()}


def draw_record(rec, size=220):
    """기록 하나를 그림으로 (원래 상자 = 회색, 회전 상자 = 초록(성공)/빨강(대체))."""
    img = cv.imread(rec["image"])
    x0, y0, x1, y1 = [int(v) for v in rec["box"]]
    cv.rectangle(img, (x0, y0), (x1, y1), (160, 160, 160), 1)
    cv.polylines(img, [rec["corners"].astype(np.int32)], True, (0, 200, 0) if rec["ok"] else (0, 0, 255), 2)
    pad = int(max(x1 - x0, y1 - y0) * 0.4) + 10
    H, W = img.shape[:2]
    crop = img[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    s = size / max(crop.shape[:2])
    crop = cv.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)))
    t = "%s %s" % (rec["cls"], ("%.0fdeg" % rec["long_axis"]) if rec["ok"] else "fallback")
    cv.putText(crop, t, (4, 16), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv.putText(crop, t, (4, 16), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return crop


def preview_grid(records, n=24, cols=6, size=220, seed=0, only_fallback=False):
    rs = [r for r in records if (not r["ok"]) == only_fallback] if only_fallback else list(records)
    if not rs:
        return None
    idx = np.random.default_rng(seed).permutation(len(rs))[:n]
    tiles = [draw_record(rs[i], size) for i in idx]
    tiles = [cv.copyMakeBorder(t, 0, size - t.shape[0], 0, size - t.shape[1], cv.BORDER_CONSTANT, value=(40, 40, 40))
             for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full((size, size, 3), 40, np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def angle_of_corners(corners):
    """꼭짓점 4개 → 긴 변 각도 (0~180)."""
    (cx, cy), (w, h), a = cv.minAreaRect(np.asarray(corners, np.float32))
    return long_axis_deg(w, h, a)


def angle_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


__all__ = ["rotated_from_box", "convert_dataset", "regroup_split", "preview_grid", "draw_record", "box_corners",
           "long_axis_deg", "angle_of_corners", "angle_diff", "read_names", "math"]
