"""탑뷰 픽셀 좌표 (u, v) → 로봇 관절값 (pixel_joints.csv 시연 데이터 기반).

데이터에서 확인한 성질 (종이 52개 시연)
- J1(몸통 회전)은 화면에서 로봇 회전축 위치 (u0, v0)를 기준으로 한 '방향 각도'로 거의 정확히 정해진다
  → J1 = a · atan2(u0 - u, v0 - v) + b  (u0, v0, a, b를 데이터로 맞춤. 교차검증 평균 오차 약 1°)
- J2, J3, J4는 같은 위치라도 사람이 맞춘 자세가 제각각이라 (팔꿈치를 높게/낮게) 개별 관절을 평균 내면
  어디에도 안 맞는 자세가 나온다. 대신 로봇은 J1을 중심으로 회전 대칭이라, 팔을 뻗는 정도는
  '회전축에서의 거리 d (픽셀)'만으로 정해진다.
  → 모든 방향의 시연을 d 기준으로 모아, 목표 d와 가장 가까운 시연 자세를 쓴다 (실제로 집어 본 자세).
    바로 옆 시연과 자세가 비슷하면 둘 사이를 선형 보간한다.
따라서 결과는 항상 '사람이 실제로 맞춰 본 자세'이거나 그 사이의 매끄러운 값이다.

Python 3.8+, numpy만 필요.
"""
import csv
import math
import os

import numpy as np

CSV_FILE = "pixel_joints.csv"
JOINT_LIMITS = [(0, 180), (0, 180), (0, 180), (0, 180), (0, 270)]


def load(path=CSV_FILE, note=None):
    """CSV → (U [N,2] 픽셀, J [N,6] 관절). note를 주면 그 메모의 행만 (예: '종이')."""
    U, J = [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            if note is not None and r.get("note", "").strip() != note:
                continue
            try:
                U.append([float(r["u"]), float(r["v"])])
                J.append([float(r["j%d" % i]) for i in range(1, 7)])
            except (ValueError, KeyError, TypeError):
                continue
    return np.array(U), np.array(J)


class PixelReach:
    def __init__(self, U, J, style_tol=12.0):
        """style_tol: 이웃 두 시연의 J2~J4 차이가 이 값(도) 이하일 때만 둘 사이를 보간."""
        self.U, self.J = np.asarray(U, float), np.asarray(J, float)
        self.style_tol = style_tol
        self.u0, self.v0, self.a, self.b, self.j1_err = self._fit_j1(self.U, self.J[:, 0])
        self.d = self.dist(self.U[:, 0], self.U[:, 1])
        order = np.argsort(self.d)
        self.d_sorted, self.J_sorted = self.d[order], self.J[order]
        self.j5 = float(np.median(self.J[:, 4]))
        self.j6 = float(np.median(self.J[:, 5]))      # 시연 때의 그리퍼 값 (닫힘)

    @staticmethod
    def _fit_j1(U, j1):
        """J1 = a·atan2(u0-u, v0-v) + b 를 맞춘다. (u0, v0)는 거친 격자 → 촘촘한 격자 순으로 찾음."""
        def score(u0, v0):
            ang = np.degrees(np.arctan2(u0 - U[:, 0], v0 - U[:, 1]))
            A = np.c_[ang, np.ones_like(ang)]
            ab = np.linalg.lstsq(A, j1, rcond=None)[0]
            return float(np.abs(A @ ab - j1).mean()), ab

        best = None
        us = np.arange(U[:, 0].min() - 120, U[:, 0].max() + 120, 8.0)
        vs = np.arange(U[:, 1].max() + 8, U[:, 1].max() + 600, 8.0)
        for uu, vv in ((us, vs), (None, None)):
            if uu is None:
                cu, cv = best[1], best[2]
                uu, vv = np.arange(cu - 8, cu + 8.5, 1.0), np.arange(max(cv - 8, U[:, 1].max() + 1), cv + 8.5, 1.0)
            for u0 in uu:
                for v0 in vv:
                    e, ab = score(u0, v0)
                    if best is None or e < best[0]:
                        best = (e, u0, v0, ab)
        e, u0, v0, ab = best
        return float(u0), float(v0), float(ab[0]), float(ab[1]), e

    def dist(self, u, v):
        return np.hypot(np.asarray(u, float) - self.u0, np.asarray(v, float) - self.v0)

    def j1_of(self, u, v):
        return self.a * math.degrees(math.atan2(self.u0 - u, self.v0 - v)) + self.b

    def in_range(self, u, v, margin_px=8):
        d = float(self.dist(u, v))
        return bool(self.d_sorted[0] - margin_px <= d <= self.d_sorted[-1] + margin_px)

    def predict(self, u, v):
        """(관절 [j1..j6], 정보 dict). 정보: d(px), 가장 가까운 시연과의 d 차이, 보간 여부, 범위 안인지."""
        d = float(self.dist(u, v))
        ds, Js = self.d_sorted, self.J_sorted
        i = int(np.searchsorted(ds, d))
        lo, hi = max(i - 1, 0), min(i, len(ds) - 1)
        near = lo if abs(ds[lo] - d) <= abs(ds[hi] - d) else hi
        j234 = Js[near, 1:4].copy()
        blended = False
        if lo != hi and ds[hi] > ds[lo] and np.abs(Js[hi, 1:4] - Js[lo, 1:4]).max() <= self.style_tol:
            t = (d - ds[lo]) / (ds[hi] - ds[lo])
            j234 = (1 - t) * Js[lo, 1:4] + t * Js[hi, 1:4]
            blended = True
        j = [self.j1_of(u, v)] + list(j234) + [self.j5, self.j6]
        j = [float(np.clip(x, *lim)) for x, lim in zip(j[:5], JOINT_LIMITS)] + [j[5]]
        info = {"d_px": d, "gap_px": float(abs(ds[near] - d)), "blended": blended,
                "in_range": self.in_range(u, v), "nearest_sample_d": float(ds[near])}
        return j, info

    def summary(self):
        return ("시연 %d개 | 회전축 화면 위치 (u0, v0) = (%.0f, %.0f) | J1 = %.3f·각도 + %.1f (평균 오차 %.2f°) | "
                "거리 d 범위 %.0f~%.0f px" % (len(self.U), self.u0, self.v0, self.a, self.b, self.j1_err,
                                            self.d_sorted[0], self.d_sorted[-1]))


def loo_j1_error(U, J):
    """J1 식의 교차검증(하나씩 빼고 맞히기) 오차 (도)."""
    errs = []
    for i in range(len(U)):
        m = np.ones(len(U), bool)
        m[i] = False
        pr = PixelReach(U[m], J[m])
        errs.append(abs(pr.j1_of(*U[i]) - J[i, 0]))
    return float(np.mean(errs)), float(np.max(errs))


# ---------------------------------------------------------------------------
# 팔 움직이기
# ---------------------------------------------------------------------------
class ArmMover:
    """PixelReach 결과로 팔을 움직인다. Arm_Lib이 없으면 움직이지 않고 출력만 한다."""

    def __init__(self, model, grip_open=30, grip_close=None, move_ms=1500, approach_up=15,
                 lift_pose=(90, 90, 90, 90)):
        self.m = model
        self.grip_open = grip_open
        self.grip_close = model.j6 if grip_close is None else grip_close
        self.move_ms = move_ms
        self.approach_up = approach_up          # 내려가기 전에 J2를 이만큼 세워서 위에서 접근
        self.lift_pose = list(lift_pose)        # 집은 뒤 들어 올리는 자세 [J2, J3, J4, J5] (J1은 그대로)
        try:
            from Arm_Lib import Arm_Device
            self.arm = Arm_Device()
        except Exception as e:
            print("※ Arm_Lib을 쓸 수 없어요 (움직이지 않고 값만 보여 줘요):", e)
            self.arm = None
        self.log = []

    def _write(self, joints, ms):
        import time
        j = [int(round(x)) for x in joints]
        self.log.append(j)
        if self.arm is not None:
            self.arm.Arm_serial_set_torque(1)
            self.arm.Arm_serial_servo_write6_array(j, int(ms))
            time.sleep(ms / 1000.0 + 0.2)
        return j

    def move_to(self, u, v, grasp=False):
        """(u, v) 위로 접근 → 내려가기 (→ grasp=True면 집고 들어 올리기). 실행한 자세 목록을 돌려준다."""
        j, info = self.m.predict(u, v)
        if not info["in_range"]:
            raise ValueError("시연 범위 밖이에요 (d=%.0f px, 시연 범위 %.0f~%.0f px). 그 근처를 시연해서 추가하세요."
                             % (info["d_px"], self.m.d_sorted[0], self.m.d_sorted[-1]))
        steps = []
        approach = list(j)
        approach[1] = min(approach[1] + self.approach_up, 180)      # J2를 세워서 위쪽에서 접근
        approach[5] = self.grip_open
        steps.append(("접근 (위쪽)", self._write(approach, self.move_ms)))
        target = list(j)
        target[5] = self.grip_open
        steps.append(("내려가기", self._write(target, self.move_ms // 2 + 300)))
        if grasp:
            target[5] = self.grip_close
            steps.append(("집기", self._write(target, 600)))
            lift = [target[0]] + self.lift_pose + [self.grip_close]
            steps.append(("들어 올리기", self._write(lift, self.move_ms)))
        return steps, info

    def go(self, pose, ms=None):
        return self._write(pose, ms or self.move_ms)
