"""학습한 모델(pixel_ik_model.npz)로 탑뷰 픽셀 좌표 (u, v)에 팔을 보낸다. numpy만 필요 (다른 .py 불필요).

모델 구조 (pixel_train.py로 학습)
- (u, v) → 극좌표 특징 φ = atan2(u0-u, v0-v) [도], d = |(u, v) - (u0, v0)| [px]
- MLP (tanh) → J1~J4. J1은 j1_source가 'formula'면 a·φ + b 식을 쓴다
- J5, J6(그리퍼 닫힘)은 시연 중앙값
"""
import json
import math
import time

import numpy as np

MODEL_FILE = "pixel_ik_model.npz"
JOINT_LIMITS = [(0, 180), (0, 180), (0, 180), (0, 180), (0, 270)]


class PixelIK:
    def __init__(self, path=MODEL_FILE):
        d = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(d["meta"]))
        self.u0, self.v0, self.a, self.b = self.meta["feat"]
        n = len(d["hidden"]) + 1
        self.layers = [(d["W%d" % i], d["b%d" % i]) for i in range(n)]
        self.x_mean, self.x_std = d["x_mean"], d["x_std"]
        self.y_mean, self.y_std = d["y_mean"], d["y_std"]
        self.j1_source = self.meta["j1_source"]
        self.j5, self.j6 = float(self.meta["j5"]), float(self.meta["j6"])
        self.d_range, self.phi_range = self.meta["d_range"], self.meta["phi_range"]

    def polar(self, u, v):
        phi = math.degrees(math.atan2(self.u0 - u, self.v0 - v))
        return phi, math.hypot(u - self.u0, v - self.v0)

    def in_range(self, u, v, margin_px=8, margin_deg=10):
        phi, d = self.polar(u, v)
        return (self.d_range[0] - margin_px <= d <= self.d_range[1] + margin_px and
                self.phi_range[0] - margin_deg <= phi <= self.phi_range[1] + margin_deg)

    def predict(self, u, v):
        """→ ([J1..J6], φ, d). J6는 그리퍼 닫힘 값."""
        phi, d = self.polar(u, v)
        h = (np.array([phi, d]) - self.x_mean) / self.x_std
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        y = h * self.y_std + self.y_mean
        if self.j1_source == "formula":
            y[0] = self.a * phi + self.b
        j = [float(np.clip(x, *lim)) for x, lim in zip(list(y) + [self.j5], JOINT_LIMITS)]
        return j + [self.j6], phi, d

    def summary(self):
        return ("모델: MLP %s | 회전축 화면 위치 (%.0f, %.0f) | J1: %s | 갈 수 있는 거리 d %.0f~%.0f px, 각도 %.0f~%.0f°"
                % (list(self.meta["hparams"]["hidden"]), self.u0, self.v0,
                   "방향 각도 식" if self.j1_source == "formula" else "MLP", *self.d_range, *self.phi_range))


class Arm:
    """Arm_Lib으로 팔을 움직인다. Arm_Lib이 없으면 움직이지 않고 값만 돌려준다."""

    def __init__(self, grip_open=30, move_ms=1500, approach_up=15, lift_pose=(90, 90, 90, 90)):
        self.grip_open, self.move_ms, self.approach_up = grip_open, move_ms, approach_up
        self.lift_pose = list(lift_pose)
        try:
            from Arm_Lib import Arm_Device
            self.dev = Arm_Device()
            time.sleep(0.1)
        except Exception as e:
            print("※ Arm_Lib을 쓸 수 없어요 (팔은 안 움직이고 값만 보여 줘요):", e)
            self.dev = None

    def write(self, joints, ms=None):
        ms = int(ms or self.move_ms)
        j = [int(round(x)) for x in joints]
        if self.dev is not None:
            self.dev.Arm_serial_set_torque(1)
            self.dev.Arm_serial_servo_write6_array(j, ms)
            time.sleep(ms / 1000.0 + 0.2)
        return j

    def goto(self, joints, grasp=False, grip_close=None):
        """위쪽에서 접근 → 그리퍼 연 채 내려가기 (→ grasp면 닫고 들어 올리기). [(단계, 관절), ...]"""
        steps = []
        up = list(joints)
        up[1] = min(up[1] + self.approach_up, 180)
        up[5] = self.grip_open
        steps.append(("접근 (위쪽)", self.write(up)))
        down = list(joints)
        down[5] = self.grip_open
        steps.append(("내려가기", self.write(down, self.move_ms // 2 + 300)))
        if grasp:
            down[5] = joints[5] if grip_close is None else grip_close
            steps.append(("집기", self.write(down, 600)))
            steps.append(("들어 올리기", self.write([down[0]] + self.lift_pose + [down[5]])))
        return steps
