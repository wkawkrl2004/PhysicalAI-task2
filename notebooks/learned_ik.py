"""학습형 역기구학: 물체 위치 (r, θ) → 집는 자세의 관절 각도 (J1~J5).

- 데이터: 사람이 팔을 손으로 맞춰 시연한 (r, θ, 관절값) 기록 (ik_data.csv)
- 모델: 작은 MLP (입력 2 → 은닉 64 → 64 → 출력 5, tanh). numpy만으로 학습·실행한다
  (라즈베리파이에 PyTorch가 없어도 된다). onnx 패키지가 있으면 ONNX로도 내보낼 수 있다.
- 비교 기준(baseline): 같은 데이터의 보간 (가까운 시연점 K개 역거리 가중 평균)
- 안전장치: 시연한 범위 밖 입력이거나 결과가 관절 범위를 벗어나면 보간 값으로 대체

r: J1 축에서 물체까지 거리 (cm), θ: 로봇 앞쪽 기준 각도 (도, 왼쪽 +). top_calib.polar()와 같은 정의.
Python 3.8 이상, numpy만 필요.
"""
import csv
import json
import math
import os
import time

import numpy as np

DATA_FILE = "ik_data.csv"
MODEL_FILE = "ik_model.npz"
JOINTS = ("j1", "j2", "j3", "j4", "j5")           # 학습하는 관절 (J6 그리퍼는 따로 열고 닫음)
FIELDS = ["time", "r", "theta", "x", "y", "cls", "j1", "j2", "j3", "j4", "j5", "j6", "note"]
JOINT_LIMITS = {"j1": (0, 180), "j2": (0, 180), "j3": (0, 180), "j4": (0, 180), "j5": (0, 270)}


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def append_sample(r, theta, joints, x=None, y=None, cls="", note="", path=DATA_FILE):
    """시연 한 개를 CSV에 추가한다. joints는 [j1..j6] (j6 없으면 빈칸)."""
    new = not os.path.exists(path)
    j = list(joints) + [None] * (6 - len(joints))
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        w.writerow(["%.3f" % time.time(), "%.2f" % r, "%.2f" % theta,
                    "" if x is None else "%.2f" % x, "" if y is None else "%.2f" % y, cls] +
                   ["" if v is None else "%g" % v for v in j[:6]] + [note])


def load_samples(path=DATA_FILE):
    """CSV → (X [N,2]: r, θ / Y [N,5]: j1..j5, 원본 행 목록). 관절값이 빈 행은 뺀다."""
    rows, X, Y = [], [], []
    if not os.path.exists(path):
        return np.zeros((0, 2)), np.zeros((0, len(JOINTS))), rows
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                xr = [float(row["r"]), float(row["theta"])]
                yr = [float(row[k]) for k in JOINTS]
            except (ValueError, KeyError, TypeError):
                continue
            rows.append(row)
            X.append(xr)
            Y.append(yr)
    return np.array(X, float), np.array(Y, float), rows


def delete_last(path=DATA_FILE):
    """마지막 시연 한 개를 지운다."""
    if not os.path.exists(path):
        return False
    lines = open(path).read().splitlines()
    if len(lines) <= 1:
        return False
    with open(path, "w") as f:
        f.write("\n".join(lines[:-1]) + "\n")
    return True


def features(X):
    """(r, θ) → 신경망 입력 [N, 입력 수]. θ는 sin/cos 대신 그대로 쓰되, 아래 정규화로 범위를 맞춘다.
    입력이 2개보다 많아도 된다 (예: pixel_train의 φ, d + 클래스 원-핫)."""
    X = np.asarray(X, float)
    return X.reshape(1, -1) if X.ndim == 1 else X


# ---------------------------------------------------------------------------
# 비교 기준: 보간 (역거리 가중, K개 이웃)
# ---------------------------------------------------------------------------
class InterpIK:
    def __init__(self, X, Y, k=4, theta_scale=0.3):
        """theta_scale: 각도 1도를 몇 cm로 볼지 (거리 계산용). 0.3이면 r=17cm에서 호 길이와 비슷."""
        self.X, self.Y, self.k, self.ts = np.asarray(X, float), np.asarray(Y, float), k, theta_scale

    def predict(self, X):
        X = features(X)
        out = []
        for r, th in X:
            d = np.hypot(self.X[:, 0] - r, (self.X[:, 1] - th) * self.ts)
            idx = np.argsort(d)[:self.k]
            if d[idx[0]] < 1e-6:
                out.append(self.Y[idx[0]])
                continue
            w = 1.0 / d[idx] ** 2
            out.append((self.Y[idx] * w[:, None]).sum(0) / w.sum())
        return np.array(out)


# ---------------------------------------------------------------------------
# MLP (numpy)
# ---------------------------------------------------------------------------
class MLPIK:
    def __init__(self, hidden=(64, 64), seed=0):
        self.hidden = tuple(hidden)
        self.rng = np.random.default_rng(seed)
        self.params = None
        self.x_mean = self.x_std = self.y_mean = self.y_std = None
        self.x_min = self.x_max = None
        self.history = {"train": [], "val": []}
        self.hparams = {}

    # --- 내부 ---
    def _init(self, n_in, n_out):
        sizes = (n_in,) + self.hidden + (n_out,)
        self.params = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            W = self.rng.normal(0, math.sqrt(1.0 / a), (a, b))       # tanh에 맞는 초기화
            self.params.append([W, np.zeros(b)])

    def _forward(self, Xn, keep=False):
        acts = [Xn]
        h = Xn
        for i, (W, b) in enumerate(self.params):
            z = h @ W + b
            h = np.tanh(z) if i < len(self.params) - 1 else z
            acts.append(h)
        return (h, acts) if keep else h

    def _loss_grad(self, Xn, Yn, weight_decay):
        P, acts = self._forward(Xn, keep=True)
        n = len(Xn)
        diff = P - Yn
        loss = float((diff ** 2).mean())
        grads = []
        delta = 2.0 * diff / (n * Yn.shape[1])
        for i in range(len(self.params) - 1, -1, -1):
            W, b = self.params[i]
            gW = acts[i].T @ delta + weight_decay * W
            gb = delta.sum(0)
            grads.append((gW, gb))
            if i > 0:
                delta = (delta @ W.T) * (1.0 - acts[i] ** 2)
        return loss, grads[::-1]

    # --- 학습 ---
    def fit(self, X, Y, X_val=None, Y_val=None, epochs=3000, lr=1e-3, weight_decay=1e-4,
            patience=500, verbose=True):
        X, Y = features(X), np.asarray(Y, float)
        self.x_mean, self.x_std = X.mean(0), X.std(0) + 1e-6
        self.y_mean, self.y_std = Y.mean(0), Y.std(0) + 1e-6
        self.x_min, self.x_max = X.min(0), X.max(0)
        Xn, Yn = (X - self.x_mean) / self.x_std, (Y - self.y_mean) / self.y_std
        has_val = X_val is not None and len(X_val) > 0
        if has_val:
            Xv = (features(X_val) - self.x_mean) / self.x_std
            Yv = (np.asarray(Y_val, float) - self.y_mean) / self.y_std
        self._init(X.shape[1], Y.shape[1])
        m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in self.params]
        v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in self.params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        best, best_params, wait = float("inf"), None, 0
        self.hparams = dict(model="MLP", inputs=["r", "theta"], outputs=list(JOINTS),
                            hidden=list(self.hidden), activation="tanh", loss="MSE (정규화된 관절값)",
                            optimizer="Adam", lr=lr, betas=[b1, b2], weight_decay=weight_decay,
                            epochs=epochs, patience=patience, batch="full", n_train=int(len(X)),
                            n_val=int(len(X_val)) if has_val else 0)
        for ep in range(1, epochs + 1):
            loss, grads = self._loss_grad(Xn, Yn, weight_decay)
            for i, (gW, gb) in enumerate(grads):                    # Adam
                for j, g in enumerate((gW, gb)):
                    m[i][j] = b1 * m[i][j] + (1 - b1) * g
                    v[i][j] = b2 * v[i][j] + (1 - b2) * g * g
                    mh, vh = m[i][j] / (1 - b1 ** ep), v[i][j] / (1 - b2 ** ep)
                    self.params[i][j] = self.params[i][j] - lr * mh / (np.sqrt(vh) + eps)
            self.history["train"].append(loss)
            if has_val:
                vl = float(((self._forward(Xv) - Yv) ** 2).mean())
                self.history["val"].append(vl)
                if vl < best - 1e-6:
                    best, wait = vl, 0
                    best_params = [[W.copy(), b.copy()] for W, b in self.params]
                else:
                    wait += 1
                    if wait >= patience:
                        if verbose:
                            print("검증 손실이 %d epoch 동안 안 줄어서 %d epoch에서 멈춤" % (patience, ep))
                        break
            if verbose and (ep == 1 or ep % 500 == 0):
                print("epoch %5d  train %.4f%s" % (ep, loss, "  val %.4f" % self.history["val"][-1] if has_val else ""))
        if best_params is not None:
            self.params = best_params
        self.hparams["epochs_run"] = len(self.history["train"])
        return self

    # --- 사용 ---
    def predict(self, X):
        Xn = (features(X) - self.x_mean) / self.x_std
        return self._forward(Xn) * self.y_std + self.y_mean

    def in_range(self, r, theta, margin_r=2.0, margin_t=5.0):
        """시연한 범위 안의 입력인지 (밖이면 외삽이라 믿기 어렵다)."""
        return (self.x_min[0] - margin_r <= r <= self.x_max[0] + margin_r and
                self.x_min[1] - margin_t <= theta <= self.x_max[1] + margin_t)

    def n_params(self):
        return int(sum(W.size + b.size for W, b in self.params))

    # --- 저장 ---
    def save(self, path=MODEL_FILE):
        arrs = {}
        for i, (W, b) in enumerate(self.params):
            arrs["W%d" % i], arrs["b%d" % i] = W, b
        np.savez(path, x_mean=self.x_mean, x_std=self.x_std, y_mean=self.y_mean, y_std=self.y_std,
                 x_min=self.x_min, x_max=self.x_max, hidden=np.array(self.hidden),
                 hparams=json.dumps(self.hparams, ensure_ascii=False), **arrs)
        return path

    @classmethod
    def load(cls, path=MODEL_FILE):
        d = np.load(path, allow_pickle=False)
        m = cls(hidden=tuple(int(h) for h in d["hidden"]))
        n = len(m.hidden) + 1
        m.params = [[d["W%d" % i], d["b%d" % i]] for i in range(n)]
        for k in ("x_mean", "x_std", "y_mean", "y_std", "x_min", "x_max"):
            setattr(m, k, d[k])
        m.hparams = json.loads(str(d["hparams"]))
        return m

    def export_onnx(self, path="ik_model.onnx"):
        """onnx 패키지가 있으면 ONNX로 내보낸다 (입력: 'rtheta' [N,2] 원래 단위, 출력: 'joints' [N,5] 도)."""
        import onnx
        from onnx import helper, TensorProto, numpy_helper
        nodes, inits = [], []

        def const(name, arr):
            inits.append(numpy_helper.from_array(np.asarray(arr, np.float32), name))
            return name

        nodes.append(helper.make_node("Sub", ["rtheta", const("x_mean", self.x_mean)], ["xs"]))
        nodes.append(helper.make_node("Div", ["xs", const("x_std", self.x_std)], ["h0"]))
        h = "h0"
        for i, (W, b) in enumerate(self.params):
            nodes.append(helper.make_node("MatMul", [h, const("W%d" % i, W)], ["mm%d" % i]))
            nodes.append(helper.make_node("Add", ["mm%d" % i, const("b%d" % i, b)], ["z%d" % i]))
            if i < len(self.params) - 1:
                nodes.append(helper.make_node("Tanh", ["z%d" % i], ["h%d" % (i + 1)]))
                h = "h%d" % (i + 1)
            else:
                h = "z%d" % i
        nodes.append(helper.make_node("Mul", [h, const("y_std", self.y_std)], ["ys"]))
        nodes.append(helper.make_node("Add", ["ys", const("y_mean", self.y_mean)], ["joints"]))
        graph = helper.make_graph(
            nodes, "learned_ik",
            [helper.make_tensor_value_info("rtheta", TensorProto.FLOAT, [None, len(self.x_mean)])],
            [helper.make_tensor_value_info("joints", TensorProto.FLOAT, [None, len(JOINTS)])], inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        onnx.save(model, path)
        return path


# ---------------------------------------------------------------------------
# 평가
# ---------------------------------------------------------------------------
def kfold_compare(X, Y, k=5, seed=0, **fit_kw):
    """K겹 교차검증으로 MLP와 보간의 관절 오차(도)를 비교한다.

    돌려주는 값: {"mlp": 관절별 평균 절대오차, "interp": ..., "mlp_all": ..., "interp_all": ...}
    """
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    idx = np.random.default_rng(seed).permutation(len(X))
    folds = np.array_split(idx, k)
    err_m, err_i = [], []
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[g] for g in range(k) if g != f])
        m = MLPIK(seed=seed).fit(X[tr], Y[tr], verbose=False, **fit_kw)
        err_m.append(np.abs(m.predict(X[te]) - Y[te]))
        err_i.append(np.abs(InterpIK(X[tr], Y[tr]).predict(X[te]) - Y[te]))
    em, ei = np.vstack(err_m), np.vstack(err_i)
    return {"mlp": em.mean(0), "interp": ei.mean(0), "mlp_all": float(em.mean()), "interp_all": float(ei.mean()),
            "mlp_max": float(em.max()), "interp_max": float(ei.max())}


# ---------------------------------------------------------------------------
# 실행용
# ---------------------------------------------------------------------------
class GraspIK:
    """과제 코드에서 쓰는 함수 모음: 학습 모델 우선, 안 되면 보간으로 대체."""

    def __init__(self, model_path=MODEL_FILE, data_path=DATA_FILE):
        X, Y, _ = load_samples(data_path)
        self.interp = InterpIK(X, Y) if len(X) else None
        self.mlp = MLPIK.load(model_path) if os.path.exists(model_path) else None

    def predict(self, r, theta):
        """(관절 [j1..j5], 사용한 방법 "mlp"/"interp")"""
        if self.mlp is not None and self.mlp.in_range(r, theta):
            j = self.mlp.predict([[r, theta]])[0]
            ok = all(JOINT_LIMITS[k][0] - 1 <= v <= JOINT_LIMITS[k][1] + 1 for k, v in zip(JOINTS, j))
            if ok:
                return [float(np.clip(v, *JOINT_LIMITS[k])) for k, v in zip(JOINTS, j)], "mlp"
        if self.interp is None:
            raise RuntimeError("학습 모델도 시연 데이터도 없어요. ik_collect.ipynb로 데이터를 먼저 모으세요.")
        j = self.interp.predict([[r, theta]])[0]
        return [float(np.clip(v, *JOINT_LIMITS[k])) for k, v in zip(JOINTS, j)], "interp"
