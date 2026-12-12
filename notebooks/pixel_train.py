"""탑뷰 픽셀 좌표 (u, v) → 관절값 (J1~J4) 예측 모델 학습 (pixel_joints.csv 시연 데이터).

전처리 (특징 만들기)
- 화면에서 로봇 회전축 위치 (u0, v0)를 데이터로 찾는다 (pixel_reach.PixelReach._fit_j1).
- 픽셀 (u, v) → 극좌표 특징 (φ: 회전축 기준 방향 각도[도], d: 회전축에서의 거리[px]).
  로봇은 J1 중심으로 회전 대칭이라 φ는 주로 J1, d는 주로 J2~J4를 정한다.

모델
- MLP: 입력 2 (φ, d) → 은닉층 (tanh) → 출력 4 (J1~J4), numpy만으로 학습 (learned_ik.MLPIK 재사용)
- 비교 기준: 선형 회귀, 2차 다항 회귀 (릿지), 가장 가까운 시연 (d 기준)
- J1은 교차검증에서 '방향 각도 식'이 더 정확하면 식을 쓰고, 아니면 MLP 값을 쓴다 (j1_source).
- J5는 시연 중앙값으로 고정, J6(그리퍼 닫힘)도 시연 중앙값.

Python 3.8+, numpy만 필요 (그래프는 matplotlib 있으면).
"""
import json
import math

import numpy as np

import learned_ik as li
import pixel_reach as pr

MODEL_FILE = "pixel_ik_model.npz"
OUT_JOINTS = ("j1", "j2", "j3", "j4")


# ---------------------------------------------------------------------------
# 특징
# ---------------------------------------------------------------------------
class PolarFeatures:
    """픽셀 (u, v) → (φ 도, d px). 회전축 화면 위치와 J1 식은 학습 데이터로 맞춘다."""

    def __init__(self, u0, v0, a, b):
        self.u0, self.v0, self.a, self.b = float(u0), float(v0), float(a), float(b)

    @classmethod
    def fit(cls, U, J):
        u0, v0, a, b, _ = pr.PixelReach._fit_j1(np.asarray(U, float), np.asarray(J, float)[:, 0])
        return cls(u0, v0, a, b)

    def __call__(self, U):
        U = np.asarray(U, float).reshape(-1, 2)
        phi = np.degrees(np.arctan2(self.u0 - U[:, 0], self.v0 - U[:, 1]))
        d = np.hypot(U[:, 0] - self.u0, U[:, 1] - self.v0)
        return np.c_[phi, d]

    def j1_formula(self, X):
        return self.a * np.asarray(X, float)[:, 0] + self.b


def same_distance_disagreement(U, J, feat, tol_px=5.0):
    """회전축 거리 d가 tol_px 이내로 같은 시연 쌍끼리 J2~J4가 평균 몇 도 다른지 = 데이터 자체의 흔들림.
    어떤 모델도 이보다 크게 좋아지기 어렵다 (사람이 같은 자리를 다른 자세로 맞춘 것)."""
    d = feat(U)[:, 1]
    P = [np.abs(J[i, 1:4] - J[k, 1:4]) for i in range(len(d)) for k in range(i + 1, len(d))
         if abs(d[i] - d[k]) < tol_px]
    return (np.array(P).mean(0) if P else np.full(3, np.nan)), len(P)


# ---------------------------------------------------------------------------
# 모델들 (모두 fit(X, Y) / predict(X), X = [φ, d])
# ---------------------------------------------------------------------------
class PolyRidge:
    def __init__(self, degree=1, lam=1e-3):
        self.degree, self.lam = degree, lam

    def _design(self, X):
        Z = (np.asarray(X, float) - self.mu) / self.sd
        cols = [np.ones(len(Z))]
        for i in range(1, self.degree + 1):
            for a in range(i + 1):
                cols.append(Z[:, 0] ** (i - a) * Z[:, 1] ** a)
        return np.column_stack(cols)

    def fit(self, X, Y):
        X = np.asarray(X, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        A = self._design(X)
        self.W = np.linalg.solve(A.T @ A + self.lam * np.eye(A.shape[1]), A.T @ np.asarray(Y, float))
        return self

    def predict(self, X):
        return self._design(X) @ self.W


class NearestDemo:
    """J2~J4: d가 가장 가까운 시연 자세, J1: 가장 가까운 (φ, d) 시연 값."""

    def fit(self, X, Y):
        self.X, self.Y = np.asarray(X, float), np.asarray(Y, float)
        return self

    def predict(self, X):
        out = []
        for phi, d in np.asarray(X, float):
            y = self.Y[np.argmin(np.abs(self.X[:, 1] - d))].copy()
            y[0] = self.Y[np.argmin(np.hypot(self.X[:, 0] - phi, (self.X[:, 1] - d) * 0.3)), 0]
            out.append(y)
        return np.array(out)


class MLP:
    """learned_ik.MLPIK 감싸기: 학습 데이터 일부를 검증용으로 떼어 조기 종료."""

    def __init__(self, hidden=(32, 32), lr=3e-3, weight_decay=1e-2, epochs=4000, patience=400,
                 val_frac=0.15, seed=0):
        self.kw = dict(hidden=tuple(hidden), lr=lr, weight_decay=weight_decay, epochs=epochs,
                       patience=patience, val_frac=val_frac, seed=seed)
        self.net = None

    def fit(self, X, Y, verbose=False):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        k = self.kw
        n = len(X)
        idx = np.random.default_rng(k["seed"]).permutation(n)
        nv = max(2, int(round(n * k["val_frac"]))) if k["val_frac"] > 0 else 0
        va, tr = idx[:nv], idx[nv:]
        self.net = li.MLPIK(hidden=k["hidden"], seed=k["seed"])
        self.net.fit(X[tr], Y[tr], X[va] if nv else None, Y[va] if nv else None, epochs=k["epochs"],
                     lr=k["lr"], weight_decay=k["weight_decay"], patience=k["patience"], verbose=verbose)
        self.net.hparams.update(inputs=["phi_deg", "d_px"], outputs=list(OUT_JOINTS))
        return self

    def predict(self, X):
        return self.net.predict(X)


def make_models(mlp_kw=None):
    return {"선형 회귀": lambda: PolyRidge(1), "2차 다항 회귀": lambda: PolyRidge(2),
            "가장 가까운 시연": NearestDemo, "MLP": lambda: MLP(**(mlp_kw or {}))}


# ---------------------------------------------------------------------------
# 평가
# ---------------------------------------------------------------------------
def kfold_compare(U, J, k=5, repeats=2, mlp_kw=None, seed=0):
    """K겹 교차검증 (특징 추출도 각 fold의 학습 데이터로만 맞춤 → 정보 누설 없음).

    돌려주는 값: {모델이름: 관절별 평균 절대오차 [4]} + "J1 식": J1 오차.
    """
    U, J = np.asarray(U, float), np.asarray(J, float)
    names = list(make_models(mlp_kw))
    errs = {n: [] for n in names}
    errs["J1 식(방향 각도)"] = []
    for r in range(repeats):
        idx = np.random.default_rng(seed + r).permutation(len(U))
        for te in np.array_split(idx, k):
            tr = np.setdiff1d(idx, te)
            feat = PolarFeatures.fit(U[tr], J[tr])
            Xtr, Xte = feat(U[tr]), feat(U[te])
            for n, mk in make_models(mlp_kw).items():
                errs[n].append(np.abs(mk().fit(Xtr, J[tr, :4]).predict(Xte) - J[te, :4]))
            errs["J1 식(방향 각도)"].append(np.abs(feat.j1_formula(Xte) - J[te, 0])[:, None])
    return {n: np.vstack(e).mean(0) for n, e in errs.items()}


def format_table(res):
    lines = ["%-14s %6s %6s %6s %6s %8s" % ("모델", "J1", "J2", "J3", "J4", "J2~J4평균")]
    for n, e in res.items():
        if len(e) == 4:
            lines.append("%-14s %6.1f %6.1f %6.1f %6.1f %8.1f" % (n, *e, e[1:].mean()))
        else:
            lines.append("%-14s %6.1f" % (n, e[0]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 최종 모델 (저장 / 불러오기 / 팔 이동용 predict)
# ---------------------------------------------------------------------------
class PixelIKModel:
    """학습된 픽셀→관절 모델. pixel_reach.ArmMover에 그대로 넣어 쓸 수 있다 (predict(u, v) → (관절, 정보))."""

    def __init__(self, feat, net, j1_source="formula", j5=90.0, j6=160.0, d_range=(0, 1e9),
                 phi_range=(-180, 180), metrics=None):
        self.feat, self.net, self.j1_source = feat, net, j1_source
        self.j5, self.j6 = float(j5), float(j6)
        self.d_sorted = np.array(d_range, float)          # ArmMover가 범위 메시지에 쓰는 이름
        self.phi_range = tuple(phi_range)
        self.metrics = metrics or {}

    @classmethod
    def train(cls, U, J, mlp_kw=None, cv=None, verbose=True):
        """전체 데이터로 학습. cv(kfold_compare 결과)를 주면 J1을 식/MLP 중 더 정확한 쪽으로 고른다."""
        U, J = np.asarray(U, float), np.asarray(J, float)
        feat = PolarFeatures.fit(U, J)
        X = feat(U)
        mlp = MLP(**(mlp_kw or {})).fit(X, J[:, :4], verbose=verbose)
        j1_source = "formula"
        if cv is not None and cv["MLP"][0] < cv["J1 식(방향 각도)"][0]:
            j1_source = "mlp"
        return cls(feat, mlp.net, j1_source, np.median(J[:, 4]), np.median(J[:, 5]),
                   (X[:, 1].min(), X[:, 1].max()), (X[:, 0].min(), X[:, 0].max()),
                   {k: [round(float(x), 2) for x in v] for k, v in (cv or {}).items()})

    def predict_many(self, U):
        X = self.feat(U)
        Y = self.net.predict(X)
        if self.j1_source == "formula":
            Y[:, 0] = self.feat.j1_formula(X)
        return Y

    def in_range(self, u, v, margin_px=8, margin_deg=10):
        phi, d = self.feat([[u, v]])[0]
        return bool(self.d_sorted[0] - margin_px <= d <= self.d_sorted[1] + margin_px and
                    self.phi_range[0] - margin_deg <= phi <= self.phi_range[1] + margin_deg)

    def predict(self, u, v):
        phi, d = self.feat([[u, v]])[0]
        y = self.predict_many([[u, v]])[0]
        j = [float(np.clip(x, *lim)) for x, lim in zip(list(y) + [self.j5], pr.JOINT_LIMITS)] + [self.j6]
        info = {"d_px": float(d), "phi_deg": float(phi), "in_range": self.in_range(u, v),
                "gap_px": 0.0, "blended": False, "nearest_sample_d": float(d)}
        return j, info

    def summary(self):
        return ("학습 모델 | 회전축 (%.0f, %.0f) | MLP %s, 파라미터 %d개 | J1: %s | d 범위 %.0f~%.0f px"
                % (self.feat.u0, self.feat.v0, list(self.net.hidden), self.net.n_params(),
                   "방향 각도 식" if self.j1_source == "formula" else "MLP", *self.d_sorted))

    # --- 저장 ---
    def save(self, path=MODEL_FILE):
        n = self.net
        arrs = {}
        for i, (W, b) in enumerate(n.params):
            arrs["W%d" % i], arrs["b%d" % i] = W, b
        meta = dict(feat=[self.feat.u0, self.feat.v0, self.feat.a, self.feat.b], j1_source=self.j1_source,
                    j5=self.j5, j6=self.j6, d_range=list(map(float, self.d_sorted)),
                    phi_range=list(map(float, self.phi_range)), hparams=n.hparams, cv_mae_deg=self.metrics)
        np.savez(path, x_mean=n.x_mean, x_std=n.x_std, y_mean=n.y_mean, y_std=n.y_std, x_min=n.x_min,
                 x_max=n.x_max, hidden=np.array(n.hidden), meta=json.dumps(meta, ensure_ascii=False), **arrs)
        return path

    @classmethod
    def load(cls, path=MODEL_FILE):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        net = li.MLPIK(hidden=tuple(int(h) for h in d["hidden"]))
        net.params = [[d["W%d" % i], d["b%d" % i]] for i in range(len(net.hidden) + 1)]
        for k in ("x_mean", "x_std", "y_mean", "y_std", "x_min", "x_max"):
            setattr(net, k, d[k])
        net.hparams = meta["hparams"]
        return cls(PolarFeatures(*meta["feat"]), net, meta["j1_source"], meta["j5"], meta["j6"],
                   meta["d_range"], meta["phi_range"], meta["cv_mae_deg"])
