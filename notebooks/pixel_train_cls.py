"""클래스(물체 종류)를 입력으로 받는 픽셀 → 관절 모델.

입력: 탑뷰 픽셀 (u, v) + 인식된 클래스 (best.onnx 클래스 이름)
  → 특징 [φ, d, 클래스 원-핫]  (φ, d는 pixel_train.PolarFeatures: 회전축 기준 방향 각도·거리)
  → MLP (tanh) → [J1, J2, J3, J4, J6(그리퍼 닫힘)]
- 모든 클래스가 은닉층을 같이 쓰므로 '거리 → 팔 뻗는 정도' 같은 공통 규칙은 함께 배우고,
  원-핫 입력으로 물체별 차이(높이에 따른 자세, 쥐는 세기)만 따로 배운다 → 클래스당 시연이 적어도 된다
- J1은 물체와 상관없는 기하 관계라 방향 각도 식 (교차검증에서 MLP보다 정확하면)
- J5는 시연 중앙값
- 시연이 없는 클래스가 들어오면 base_class(기본: 시연이 가장 많은 클래스)로 대신 계산하고 알려 준다

CSV(pixel_joints.csv)의 note 칸에 클래스 이름을 적어 시연한다. 한글 메모는 CLASS_ALIAS로 바꾼다.
Python 3.8+, numpy만 필요.
"""
import csv
import json
import warnings

import numpy as np

import learned_ik as li
import pixel_reach as pr
import pixel_train as pt

MODEL_FILE = "pixel_ik_cls.npz"
CLASS_ALIAS = {"종이": "a4", "a4": "a4", "A4": "a4", "우유곽": "carton", "carton": "carton", "비닐": "vinyl",
               "vinyl": "vinyl", "요구르트": "yakult", "yakult": "yakult", "요플레": "yogurt", "요거트": "yogurt", "yogurt": "yogurt"}
OUT_NAMES = ("j1", "j2", "j3", "j4", "j6")
OUT_COLS = [0, 1, 2, 3, 5]                    # J 배열에서 출력으로 쓰는 열


def load_classes(path=pr.CSV_FILE, alias=None, keep=None):
    """CSV → (U [N,2], J [N,6], C [N] 클래스 이름). note가 비어 있는 행은 건너뛴다.
    alias: 메모 → 클래스 이름 (없는 메모는 그대로 클래스 이름으로). keep: 이 클래스들만."""
    alias = CLASS_ALIAS if alias is None else alias
    U, J, C = [], [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            note = (r.get("note") or "").strip()
            if not note:
                continue
            c = alias.get(note, note)
            if keep is not None and c not in keep:
                continue
            try:
                U.append([float(r["u"]), float(r["v"])])
                J.append([float(r["j%d" % i]) for i in range(1, 7)])
            except (ValueError, KeyError, TypeError):
                continue
            C.append(c)
    return np.array(U), np.array(J), np.array(C)


def onehot(C, classes):
    idx = {c: i for i, c in enumerate(classes)}
    M = np.zeros((len(C), len(classes)))
    for n, c in enumerate(C):
        if c in idx:
            M[n, idx[c]] = 1.0
    return M


def design(feat, U, C, classes):
    return np.c_[feat(U), onehot(C, classes)]


# ---------------------------------------------------------------------------
# 비교용 모델
# ---------------------------------------------------------------------------
class LinearClassInput:
    """선형 회귀: [1, φ, d, 원-핫] → 출력 (클래스는 출력에 일정한 차이만 더함)."""

    def __init__(self, lam=1e-2):
        self.lam = lam

    def fit(self, X, Y):
        self.mu, self.sd = X[:, :2].mean(0), X[:, :2].std(0) + 1e-9
        A = self._A(X)
        self.W = np.linalg.solve(A.T @ A + self.lam * np.eye(A.shape[1]), A.T @ Y)
        return self

    def _A(self, X):
        return np.c_[np.ones(len(X)), (X[:, :2] - self.mu) / self.sd, X[:, 2:]]

    def predict(self, X):
        return self._A(X) @ self.W


class PerClassLinear:
    """클래스마다 따로 선형 회귀 (그 클래스 시연이 min_n개 미만이면 전체 데이터 모델 사용)."""

    def __init__(self, min_n=4):
        self.min_n = min_n

    def fit(self, X, Y):
        self.all = pt.PolyRidge(1).fit(X[:, :2], Y)
        self.per = {}
        for k in range(X.shape[1] - 2):
            m = X[:, 2 + k] > 0.5
            if m.sum() >= self.min_n:
                self.per[k] = pt.PolyRidge(1).fit(X[m, :2], Y[m])
        return self

    def predict(self, X):
        out = self.all.predict(X[:, :2])
        for k, mdl in self.per.items():
            m = X[:, 2 + k] > 0.5
            if m.any():
                out[m] = mdl.predict(X[m, :2])
        return out


def make_models(mlp_kw=None):
    return {"클래스별 선형": PerClassLinear, "클래스 입력 선형": LinearClassInput,
            "클래스 입력 MLP": lambda: pt.MLP(**(mlp_kw or {}))}


# ---------------------------------------------------------------------------
# 평가 (클래스별로 고르게 나눈 K겹 교차검증)
# ---------------------------------------------------------------------------
def stratified_folds(C, k, seed):
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(C), int)
    for c in np.unique(C):
        idx = rng.permutation(np.where(C == c)[0])
        fold[idx] = np.arange(len(idx)) % k
    return fold


def kfold_compare(U, J, C, k=5, repeats=2, mlp_kw=None, seed=0):
    """돌려주는 값: {"overall": {모델: [J1,J2,J3,J4,J6 평균 절대오차]}, "per_class": {클래스: {모델: [...]}}}"""
    U, J, C = np.asarray(U, float), np.asarray(J, float), np.asarray(C)
    classes = sorted(set(C.tolist()))
    Y = J[:, OUT_COLS]
    names = list(make_models(mlp_kw)) + ["J1 식(방향 각도)"]
    err = {n: np.full((repeats, len(U), len(OUT_COLS)), np.nan) for n in names}
    for r in range(repeats):
        fold = stratified_folds(C, k, seed + r)
        for f in range(k):
            te, tr = fold == f, fold != f
            if not te.any():
                continue
            feat = pt.PolarFeatures.fit(U[tr], J[tr])
            Xtr, Xte = design(feat, U[tr], C[tr], classes), design(feat, U[te], C[te], classes)
            for n, mk in make_models(mlp_kw).items():
                err[n][r, te] = np.abs(mk().fit(Xtr, Y[tr]).predict(Xte) - Y[te])
            err["J1 식(방향 각도)"][r, te, 0] = np.abs(feat.j1_formula(Xte) - Y[te, 0])
    with warnings.catch_warnings():                       # J1 식은 J1 열만 있어서 나머지는 빈 평균
        warnings.simplefilter("ignore", RuntimeWarning)
        overall = {n: np.nanmean(e.reshape(-1, len(OUT_COLS)), 0) for n, e in err.items()}
        per_class = {c: {n: np.nanmean(e[:, C == c].reshape(-1, len(OUT_COLS)), 0) for n, e in err.items()}
                     for c in classes}
    return {"overall": overall, "per_class": per_class, "counts": {c: int((C == c).sum()) for c in classes}}


def format_table(res_part, title=""):
    lines = ([title] if title else []) + ["%-14s %6s %6s %6s %6s %6s" % ("모델", "J1", "J2", "J3", "J4", "그리퍼")]
    for n, e in res_part.items():
        if n.startswith("J1 식"):
            lines.append("%-14s %6.1f" % (n, e[0]))
        else:
            lines.append("%-14s %6.1f %6.1f %6.1f %6.1f %6.1f" % (n, *e))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 최종 모델
# ---------------------------------------------------------------------------
class ClassPixelIK:
    def __init__(self, feat, net, classes, counts, base_class, j1_source="formula", j5=90.0,
                 d_range=(0, 1e9), phi_range=(-180, 180), metrics=None):
        self.feat, self.net, self.classes, self.counts = feat, net, list(classes), dict(counts)
        self.base_class, self.j1_source, self.j5 = base_class, j1_source, float(j5)
        self.d_sorted = np.array(d_range, float)
        self.phi_range = tuple(phi_range)
        self.metrics = metrics or {}

    @classmethod
    def train(cls, U, J, C, mlp_kw=None, cv=None, base_class=None, verbose=True):
        U, J, C = np.asarray(U, float), np.asarray(J, float), np.asarray(C)
        classes = sorted(set(C.tolist()))
        counts = {c: int((C == c).sum()) for c in classes}
        base = base_class if base_class in classes else max(counts, key=counts.get)
        feat = pt.PolarFeatures.fit(U, J)
        X = design(feat, U, C, classes)
        mlp = pt.MLP(**(mlp_kw or {})).fit(X, J[:, OUT_COLS], verbose=verbose)
        mlp.net.hparams.update(inputs=["phi_deg", "d_px"] + ["cls_" + c for c in classes],
                               outputs=list(OUT_NAMES))
        j1_source = "formula"
        if cv is not None and cv["overall"]["클래스 입력 MLP"][0] < cv["overall"]["J1 식(방향 각도)"][0]:
            j1_source = "mlp"
        F = feat(U)
        metrics = {}
        if cv is not None:
            metrics = {"overall": {k: [round(float(x), 2) for x in v] for k, v in cv["overall"].items()},
                       "per_class": {c: {k: [round(float(x), 2) for x in v] for k, v in d.items()}
                                     for c, d in cv["per_class"].items()}}
        return cls(feat, mlp.net, classes, counts, base, j1_source, np.median(J[:, 4]),
                   (F[:, 1].min(), F[:, 1].max()), (F[:, 0].min(), F[:, 0].max()), metrics)

    def resolve(self, c):
        return (c, True) if c in self.classes else (self.base_class, False)

    def predict_many(self, U, C):
        C = [self.resolve(c)[0] for c in C]
        X = design(self.feat, U, C, self.classes)
        Y = self.net.predict(X)
        if self.j1_source == "formula":
            Y[:, 0] = self.feat.j1_formula(X)
        return Y

    def in_range(self, u, v, margin_px=8, margin_deg=10):
        phi, d = self.feat([[u, v]])[0]
        return bool(self.d_sorted[0] - margin_px <= d <= self.d_sorted[1] + margin_px and
                    self.phi_range[0] - margin_deg <= phi <= self.phi_range[1] + margin_deg)

    def predict(self, u, v, cls=None):
        """→ ([J1..J6], 정보). cls가 시연에 없던 클래스면 base_class로 계산 (정보의 known=False)."""
        c, known = self.resolve(cls)
        phi, d = self.feat([[u, v]])[0]
        y = self.predict_many([[u, v]], [c])[0]
        j = [float(np.clip(x, *lim)) for x, lim in zip(list(y[:4]) + [self.j5], pr.JOINT_LIMITS)]
        j.append(float(np.clip(y[4], 0, 180)))
        info = {"d_px": float(d), "phi_deg": float(phi), "in_range": self.in_range(u, v), "cls_used": c,
                "known": known, "n_demos": self.counts.get(c, 0), "gap_px": 0.0, "blended": False,
                "nearest_sample_d": float(d)}
        return j, info

    def summary(self):
        return ("클래스 입력 모델 | 클래스(시연 수) %s | 기본 클래스 %s | MLP %s, 파라미터 %d개 | J1: %s | d %.0f~%.0f px"
                % (", ".join("%s(%d)" % (c, self.counts[c]) for c in self.classes), self.base_class,
                   list(self.net.hidden), self.net.n_params(),
                   "방향 각도 식" if self.j1_source == "formula" else "MLP", *self.d_sorted))

    def save(self, path=MODEL_FILE):
        n = self.net
        arrs = {}
        for i, (W, b) in enumerate(n.params):
            arrs["W%d" % i], arrs["b%d" % i] = W, b
        meta = dict(feat=[self.feat.u0, self.feat.v0, self.feat.a, self.feat.b], j1_source=self.j1_source,
                    j5=self.j5, j6=float(n.y_mean[4]), d_range=list(map(float, self.d_sorted)),
                    phi_range=list(map(float, self.phi_range)), classes=self.classes, counts=self.counts,
                    base_class=self.base_class, outputs=list(OUT_NAMES), hparams=n.hparams,
                    cv_mae_deg=self.metrics)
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
        return cls(pt.PolarFeatures(*meta["feat"]), net, meta["classes"], meta["counts"], meta["base_class"],
                   meta["j1_source"], meta["j5"], meta["d_range"], meta["phi_range"], meta["cv_mae_deg"])
