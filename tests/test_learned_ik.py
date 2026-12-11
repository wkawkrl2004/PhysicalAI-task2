"""learned_ik.py 테스트 (가상 팔의 시연 데이터로)."""
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
import learned_ik as lik  # noqa: E402


def fake_arm(r, th):
    """가상의 '정답' 관절: 평면 2링크 + 손목으로 바닥의 (r)를 향하는 부드러운 함수."""
    a, b, h = 10.5, 10.5, 12.0                    # 상완, 전완, 손목에서 집는 높이까지
    d = min(math.hypot(r, h), a + b - 0.1)
    c3 = (d * d - a * a - b * b) / (2 * a * b)
    q3 = math.acos(max(-1, min(1, c3)))
    q2 = math.atan2(h, r) + math.atan2(b * math.sin(q3), a + b * math.cos(q3))
    j2 = 90 + math.degrees(q2) * 0.6
    j3 = math.degrees(q3) * 0.8
    j4 = 180 - j2 - j3 * 0.5
    return [90 + th, j2, j3, max(0, min(180, j4)), 90 + 0.2 * th]


def make_data(n, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.uniform(10, 32, n)
    t = rng.uniform(-75, 75, n)
    X = np.c_[r, t]
    Y = np.array([fake_arm(a, b) for a, b in X]) + rng.normal(0, noise, (n, 5))
    return X, Y


def test_gradient_check():
    m = lik.MLPIK(hidden=(5, 4), seed=1)
    m._init(2, 3)
    X = np.random.default_rng(0).normal(size=(6, 2))
    Y = np.random.default_rng(1).normal(size=(6, 3))
    loss, grads = m._loss_grad(X, Y, 0.0)
    W = m.params[0][0]
    eps = 1e-6
    W[0, 0] += eps
    lp, _ = m._loss_grad(X, Y, 0.0)
    W[0, 0] -= 2 * eps
    lm, _ = m._loss_grad(X, Y, 0.0)
    W[0, 0] += eps
    assert abs((lp - lm) / (2 * eps) - grads[0][0][0, 0]) < 1e-5


def test_fit_and_beats_or_matches_interp():
    X, Y = make_data(80)
    Xt, Yt = make_data(200, noise=0.0, seed=5)
    m = lik.MLPIK().fit(X[:64], Y[:64], X[64:], Y[64:], epochs=3000, verbose=False)
    e_mlp = np.abs(m.predict(Xt) - Yt).mean()
    e_int = np.abs(lik.InterpIK(X, Y).predict(Xt) - Yt).mean()
    print("MLP %.2f deg, interp %.2f deg" % (e_mlp, e_int))
    assert e_mlp < 3.0 and e_mlp < e_int * 1.2


def test_kfold_compare():
    X, Y = make_data(60)
    res = lik.kfold_compare(X, Y, k=4, epochs=1500)
    assert res["mlp"].shape == (5,) and res["mlp_all"] < 5 and res["interp_all"] > 0


def test_csv_roundtrip_and_grasp_ik():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ik.csv")
        X, Y = make_data(40)
        for (r, t), j in zip(X, Y):
            lik.append_sample(r, t, list(j) + [30], cls="vinyl", path=p)
        lik.append_sample(20, 0, [90, 90, 90, 90, 90, 30], path=p)
        assert lik.delete_last(p)
        X2, Y2, rows = lik.load_samples(p)
        assert len(X2) == 40 and np.allclose(X2, np.round(X, 2), atol=0.01) and rows[0]["cls"] == "vinyl"
        m = lik.MLPIK().fit(X2, Y2, epochs=1500, verbose=False)
        mp = os.path.join(d, "ik.npz")
        m.save(mp)
        m2 = lik.MLPIK.load(mp)
        assert np.allclose(m.predict([[20, 10]]), m2.predict([[20, 10]]))
        assert m2.hparams["optimizer"] == "Adam" and m2.n_params() == 2 * 64 + 64 + 64 * 64 + 64 + 64 * 5 + 5
        g = lik.GraspIK(mp, p)
        j, how = g.predict(20, 10)
        assert how == "mlp" and len(j) == 5
        j, how = g.predict(60, 10)                      # 시연 범위 밖 → 보간
        assert how == "interp"


def test_onnx_export_if_available():
    try:
        import onnx  # noqa: F401
        import onnxruntime as ort
    except ImportError:
        print("onnx 없음: 건너뜀")
        return
    X, Y = make_data(40)
    m = lik.MLPIK().fit(X, Y, epochs=500, verbose=False)
    with tempfile.TemporaryDirectory() as d:
        p = m.export_onnx(os.path.join(d, "ik.onnx"))
        out = ort.InferenceSession(p).run(None, {"rtheta": np.array([[20, 10]], np.float32)})[0]
        assert np.allclose(out, m.predict([[20, 10]]), atol=1e-3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
