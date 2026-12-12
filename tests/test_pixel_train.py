import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
import pixel_reach as pr  # noqa: E402
import pixel_train as pt  # noqa: E402


def synth(n=40, seed=0):
    """회전축 (300, 330), J1 = φ + 90, J2~J4는 d의 매끄러운 함수인 가짜 시연."""
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-60, 60, n)
    d = rng.uniform(100, 250, n)
    U = np.c_[300 - d * np.sin(np.radians(phi)), 330 - d * np.cos(np.radians(phi))]
    J = np.c_[phi + 90, 120 - 0.4 * d, 0.2 * d, 40 + 0.05 * d, np.full(n, 90), np.full(n, 160)]
    return U, J


def test_features_find_base():
    U, J = synth()
    f = pt.PolarFeatures.fit(U, J)
    assert abs(f.u0 - 300) <= 2 and abs(f.v0 - 330) <= 2
    X = f(U)
    assert np.abs(f.j1_formula(X) - J[:, 0]).mean() < 1.0


def test_kfold_and_train_save_load(tmp_path):
    U, J = synth()
    cv = pt.kfold_compare(U, J, k=4, repeats=1, mlp_kw=dict(epochs=800, patience=200))
    assert set(cv) >= {"선형 회귀", "MLP", "J1 식(방향 각도)"}
    assert cv["선형 회귀"][1:].mean() < 3.0
    m = pt.PixelIKModel.train(U, J, mlp_kw=dict(epochs=1500, patience=300), cv=cv, verbose=False)
    p = m.save(str(tmp_path / "m.npz"))
    m2 = pt.PixelIKModel.load(p)
    j1, _ = m.predict(*U[0])
    j2, info = m2.predict(*U[0])
    assert np.allclose(j1, j2)
    assert info["in_range"] and len(j2) == 6
    assert abs(j2[0] - J[0, 0]) < 3 and abs(j2[1] - J[0, 1]) < 8
    assert not m2.in_range(300, 330 - 400)


def test_works_with_arm_mover(tmp_path):
    U, J = synth()
    m = pt.PixelIKModel.train(U, J, mlp_kw=dict(epochs=500, patience=200), verbose=False)
    mover = pr.ArmMover(m)
    steps, info = mover.move_to(*U[3], grasp=True)
    assert [s[0] for s in steps] == ["접근 (위쪽)", "내려가기", "집기", "들어 올리기"]


def test_pixel_goto_matches_training_model(tmp_path):
    import pixel_goto as pg
    U, J = synth()
    m = pt.PixelIKModel.train(U, J, mlp_kw=dict(epochs=500, patience=200), verbose=False)
    p = m.save(str(tmp_path / "m.npz"))
    ik = pg.PixelIK(p)
    for u, v in U[:5]:
        a, _ = m.predict(u, v)
        b, phi, d = ik.predict(u, v)
        assert np.allclose(a, b, atol=1e-6)
        assert ik.in_range(u, v)
    assert not ik.in_range(300, -100)
    steps = pg.Arm().goto(b, grasp=True)
    assert len(steps) == 4 and steps[0][1][5] == 30
