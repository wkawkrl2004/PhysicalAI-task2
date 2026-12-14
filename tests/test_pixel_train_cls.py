import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
import pixel_goto as pg  # noqa: E402
import pixel_train_cls as pc  # noqa: E402
from test_pixel_train import synth  # noqa: E402


def make_csv(path):
    """종이 40 + 우유곽 25(J2 -10, 그리퍼 120)."""
    U, J = synth(40, 0)
    U2, J2 = synth(25, 1)
    J2 = J2.copy()
    J2[:, 1] -= 10
    J2[:, 5] = 120
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "u", "v", "j1", "j2", "j3", "j4", "j5", "j6", "x", "y", "r", "theta", "note"])
        for (u, v), j in zip(U, J):
            w.writerow([0, u, v, *j, "", "", "", "", "종이"])
        for (u, v), j in zip(U2, J2):
            w.writerow([0, u, v, *j, "", "", "", "", "우유곽"])
        w.writerow([0, 1, 1, 90, 90, 90, 90, 90, 90, "", "", "", "", ""])      # 메모 없음 → 제외


def test_load_alias(tmp_path):
    p = str(tmp_path / "d.csv")
    make_csv(p)
    U, J, C = pc.load_classes(p)
    assert len(U) == 65 and set(C) == {"a4", "carton"}
    assert len(pc.load_classes(p, keep=["carton"])[0]) == 25


def test_class_model_learns_difference_and_roundtrip(tmp_path):
    p = str(tmp_path / "d.csv")
    make_csv(p)
    U, J, C = pc.load_classes(p)
    cv = pc.kfold_compare(U, J, C, k=4, repeats=1, mlp_kw=dict(epochs=800, patience=200))
    assert set(cv["per_class"]) == {"a4", "carton"}
    assert cv["overall"]["클래스 입력 선형"][4] < 3                      # 그리퍼 값 차이를 배움
    m = pc.ClassPixelIK.train(U, J, C, mlp_kw=dict(epochs=2000, patience=400), cv=cv, verbose=False)
    u, v = U[0]
    ja, ia = m.predict(u, v, "a4")
    jc, ic = m.predict(u, v, "carton")
    assert ja[5] - jc[5] > 25 and ja[1] - jc[1] > 4
    jy, iy = m.predict(u, v, "yogurt")
    assert not iy["known"] and iy["cls_used"] == "a4" and np.allclose(jy, ja)
    path = m.save(str(tmp_path / "c.npz"))
    m2 = pc.ClassPixelIK.load(path)
    assert np.allclose(m2.predict(u, v, "carton")[0], jc)
    ik = pg.PixelIK(path)                                                 # 실행용 로더도 같은 값
    for c in ("a4", "carton", "yogurt"):
        assert np.allclose(ik.predict(u, v, c)[0], m.predict(u, v, c)[0], atol=1e-6)
    assert ik.resolve("yogurt") == ("a4", False)


def test_train_and_save_one_shot(tmp_path):
    p = str(tmp_path / "d.csv")
    make_csv(p)
    with open(p, "a", newline="") as f:                       # 시연 2개뿐인 클래스 → 학습에서 제외
        w = csv.writer(f)
        for _ in range(2):
            w.writerow([0, 300, 150, 90, 60, 30, 30, 90, 140, "", "", "", "", "비닐"])
    m, text = pc.train_and_save(p, str(tmp_path / "m.npz"), dict(epochs=500, patience=100), k=3, repeats=1,
                                report_file=str(tmp_path / "r.txt"), verbose=False)
    assert set(m.classes) == {"a4", "carton"}
    assert "제외: vinyl" in text and "epoch에서 멈춤" in text
    assert os.path.exists(str(tmp_path / "r.txt"))
    assert pg.PixelIK(str(tmp_path / "m.npz")).resolve("vinyl") == ("a4", False)
