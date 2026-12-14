import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle

OUT = os.path.dirname(os.path.abspath(__file__))
for f in ("NanumGothic.ttf", "NanumGothicBold.ttf"):
    fm.fontManager.addfont("/usr/share/fonts/truetype/nanum/" + f)
plt.rcParams.update({"font.family": "NanumGothic", "axes.unicode_minus": False})
INK, MUTED, GRID = "#1f2a22", "#6b7568", "#dfe5da"
C1, C2, C3, C4 = "#2c5f2d", "#97bc62", "#e07a3f", "#4f7cac"
LIGHT = "#eef4ea"


def box(ax, x, y, w, h, text, fc=LIGHT, ec=None, tc=INK, fs=10, bold=False, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % r,
                                fc=fc, ec=ec or fc, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, c=MUTED):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4,
                                                                   shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


# 1. 전체 파이프라인 ---------------------------------------------------------
fig, ax = canvas(10, 3.3)
y, h = 1.55, 1.2
items = [(0.15, 1.35, "탑뷰 카메라\n640×480", LIGHT, INK),
         (1.85, 1.75, "① 인식 모델\nYOLO11n-OBB", C1, "white"),
         (3.95, 1.55, "클래스 · 중심 (u, v)\n· 회전 각도 θ", LIGHT, INK),
         (5.85, 1.75, "② 관절 모델\nMLP (클래스 입력)", C1, "white"),
         (7.95, 1.85, "관절 J1~J6\n+ 클래스별 규칙", C3, "white")]
for i, (x, w, t, fc, tc) in enumerate(items):
    box(ax, x, y, w, h, t, fc, tc=tc, fs=10.5, bold=fc != LIGHT)
    if i:
        px, pw = items[i - 1][0], items[i - 1][1]
        arrow(ax, px + pw + 0.05, y + h / 2, x - 0.05, y + h / 2)
box(ax, 2.0, 0.2, 7.8, 0.95,
    "동작: 초기 자세 → 위에서 접근 → 내려가기 → 집기 → 들기 → 높은 채로 회전 → 색종이에 놓기 → 들어온 경로로 빠지기 → 단계별 복귀\n"
    "분리: 비닐 → 정면 · 플라스틱(요구르트·요거트) → 왼쪽 · 종이류(A4·우유곽) → 오른쪽 색종이",
    "#f6f8f4", ec=GRID, fs=9)
arrow(ax, 8.9, y - 0.02, 8.9, 1.17)
ax.text(0.15, 3.05, "그림 1. 전체 처리 흐름 (학습 모델 2개 + 규칙 기반 동작)", fontsize=10, color=MUTED)
fig.savefig(os.path.join(OUT, "fig_pipeline.png")); plt.close(fig)

# 2. YOLO11n-OBB 구조 --------------------------------------------------------
fig, ax = canvas(10, 5.0)
ax.text(0.15, 4.72, "그림 2. YOLO11n-OBB 구조 (파라미터 2,662,482개, 입력 640×640)", fontsize=10, color=MUTED)
box(ax, 0.15, 1.9, 1.25, 1.0, "입력\n640×640×3", LIGHT, fs=9.5)
# backbone
bb = [("Conv", "320×320×16"), ("Conv", "160×160×32"), ("C3k2", "160×160×64"), ("Conv", "80×80×64"), ("C3k2", "80×80×128 → P3"),
      ("Conv", "40×40×128"), ("C3k2", "40×40×128 → P4"), ("Conv", "20×20×256"), ("C3k2", "20×20×256"), ("SPPF", "20×20×256"),
      ("C2PSA", "20×20×256 → P5")]
ax.add_patch(FancyBboxPatch((1.6, 0.35), 2.3, 4.15, boxstyle="round,pad=0,rounding_size=0.03", fc="#f6f8f4", ec=GRID))
ax.text(2.75, 4.3, "Backbone (특징 추출)", ha="center", fontsize=10, fontweight="bold", color=C1)
for i, (n, s) in enumerate(bb):
    yy = 3.92 - i * 0.33
    c = C2 if n in ("C3k2", "SPPF", "C2PSA") else "#d9e7c8"
    box(ax, 1.75, yy - 0.13, 0.85, 0.27, n, c, fs=8.5, r=0.015)
    ax.text(2.7, yy, s.replace("\n", "  "), va="center", fontsize=7.6, color=MUTED)
arrow(ax, 1.42, 2.4, 1.72, 2.4)
# neck
ax.add_patch(FancyBboxPatch((4.2, 0.35), 2.25, 4.15, boxstyle="round,pad=0,rounding_size=0.03", fc="#f6f8f4", ec=GRID))
ax.text(5.32, 4.3, "Neck (FPN + PAN)", ha="center", fontsize=10, fontweight="bold", color=C1)
nk = [("Upsample + Concat(P4)", "#d9e7c8"), ("C3k2", C2), ("Upsample + Concat(P3)", "#d9e7c8"), ("C3k2 → N3 (80×80)", C2),
      ("Conv + Concat", "#d9e7c8"), ("C3k2 → N4 (40×40)", C2), ("Conv + Concat", "#d9e7c8"), ("C3k2 → N5 (20×20)", C2)]
for i, (n, c) in enumerate(nk):
    yy = 3.85 - i * 0.43
    box(ax, 4.35, yy - 0.15, 1.95, 0.31, n, c, fs=8.5, r=0.015)
arrow(ax, 3.92, 2.4, 4.33, 2.4)
# head
ax.add_patch(FancyBboxPatch((6.75, 0.35), 3.1, 4.15, boxstyle="round,pad=0,rounding_size=0.03", fc="#f6f8f4", ec=GRID))
ax.text(8.3, 4.3, "OBB Head (3개 크기)", ha="center", fontsize=10, fontweight="bold", color=C1)
for i, (sc, n) in enumerate((("80×80", "작은 물체"), ("40×40", "중간"), ("20×20", "큰 물체"))):
    yy = 3.55 - i * 0.62
    box(ax, 6.9, yy - 0.22, 2.8, 0.45, "%s (%s): 상자 4 + 클래스 5 + 각도 1" % (sc, n), C1, tc="white", fs=8.3, r=0.015)
arrow(ax, 6.32, 2.4, 6.88, 2.9)
box(ax, 6.9, 1.2, 2.8, 0.5, "출력 [1, 10, 8400]\n(8400 = 6400 + 1600 + 400 위치)", C3, tc="white", fs=8.6, r=0.015)
box(ax, 6.9, 0.5, 2.8, 0.5, "회전 상자 NMS → (클래스, 중심, w, h, θ)", LIGHT, fs=8.6, r=0.015)
arrow(ax, 8.3, 2.08, 8.3, 1.72); arrow(ax, 8.3, 1.18, 8.3, 1.02)
fig.savefig(os.path.join(OUT, "fig_yolo.png")); plt.close(fig)

# 3. MLP 구조 ---------------------------------------------------------------
fig, ax = canvas(10, 4.6)
ax.text(0.15, 4.35, "그림 3. 관절 모델 (픽셀 + 클래스 → 관절) 구조 — 파라미터 1,510개", fontsize=10, color=MUTED)
box(ax, 0.15, 2.85, 1.45, 0.8, "인식 결과\n중심 (u, v)", LIGHT, fs=9.5)
box(ax, 0.15, 1.2, 1.45, 0.8, "인식 결과\n클래스", LIGHT, fs=9.5)
box(ax, 1.9, 2.85, 1.55, 0.8, "극좌표 변환\nφ = 방향 각도\nd = 회전축 거리", "#d9e7c8", fs=8.8)
box(ax, 1.9, 1.2, 1.55, 0.8, "원-핫 (5)\na4 · carton · vinyl\n· yakult · yogurt", "#d9e7c8", fs=8.3)
arrow(ax, 1.62, 3.25, 1.88, 3.25); arrow(ax, 1.62, 1.6, 1.88, 1.6)
ax.text(2.67, 2.42, "z-score 정규화", ha="center", fontsize=8.3, color=MUTED)


def layer(x, n, show, label, col, ytop=3.75, ybot=0.75):
    ys = np.linspace(ytop, ybot, show)
    pts = []
    for k, yy in enumerate(ys):
        if show < n and k == show // 2:
            ax.text(x, yy, "⋮", ha="center", va="center", fontsize=13, color=MUTED); pts.append(None); continue
        ax.add_patch(Circle((x, yy), 0.13, fc=col, ec="white", lw=1)); pts.append((x, yy))
    ax.text(x, 0.35, label, ha="center", fontsize=8.6, color=INK)
    return [p for p in pts if p]


L0 = layer(4.05, 7, 7, "입력 7", C2)
L1 = layer(5.45, 32, 9, "은닉 32\ntanh", C1)
L2 = layer(6.85, 32, 9, "은닉 32\ntanh", C1)
L3 = layer(8.25, 6, 6, "출력 6", C3, 3.5, 1.0)
for A, B in ((L0, L1), (L1, L2), (L2, L3)):
    for a in A:
        for b in B:
            ax.plot([a[0] + 0.13, b[0] - 0.13], [a[1], b[1]], color=GRID, lw=0.5, zorder=0)
arrow(ax, 3.47, 3.25, 3.88, 3.3); arrow(ax, 3.47, 1.6, 3.88, 1.7)
for (x, yy), t in zip(L3, ["J1", "J2", "J3", "J4", "J5 손목", "J6 그리퍼"]):
    ax.text(x + 0.22, yy, t, va="center", fontsize=8.6, color=INK)
box(ax, 8.95, 3.75, 0.95, 0.42, "J1 = 1.104·φ\n+ 93.1 (식)", "#fdf0e8", ec=C3, fs=7.6, r=0.015)
fig.savefig(os.path.join(OUT, "fig_mlp.png")); plt.close(fig)

# 4. 교차검증 막대 ------------------------------------------------------------
m = json.load(open(os.path.join(OUT, "meta.json")))
ov = m["cv_mae_deg"]["overall"]
names = ["클래스 입력 MLP", "클래스별 선형", "클래스 입력 선형"]
cols = [C1, C2, "#9aa39a"]
fig, ax = plt.subplots(figsize=(8, 3.4), dpi=200)
x = np.arange(6); w = 0.26
for i, n in enumerate(names):
    v = ov[n]
    bars = ax.bar(x + (i - 1) * w, v, w, label=n, color=cols[i])
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.25, "%.1f" % val, ha="center", fontsize=7, color=INK)
ax.plot([-0.45, 0.45], [ov["J1 식(방향 각도)"][0]] * 2, color=C3, ls="--", lw=1.4,
        label="J1 방향 각도 식 (%.2f°, 실제 사용)" % ov["J1 식(방향 각도)"][0])
ax.set_xticks(x); ax.set_xticklabels(["J1", "J2", "J3", "J4", "J5", "J6(그리퍼)"])
ax.set_ylabel("평균 절대오차 (도)"); ax.set_ylim(0, 18)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
ax.set_title("그림 4. 관절 모델 5겹 교차검증 × 2회 (시연 496개)", fontsize=10, color=MUTED, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_cv.png")); plt.close(fig)
print("ok")
