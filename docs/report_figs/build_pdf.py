import json, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether)

D = os.path.dirname(os.path.abspath(__file__))
OBB = os.path.join(os.path.dirname(D), "obbm")
pdfmetrics.registerFont(TTFont("NG", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"))
pdfmetrics.registerFont(TTFont("NGB", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"))
pdfmetrics.registerFontFamily("NG", normal="NG", bold="NGB")

GREEN, LIGHT, MUTED, ORANGE = colors.HexColor("#2c5f2d"), colors.HexColor("#eef4ea"), colors.HexColor("#6b7568"), colors.HexColor("#e07a3f")
H1 = ParagraphStyle("h1", fontName="NGB", fontSize=15, leading=20, textColor=GREEN, spaceBefore=6, spaceAfter=6)
H2 = ParagraphStyle("h2", fontName="NGB", fontSize=11.5, leading=16, textColor=GREEN, spaceBefore=8, spaceAfter=3)
B = ParagraphStyle("b", fontName="NG", fontSize=9.5, leading=14.5, spaceAfter=3)
SM = ParagraphStyle("sm", fontName="NG", fontSize=8.3, leading=12, textColor=MUTED)
TT = ParagraphStyle("tt", fontName="NGB", fontSize=20, leading=27, textColor=GREEN)
CELL = ParagraphStyle("c", fontName="NG", fontSize=8.6, leading=11.5)
CELLB = ParagraphStyle("cb", fontName="NGB", fontSize=8.6, leading=11.5, textColor=colors.white)
CAP = ParagraphStyle("cap", fontName="NG", fontSize=8.3, leading=11, textColor=MUTED, alignment=TA_CENTER)

W = A4[0] - 36 * mm
m = json.load(open(os.path.join(D, "meta.json")))
cv = m["cv_mae_deg"]


def table(rows, widths, head=True, zebra=True):
    data = [[Paragraph(str(c), CELLB if (head and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d5ddd0")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), GREEN))
    if zebra:
        for i in range(1 if head else 0, len(rows)):
            if i % 2 == 1:
                st.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(st))
    return t


def img(name, width=W, path=None):
    p = path or os.path.join(D, name)
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(p).getSize()
    return Image(p, width=width, height=width * ih / iw)


def P(t, s=B):
    return Paragraph(t, s)


s = []
s += [P("최종 학습 모델 정리", TT), P("인공지능을 이용한 DofBot 제어 – 쓰레기 분리수거", ParagraphStyle("st", parent=B, fontSize=11, textColor=MUTED)),
      Spacer(1, 6)]
s += [P("1. 개요", H1),
      P("탑뷰 카메라 한 장으로 <b>무엇을</b>(인식 모델)과 <b>어떻게 잡을지</b>(관절 모델)를 각각 학습하고, 두 모델의 결과를 "
        "클래스별 동작 규칙으로 연결해 분리수거를 수행한다. 학습 모델은 2개이며, 분류 → 색종이 위치, 집는 순서, 이동 경로는 규칙으로 처리한다."),
      img("fig_pipeline.png"),
      table([["구분", "모델", "입력 → 출력", "학습 방식"],
             ["① 인식", "YOLO11n-OBB", "탑뷰 이미지 → 클래스 · 중심 · 회전 각도", "COCO 사전학습 모델 미세조정 (Ultralytics)"],
             ["② 관절", "MLP (클래스 입력)", "중심 (u, v) + 클래스 → 관절 J1~J6", "시연 데이터로 처음부터 학습 (numpy 구현)"],
             ["결합", "규칙", "인식·관절 결과 → 동작 순서", "학습 아님 (손목 회전 식, 그리퍼·보정 규칙)"]],
            [0.1, 0.18, 0.37, 0.35])]

s += [PageBreak(), P("2. 인식 모델: YOLO11n-OBB (회전 상자)", H1), P("2.1 데이터와 라벨링", H2),
      table([["항목", "내용"],
             ["데이터", "탑뷰 이미지 1,423장 (640×480, Roboflow v3) — 물체별 단독·섞인 장면"],
             ["클래스 (5)", "a4(종이) · carton(우유곽) · vinyl(비닐) · yakult(요구르트병) · yogurt(요거트 컵)"],
             ["1차 라벨", "Roboflow 자동 라벨링 + 사람 검수 (화면 축 상자). 색종이는 별도 클래스로 라벨 후 버전에서 제외"],
             ["회전 상자 변환", "우유곽·요구르트병만 자동 변환: 상자 안 GrabCut 전경 분리 → 가장 큰 윤곽 → 최소 외접 회전 사각형(minAreaRect). "
                           "실패하면 원래 상자(각도 0) 사용. 나머지 클래스는 원래 상자를 회전 상자 형식으로"],
             ["분할", "장면 단위 (같은 물체 종류·연속 촬영 10장 묶음) 학습 80% / 검증 20% — 비슷한 사진이 학습·검증에 섞이지 않게"]],
            [0.2, 0.8]),
      P("2.2 구조", H2), img("fig_yolo.png"),
      P("Backbone(Conv·C3k2·SPPF·C2PSA)이 3개 해상도(80×80, 40×40, 20×20)의 특징을 만들고, Neck(FPN+PAN)이 이를 섞은 뒤, "
        "OBB Head가 위치마다 상자(4)·클래스(5)·각도(1)를 예측한다. 출력 8,400개 후보를 회전 상자 NMS로 정리해 "
        "물체마다 (클래스, 중심, 너비, 높이, 각도)를 얻는다. 각도는 손목(J5) 회전에, 중심은 관절 모델 입력에 쓴다.", B)]

s += [P("2.3 학습 하이퍼파라미터", H2),
      table([["항목", "값", "항목", "값"],
             ["기반 모델", "yolo11n-obb.pt (사전학습)", "입력 크기", "640 × 640"],
             ["Epoch / 조기 종료", "최대 150 / patience 30", "배치", "16"],
             ["옵티마이저", "auto (lr0 0.01, momentum 0.937)", "weight decay", "0.0005"],
             ["학습률 스케줄", "warmup 3 epoch, lrf 0.01 (선형)", "손실 가중치", "box 7.5 · cls 0.5 · dfl 1.5"],
             ["회전 증강", "±180° (탑뷰: 방향 무관)", "뒤집기", "상하 0.5 · 좌우 0.5"],
             ["색 증강", "HSV h 0.015 · s 0.5 · v 0.3", "크기 / 이동", "scale 0.4 · translate 0.1"],
             ["모자이크", "1.0 (마지막 10 epoch 끔)", "MixUp / seed", "0 / 0"],
             ["내보내기", "ONNX (opset 12)", "추론", "conf 0.5, 회전 NMS IoU 0.5"]],
            [0.17, 0.33, 0.17, 0.33]),
      P("회전 증강을 하면 회전 상자 라벨도 함께 돌아가므로 각도 정답이 유지된다 (가로/세로 클래스를 따로 두는 방식과 달리 증강과 충돌하지 않음).", SM),
      PageBreak(), P("2.4 결과", H2),
      table([["학습", "최고 epoch", "Precision", "Recall", "mAP50", "mAP50-95"],
             ["140 epoch (조기 종료)", "110", "0.974", "0.955", "0.980", "0.750"]],
            [0.24, 0.14, 0.155, 0.155, 0.155, 0.155]),
      Spacer(1, 4), img(None, W * 0.95, os.path.join(OBB, "results.png")),
      P("그림 5. 학습 곡선 (손실 · 정밀도 · 재현율 · mAP)", CAP), Spacer(1, 4),
      img(None, W * 0.52, os.path.join(OBB, "confusion_matrix.png")),
      P("그림 6. 검증 세트 혼동 행렬", CAP), Spacer(1, 4),
      P("클래스끼리 헷갈린 경우는 거의 없고(종이·우유곽을 비닐로 3·2건, 요거트를 요구르트로 1건), 오류의 대부분은 <b>배경을 물체로 잡은 경우</b>"
        "(특히 비닐 53건, 요구르트 20건)이다. 실행할 때는 점수 기준(0.5), 최근 5프레임 확인, 관절 모델 범위·색종이 영역 제외로 이런 오검출이 "
        "집기로 이어지지 않게 했다.", B),
      P("같은 사진을 Ultralytics 원본(best.pt)과 우리 ONNX 디코딩으로 각각 예측해 비교했을 때 같은 물체를 찾고 각도 차이는 1~4°였다 "
        "(여백 처리 방식 차이). 이미지를 30° 돌리면 예측 각도도 약 30° 바뀌어 각도가 일관되게 학습되었음을 확인했다.", B)]

ov = cv["overall"]
s += [PageBreak(), P("3. 관절 모델: 픽셀 + 클래스 → 관절 (MLP)", H1), P("3.1 데이터", H2),
      P("탑뷰 화면에서 물체 중심에 십자를 맞추고, 토크를 끈 팔을 손으로 그 물체를 집는 자세로 맞춰 관절값을 저장했다 (시연). "
        "손목은 일자(J5 ≈ 90)로 고정하고, 같은 팔 자세에서 J1만 돌려 여러 방향을 함께 모았다.", B),
      table([["클래스", "a4 (종이)", "carton", "vinyl", "yakult", "yogurt", "합계"],
             ["시연 수"] + [str(m["counts"][c]) for c in ("a4", "carton", "vinyl", "yakult", "yogurt")] + ["496"]],
            [0.16, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14]),
      P("3.2 전처리 (특징)", H2),
      P("로봇은 J1 축을 중심으로 회전 대칭이므로 픽셀 (u, v)를 화면 속 회전축 (u0, v0) = (%.0f, %.0f) 기준의 "
        "<b>방향 각도 φ</b>와 <b>거리 d</b>로 바꾼다. 회전축 위치는 'J1 = a·φ + b'가 가장 잘 맞도록 격자 탐색으로 찾았다. "
        "클래스는 원-핫(5)으로 붙이고 입력·출력 모두 z-score 정규화한다." % (m["feat"][0], m["feat"][1]), B),
      P("3.3 구조", H2), img("fig_mlp.png"),
      P("모든 클래스가 은닉층을 공유하므로 '거리 → 팔을 뻗는 정도' 같은 공통 규칙은 함께 배우고, 원-핫 입력으로 물체별 차이"
        "(자세, 쥐는 세기)만 따로 배운다. J1은 물체와 무관한 기하 관계라 교차검증에서 더 정확한 방향 각도 식 "
        "J1 = %.3f·φ + %.1f 를 쓴다 (MLP 2.8° vs 식 1.7°)." % (m["feat"][2], m["feat"][3]), B)]

h = m.get("hparams") or {}
s += [PageBreak(), P("3.4 학습 하이퍼파라미터", H2),
      table([["항목", "값", "항목", "값"],
             ["구조", "7 → 32 → 32 → 6 (tanh), 파라미터 1,510", "손실", "MSE (정규화된 관절값)"],
             ["옵티마이저", "Adam, lr 0.003, β (0.9, 0.999)", "L2 가중치 감쇠", "0.01 (데이터가 적어 크게)"],
             ["배치", "전체 배치", "초기화", "N(0, 1/입력 수), seed 0"],
             ["Epoch", "최대 4,000, patience 400", "분할", "학습 422 / 검증 74 (15%)"],
             ["J5", "모델 출력 (시연 시 일자 고정)", "구현", "numpy (라즈베리파이에서 바로 실행)"]],
            [0.15, 0.35, 0.17, 0.33]),
      P("3.5 평가 (5겹 교차검증 × 2회, 클래스 비율 유지)", H2), img("fig_cv.png", W * 0.95),
      table([["클래스 (MLP)", "J1", "J2", "J3", "J4", "J5", "그리퍼"]] +
            [[c] + ["%.1f" % x for x in cv["per_class"][c]["클래스 입력 MLP"]] for c in ("a4", "carton", "vinyl", "yakult", "yogurt")] +
            [["전체"] + ["%.1f" % x for x in ov["클래스 입력 MLP"]]],
            [0.22, 0.13, 0.13, 0.13, 0.13, 0.13, 0.13]),
      P("평균 절대오차(도). 데이터가 늘면서 MLP가 J2~J4에서 선형 회귀보다 정확해졌다 (J3 10.6° vs 12.5°). "
        "같은 거리의 시연끼리도 자세가 흔들리는 만큼(사람이 맞춘 자세 차이) 오차가 남으므로, 시연 자세를 일정하게 맞추는 것이 정확도에 가장 중요하다.", SM)]

s += [PageBreak(), P("4. 두 모델의 결합 (실행 규칙)", H1),
      P("인식 모델이 준 클래스·중심·각도를 관절 모델에 넣어 집는 자세를 얻고, 클래스별 규칙으로 잡는 방식을 다르게 한다.", B),
      table([["클래스", "놓는 곳", "손목 회전", "그리퍼", "자세 보정"],
             ["vinyl (비닐)", "정면 색종이", "O (가로/세로)", "예측 +5", "회전 시 J2 + 2·|sin δ|"],
             ["yakult (요구르트병)", "왼쪽 색종이", "O", "예측 +8", "회전 시 J2 + 2·|sin δ|"],
             ["yogurt (요거트 컵)", "왼쪽 색종이", "X (원형)", "예측 +20 (속이 빈 컵)", "—"],
             ["a4 (종이)", "오른쪽 색종이", "X", "예측 +10", "J2 -3° (약 1 cm 아래)"],
             ["carton (우유곽)", "오른쪽 색종이", "O", "180 고정 (끝까지)", "회전 시 J2 + 2·|sin δ|"]],
            [0.2, 0.16, 0.16, 0.22, 0.26]),
      P("손목: 물체 긴 변이 팔 방향과 이루는 각 δ만큼 J5를 돌린다 (긴 변/짧은 변 &lt; 1.25면 돌리지 않음). "
        "비스듬한 그리퍼를 돌리면 손가락이 바닥에 닿아 돌린 만큼 조금 높인다.", SM),
      P("동작 순서와 자동 반복", H2),
      table([["단계", "내용"],
             ["집기", "초기 자세 (90,150,0,0,90) → 위에서 접근 → 내려가기 → 집기 → 살짝 들기"],
             ["옮기기", "어깨를 들기(수직까지, 팔이 펴져 있으면 75까지) → 높은 채로 색종이 쪽 회전 → 놓는 자세 → 놓기 → 들어온 높은 자세로 빠지기"],
             ["복귀", "어깨 조금 들기 → 팔꿈치 접기 → 몸통 회전 → 어깨 100 → 손목 접기 → 어깨 150 (위로 서서 카메라에 닿거나 바닥을 긁지 않게)"],
             ["자동 반복", "경계(관절 모델 범위) 안 물체가 없을 때까지 회전축에서 가까운 것부터. 색종이(6 cm + 1 cm) 위 = 완료, 경계 밖 = 제외. "
                        "같은 자리 2번 실패 → 맨 뒤로, 4번 → 포기"]],
            [0.13, 0.87]),
      Spacer(1, 6),
      P("색종이 크기(픽셀)는 좌우 색종이 사이 실제 거리 46 cm로 화면 배율을 계산해 정한다. 놓는 자세는 색종이마다 팔을 직접 맞춰 기록한 값을 쓴다.", SM)]


def footer(c, doc):
    c.setFont("NG", 8); c.setFillColor(MUTED)
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, "%d" % doc.page)


doc = SimpleDocTemplate(os.path.join(D, "최종_학습모델_정리.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                        topMargin=16 * mm, bottomMargin=16 * mm, title="최종 학습 모델 정리", author="")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print("ok")
