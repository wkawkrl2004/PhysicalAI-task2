import json, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from reportlab.lib.utils import ImageReader

D = os.path.dirname(os.path.abspath(__file__))
pdfmetrics.registerFont(TTFont("NG", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"))
pdfmetrics.registerFont(TTFont("NGB", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"))
pdfmetrics.registerFontFamily("NG", normal="NG", bold="NGB", italic="NG", boldItalic="NGB")

GREEN, LIGHT, MUTED, ORANGE = colors.HexColor("#2c5f2d"), colors.HexColor("#eef4ea"), colors.HexColor("#6b7568"), colors.HexColor("#e07a3f")
TT = ParagraphStyle("tt", fontName="NGB", fontSize=20, leading=27, textColor=GREEN)
H1 = ParagraphStyle("h1", fontName="NGB", fontSize=14.5, leading=20, textColor=GREEN, spaceBefore=8, spaceAfter=5)
H2 = ParagraphStyle("h2", fontName="NGB", fontSize=11.3, leading=16, textColor=GREEN, spaceBefore=7, spaceAfter=2)
H3 = ParagraphStyle("h3", fontName="NGB", fontSize=10, leading=14, textColor=colors.HexColor("#1f2a22"), spaceBefore=4, spaceAfter=1)
B = ParagraphStyle("b", fontName="NG", fontSize=9.6, leading=15, spaceAfter=4)
BL = ParagraphStyle("bl", parent=B, leftIndent=11, bulletIndent=2, spaceAfter=2)
SM = ParagraphStyle("sm", fontName="NG", fontSize=8.4, leading=12.3, textColor=MUTED, spaceAfter=3)
CAP = ParagraphStyle("cap", fontName="NG", fontSize=8.3, leading=11, textColor=MUTED, alignment=TA_CENTER, spaceAfter=4)
CELL = ParagraphStyle("c", fontName="NG", fontSize=8.5, leading=11.6)
CELLB = ParagraphStyle("cb", fontName="NGB", fontSize=8.5, leading=11.6, textColor=colors.white)
BOX = ParagraphStyle("box", parent=B, backColor=LIGHT, borderPadding=(6, 7, 6, 7), spaceBefore=4, spaceAfter=8)
W = A4[0] - 36 * mm


def P(t, s=B):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(t, BL, bulletText="•") for t in items]


def table(rows, widths):
    data = [[Paragraph(str(c), CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d5ddd0")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("BACKGROUND", (0, 0), (-1, 0), GREEN), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for i in range(1, len(rows)):
        if i % 2 == 0:
            st.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(st))
    return t


def img(name, width=W):
    p = os.path.join(D, name)
    iw, ih = ImageReader(p).getSize()
    return Image(p, width=width, height=width * ih / iw)


def trial(title, problem, cause, fix, result=None):
    """시행착오 한 건: 문제 → 원인 → 해결 (→ 결과)."""
    rows = [[P("<b>문제</b>", CELL), P(problem, CELL)], [P("<b>원인</b>", CELL), P(cause, CELL)],
            [P("<b>해결</b>", CELL), P(fix, CELL)]]
    if result:
        rows.append([P("<b>결과</b>", CELL), P(result, CELL)])
    t = Table(rows, colWidths=[0.1 * W, 0.9 * W])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d5ddd0")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("BACKGROUND", (0, 0), (0, -1), LIGHT), ("TOPPADDING", (0, 0), (-1, -1), 3),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return KeepTogether([P(title, H3), t, Spacer(1, 5)])


m = json.load(open(os.path.join(D, "meta.json")))
s = []
# ---------------------------------------------------------------- 표지·요약
s += [P("인공지능을 이용한 DofBot 제어", TT), P("쓰레기 분리수거 — 시행착오, 이론, 최종 모델 정리",
                                         ParagraphStyle("st", parent=B, fontSize=12, textColor=MUTED, spaceAfter=10)),
      P("<b>요약</b> — 탑뷰 카메라 한 대로 책상 위 쓰레기(종이, 우유곽, 비닐, 요구르트병, 요거트 컵)를 인식하고, 로봇 팔(Yahboom DofBot)로 "
        "집어 종류별 색종이 위에 옮긴다. 처음에는 손목 카메라 추적과 좌표 변환·관절표 보간으로 시작했으나, 실험을 거치며 "
        "① 회전 상자를 예측하는 인식 모델(YOLO11n-OBB 미세조정)과 ② 화면 좌표와 물체 종류에서 바로 관절값을 예측하는 학습 모델(MLP)을 "
        "만들고, 두 모델을 클래스별 동작 규칙으로 연결하는 구조로 바뀌었다. 이 문서는 그 과정에서 겪은 문제와 해결, 바탕이 되는 이론, "
        "최종 모델을 정리한다.", BOX)]

s += [P("1. 과제와 환경", H1),
      table([["항목", "내용"],
             ["과제", "반지름 23 cm 반원 작업 영역의 물체를 종류별 색종이(6 cm 정사각형) 위에 옮기기. 세트당 종류별 1개(3개), 추가 과제 6개"],
             ["작업 영역", "반원 중심은 J1(몸통) 회전축에서 앞으로 7 cm. 색종이: 정면 (30, 0) cm, 왼쪽 (7, +23), 오른쪽 (7, -23)"],
             ["로봇", "Yahboom DofBot (관절 J1~J5 + 그리퍼 J6, 서보 위치 제어), Raspberry Pi 5, Docker 안의 Jupyter"],
             ["카메라", "탑뷰: CSI OV5647, 책상 위 약 40 cm, 640×480 MJPEG를 호스트에서 TCP로 전송 / 손목: USB 카메라"],
             ["분류", "비닐 → 정면 색종이, 플라스틱(요구르트병·요거트 컵) → 왼쪽, 종이류(종이·우유곽) → 오른쪽"]],
            [0.16, 0.84]),
      img("fig_pipeline.png"), P("그림 1. 최종 처리 흐름", CAP)]

# ---------------------------------------------------------------- 2. 시행착오
s += [PageBreak(), P("2. 시행착오와 해결 과정", H1),
      P("아래는 시간 순서대로, 각 단계에서 무엇이 안 됐고 왜 그랬으며 어떻게 바꿨는지를 정리한 것이다.", B),
      P("2.1 카메라와 영상", H2),
      trial("손목 카메라 추적 → 탑뷰 중심으로",
            "처음에는 손목 카메라로 물체를 화면 중앙에 맞추는 추적(PID)과 색·밝기 대비로 물체를 찾았다. 그러나 팔이 움직이면 카메라 시야가 "
            "바뀌어 목표를 놓치고, 색종이·책상 이음선을 물체로 잡는 일이 잦았다.",
            "카메라가 팔에 붙어 있어 '어디를 보고 있는지'가 팔 자세에 따라 계속 변한다. 색·밝기 대비는 학습이 아니라 규칙이라 배경 변화에 약하다.",
            "책상 위에 고정한 <b>탑뷰 카메라</b>로 전체 작업 영역을 한 번에 보고, 색 대비 대신 <b>학습한 인식 모델(YOLO)</b>을 쓰도록 바꿨다."),
      trial("CSI 카메라 연결과 지연",
            "CSI 카메라가 'no cameras available'(i2c 오류)로 여러 번 인식되지 않았고, Docker 안에서는 Picamera2·GStreamer를 쓸 수 없었다. "
            "인식이 느리면 화면이 점점 늦어졌다.",
            "플랫 케이블 접촉 불량. 컨테이너에는 카메라 드라이버가 없음. 프레임을 순서대로 처리하면 느린 인식 동안 오래된 프레임이 쌓인다.",
            "전원을 끄고 케이블을 다시 꽂고 고정했다. 호스트에서 <b>rpicam-vid로 MJPEG을 TCP(8554)로 보내고</b> 노트북이 JPEG 경계(FFD8~FFD9)를 "
            "직접 잘라 읽게 했다. 별도 스레드가 <b>가장 최근 프레임만</b> 들고 있게 해서 지연이 쌓이지 않게 했다.",
            "인식을 0.4초로 늦춰도 처리 프레임이 최신에서 1장 이내로 유지됨."),
      trial("좌표 보정(호모그래피)의 한계",
            "탑뷰 화면 좌표를 책상 cm 좌표로 바꾸는 호모그래피 보정(색종이를 기준점)을 만들었지만, 카메라 지지대가 조금씩 휘어 보정이 틀어졌다.",
            "보정은 카메라 위치가 고정이라는 가정 위에 있다. 위치가 바뀌면 다시 보정해야 하고, 높이가 있는 물체는 원근 때문에 위치가 어긋난다.",
            "cm 좌표를 거치지 않고 <b>화면 픽셀에서 바로 관절값을 학습</b>하는 방식으로 바꿨다(3장). 색종이 크기도 색종이 사이 실제 거리(46 cm)로 "
            "화면 배율을 그때그때 계산한다.")]

s += [P("2.2 인식 모델", H2),
      trial("라벨링과 클래스 이름",
            "Roboflow 자동 라벨링에서 색종이를 비닐·A4로 잘못 붙이고, 섞인 장면에서 실행할 때마다 이름이 바뀌었다(A4↔비닐, 요구르트↔요거트 컵).",
            "자동 라벨링 모델은 클래스 '이름'만 보고 판단해서, 비슷한 물체를 헷갈린다.",
            "색종이를 <b>별도 클래스(color_paper)로 라벨링한 뒤 버전에서 제외</b>해 오검출을 흡수하고, 섞인 장면은 사람이 검수했다. "
            "버전 생성 때 이름을 다시 매핑(yogurt→yakult, yogurt_cup→yogurt, A4→a4)해 최종 5클래스로 맞췄다."),
      trial("손목·탑뷰 모델 분리 시도",
            "손목 카메라와 탑뷰용 모델을 따로 두는 구조를 시도했다.",
            "두 시점의 데이터가 섞여 있어 모델 관리가 복잡해지고, 실제로는 탑뷰만 쓰게 되었다.",
            "분리를 되돌리고(revert) <b>탑뷰 전용 모델 하나</b>로 정리했다."),
      trial("물체 방향 — 가로/세로 클래스 대신 회전 상자",
            "눕힌 우유곽·요구르트병, 비닐은 놓인 방향에 따라 잡는 손목 각도가 달라야 하는데, 일반 상자는 화면 축에 맞춘 직사각형이라 각도를 알 수 없다.",
            "일반 상자의 긴 변은 물체가 기울면 물체의 긴 변과 달라지고(45°면 거의 정사각형), '가로/세로' 클래스를 나누면 ±180° 회전 증강과 "
            "라벨이 충돌한다(돌린 사진의 '가로' 라벨이 실제로는 세로).",
            "<b>회전 상자(OBB)</b>로 바꿨다. 기존 상자 안에서 GrabCut으로 물체를 분리하고 최소 외접 회전 사각형(minAreaRect)으로 각도를 구해 "
            "라벨을 자동 변환한 뒤, <b>YOLO11n-OBB</b>를 학습했다. 회전 증강을 하면 회전 상자 라벨도 함께 돌아가 충돌이 없다.",
            "검증 mAP50 0.980, mAP50-95 0.750. 이미지를 30° 돌리면 예측 각도도 약 30° 바뀜.")]

s += [P("2.3 관절값 계산", H2),
      trial("관절표 보간 → 학습형 역기구학",
            "팀의 첫 방식은 작업 영역을 극좌표 (r, θ)로 나누고 구간마다 관절값을 재서 보간하는 것이었다.",
            "측정한 점 사이만 보간할 수 있고, 좌표 보정(2.1)의 오차가 그대로 들어간다.",
            "시연 데이터로 (r, θ) → 관절을 배우는 MLP와, 보간(역거리 가중)을 기준선으로 비교하는 학습 코드를 만들었다."),
      trial("픽셀 → 관절 직접 학습과 '자세가 흔들리는' 문제",
            "화면 픽셀 (u, v)와 그때의 관절값을 시연으로 모아 바로 학습했는데(종이 52개), J1은 잘 맞았지만 J2~J4는 선형·다항 회귀, MLP 모두 "
            "평균 오차가 9~17°였다.",
            "같은 위치라도 사람이 팔꿈치를 높게/낮게 맞춰 <b>여러 자세로 집을 수 있다(역기구학의 중복성)</b>. 거리가 거의 같은 시연끼리 J2~J4가 "
            "10~19° 달랐다. 이런 데이터를 평균 내면 어느 시연과도 다른 어중간한 자세가 나온다.",
            "① 로봇이 J1 축으로 회전 대칭이라는 점을 이용해 픽셀을 <b>회전축 기준 방향 각도 φ와 거리 d</b>로 바꾸고, J1은 식(J1 = a·φ + b, 오차 약 1°)으로 "
            "구했다. ② 시연 자세를 일정하게 맞추고(손목 일자, J1만 돌려 같은 자세로 여러 방향), ③ 클래스별로 496개까지 모았다.",
            "데이터가 일관되자 MLP가 선형 회귀보다 정확해짐 (J3 오차 10.6° vs 12.5°, 3장)."),
      trial("물체마다 다른 잡는 법 → 클래스 입력 모델",
            "종이·비닐·우유곽·요구르트병·요거트 컵은 높이와 단단함이 달라 같은 위치라도 자세와 쥐는 세기가 달라야 한다.",
            "물체별로 모델을 따로 만들면 클래스마다 데이터가 많이 필요하다.",
            "입력에 <b>클래스 원-핫</b>을 붙인 MLP 하나로, 공통 규칙(거리 → 뻗는 정도)은 함께 배우고 물체별 차이(J2~J5, 그리퍼 J6)만 따로 배우게 했다. "
            "시연이 5개 미만인 클래스는 학습에서 빼고 기본 클래스 자세로 계산한다.")]

s += [P("2.4 팔 동작", H2),
      trial("탑뷰 카메라와의 충돌",
            "초기 자세와 오갈 때 경유 자세 (90, 90, 90, 90)를 거치거나 관절을 한꺼번에 움직이면, 팔이 위로 똑바로 서며 40 cm 위 카메라에 닿았다.",
            "J2(어깨)가 수직(90)을 지날 때 J3·J4가 펴져 있으면 팔 전체가 수직으로 선다. 동시 보간의 중간 자세가 바로 그 모양이었다.",
            "<b>단계별 복귀</b>: 어깨 조금 들기 → 팔꿈치 접기 → 몸통 회전 → 어깨 100 → 손목 접기 → 어깨 150. 어깨를 들 때는 수직(90)까지만, "
            "팔꿈치가 펴져 있으면(J3 ≥ 60) 75까지만 든다."),
      trial("바닥 긁힘과 물체 밀림",
            "팔꿈치·손목을 먼저 접자 그리퍼가 바닥을 긁었고, 놓으러 갈 때·돌아올 때 낮은 높이로 몸통이 돌며 다른 물체를 작업 영역 밖으로 밀어냈다.",
            "앞으로 뻗은 상태에서 접으면 그리퍼 끝이 아래로 꺾이고, 낮은 높이에서 J1을 돌리면 그리퍼가 책상 위를 쓸고 지나간다.",
            "어깨를 먼저 들어 띄운 뒤 접고, 손목은 어깨가 수직을 지난 뒤(J2=100) 접는다. 옮길 때는 <b>들기 → 높은 채로 회전 → 놓는 자세</b>, "
            "놓은 뒤에는 <b>들어온 높은 자세로 빠진 다음</b> 복귀한다."),
      trial("잡기 실패 (물체별)",
            "종이는 1 cm쯤 위를 잡아 놓쳤고, 속이 빈 요거트 컵은 찌그러지며 빠졌고, 우유곽은 모서리에서 미끄러졌다. 손목을 돌리면 그리퍼 손가락이 바닥에 박혔다.",
            "얇은 물체는 높이 오차에 민감하고, 비스듬히 내려가는 그리퍼를 돌리면 한쪽 손가락이 아래로 내려간다. 서보는 위치 제어라 물체에 막히면 "
            "목표와의 차이만큼 힘을 낸다.",
            "클래스별 규칙: 종이 J2 -3°(약 1 cm 아래) + 더 닫기, 요거트 컵 +20, 우유곽 끝까지(180), 손목을 돌린 만큼 어깨를 조금 들기(최대 +2°). "
            "놓는 자세는 색종이마다 팔을 직접 맞춰 기록한다."),
      trial("관절 읽기 실패와 노트북 설정 덮어쓰기",
            "놓는 자세 저장 때 관절값이 None으로 나왔고, 노트북 설정의 모델 파일 이름이 무시되는 일이 있었다.",
            "서보 읽기는 가끔 실패하는데 인식(YOLO)이 동시에 돌며 부하가 컸다. 설정 셀 다음의 코드 셀이 같은 이름의 변수를 다시 정의했다.",
            "읽는 동안 인식을 멈추고 못 읽은 관절만 2초 동안 다시 읽게 했다. 코드 쪽 변수 이름을 바꾸고 설정·코드 이름 충돌을 자동 검사했다.")]

s += [P("2.5 자동 분리수거 규칙", H2),
      P("최종 실행은 '경계(관절 모델이 배운 범위) 안에 집을 물체가 없을 때까지' 반복한다. 회전축에서 <b>가까운 물체부터</b> 집어 먼 물체를 집다가 "
        "앞의 물체를 건드리지 않게 했다. 색종이(6 cm + 여유 1 cm) 위의 물체는 완료로, 경계 밖 물체는 목표에서 제외한다. 같은 자리를 두 번 집어도 "
        "그대로인 물체는 맨 뒤로 미뤘다가 다시 시도하고, 네 번이면 포기해 무한 반복을 막는다. 화면 인식이 한두 프레임 놓칠 수 있어 최근 5프레임의 "
        "중앙값으로 위치·각도를 정하고, '물체 없음'은 세 번 연속 확인한 뒤 끝낸다.", B)]

# ---------------------------------------------------------------- 3. 이론
s += [PageBreak(), P("3. 이론적 배경", H1),
      P("3.1 YOLO와 회전 상자(OBB) 검출", H2),
      P("YOLO는 이미지를 한 번 통과시켜(one-stage) 모든 위치에서 물체의 상자와 클래스를 동시에 예측하는 검출기다. YOLO11은 미리 정한 앵커 상자 없이 "
        "위치마다 상자 경계까지의 거리를 직접 예측하는 anchor-free 방식이며, 경계 위치를 확률 분포로 예측하는 DFL(Distribution Focal Loss)을 쓴다. "
        "구조는 특징을 뽑는 <b>Backbone</b>(Conv, C3k2 블록, SPPF, 주의 블록 C2PSA), 여러 해상도의 특징을 위·아래로 섞는 <b>Neck</b>(FPN+PAN), "
        "그리고 80×80·40×40·20×20 세 해상도에서 예측하는 <b>Head</b>로 나뉜다. 작은 해상도일수록 큰 물체를 맡는다.", B),
      P("OBB(Oriented Bounding Box)는 상자를 (중심 x, 중심 y, 너비, 높이, 각도 θ)로 나타낸다. 일반 상자는 화면 축에 고정돼 물체가 기울면 헐겁게 감싸지만, "
        "회전 상자는 물체에 딱 맞게 돌아가므로 <b>상자의 긴 변 = 물체의 긴 변</b>이 된다(직사각형 물체 기준). OBB Head는 위치마다 상자 4개 값, "
        "클래스 점수, 각도 1개를 내고, 겹친 후보는 회전 상자끼리의 IoU로 정리(회전 NMS)한다.", B),
      P("3.2 전이학습과 데이터", H2),
      P("COCO처럼 큰 데이터로 미리 학습한 가중치에서 시작해 우리 데이터로 다시 학습(<b>미세조정</b>)하면, 일반적인 모양·경계 특징은 이미 배운 상태라 "
        "적은 데이터(1,423장)로도 빠르게 수렴한다. 학습 중 회전·뒤집기·색·크기 변화와 모자이크를 무작위로 적용하는 <b>온라인 증강</b>은 같은 사진도 매번 "
        "다르게 보여 줘 과적합을 줄인다. 연속 촬영한 비슷한 사진이 학습과 검증에 나뉘어 들어가면 검증 점수가 부풀려지므로(데이터 누설), "
        "<b>장면 단위로 묶어서</b> 나눴다.", B),
      P("평가 지표 mAP50은 예측 상자와 정답의 겹침(IoU)이 0.5 이상이면 맞은 것으로 보고 정밀도-재현율 곡선 아래 넓이를 클래스별로 평균한 값이다. "
        "mAP50-95는 IoU 기준을 0.5~0.95로 바꿔 가며 평균해, 상자를 얼마나 정확히 맞췄는지까지 본다.", B),
      P("3.3 역기구학과 학습형 접근", H2),
      P("역기구학(IK)은 손끝 목표 위치에서 관절 각도를 구하는 문제다. 링크 길이와 관절 축을 정확히 알면 기하로 풀 수 있지만(해석적 IK), "
        "서보 영점·유격·그리퍼 기울기 같은 실제 오차를 모두 반영하기 어렵다. 또 5자유도 팔은 같은 위치를 여러 자세로 잡을 수 있어(<b>중복성</b>) "
        "답이 하나가 아니다. 우리는 카메라 픽셀에서 관절로 가는 관계를 <b>시연 데이터로 직접 학습</b>했다. 이렇게 하면 카메라 원근, 보정 오차, "
        "로봇 오차가 한꺼번에 모델에 들어가지만, 시연 자세가 일관되지 않으면 모델이 서로 다른 해를 평균 내 버린다(2.3). 그래서 시연 규칙을 정해 "
        "해를 하나로 맞추는 것이 중요했다.", B),
      P("특징 설계: 로봇은 J1 축을 중심으로 회전 대칭이므로, 화면에서도 회전축을 중심으로 한 <b>방향 각도 φ</b>는 거의 J1만, <b>거리 d</b>는 주로 "
        "J2~J4(팔을 뻗는 정도)를 정한다. 픽셀 (u, v)를 (φ, d)로 바꾸면 모델이 배워야 할 관계가 단순해진다. 회전축의 화면 위치는 데이터에서 "
        "'J1 = a·φ + b'의 오차가 가장 작아지는 점을 격자 탐색으로 찾았다.", B)]

s += [P("3.4 MLP 학습", H2),
      P("다층 퍼셉트론(MLP)은 '선형 변환 → 비선형 활성화'를 쌓은 신경망이다. 은닉층에 tanh를 써서 부드러운 비선형 관계(거리에 따라 관절이 곡선으로 "
        "변하는 관계)를 표현한다. 입력과 출력을 평균 0, 표준편차 1로 정규화(z-score)해 관절마다 범위가 달라도 고르게 학습되게 했다. 손실은 평균 제곱 "
        "오차(MSE), 최적화는 Adam(적응적 학습률)이며, 데이터가 수백 개로 적어 <b>L2 가중치 감쇠(0.01)</b>로 가중치가 커지는 것을 막고, 검증 손실이 "
        "더 이상 줄지 않으면 멈추는 <b>조기 종료</b>로 과적합을 줄였다.", B),
      P("범주형 입력인 물체 종류는 원-핫 벡터로 넣었다. 은닉층을 모든 클래스가 공유하므로 클래스당 데이터가 적어도 공통 구조를 함께 배운다. 평가는 데이터를 "
        "5조각으로 나눠 돌아가며 검증하는 <b>K겹 교차검증</b>(클래스 비율 유지, 2회 반복)으로 했고, 선형 회귀(클래스별, 클래스 입력)와 비교해 MLP를 "
        "선택한 근거로 삼았다.", B),
      P("3.5 서보와 그리퍼", H2),
      P("DofBot의 서보는 목표 각도로 가려는 <b>위치 제어</b>다. 그리퍼를 물체 폭보다 더 닫히는 값으로 보내면 물체에 막혀 목표에 못 가고, 그 차이만큼 "
        "힘을 계속 낸다. 이를 이용해 '조금 더 닫기'로 쥐는 힘을 만들되, 오래 버티면 서보가 뜨거워지므로 집은 뒤 바로 옮겨 놓는 순서로 했다.", B)]

# ---------------------------------------------------------------- 4. 최종 모델
ov = m["cv_mae_deg"]["overall"]["클래스 입력 MLP"]
s += [PageBreak(), P("4. 최종 모델", H1),
      P("4.1 인식 모델: YOLO11n-OBB", H2),
      img("fig_yolo.png"), P("그림 2. YOLO11n-OBB 구조", CAP),
      table([["항목", "내용"],
             ["데이터", "탑뷰 1,423장, 5클래스 (a4, carton, vinyl, yakult, yogurt), 우유곽·요구르트병 회전 상자 자동 변환, 장면 단위 검증 20%"],
             ["학습", "yolo11n-obb.pt 미세조정, 640×640, 최대 150 epoch (patience 30), 배치 16, 회전 ±180°·뒤집기·HSV·크기·모자이크 증강"],
             ["결과", "140 epoch에서 조기 종료 (최고 110). Precision 0.974, Recall 0.955, <b>mAP50 0.980</b>, mAP50-95 0.750"],
             ["실행", "ONNX (opset 12), 라즈베리파이에서 onnxruntime. 점수 0.5 이상, 회전 NMS"]],
            [0.13, 0.87]),
      P("4.2 관절 모델: 클래스 입력 MLP", H2),
      img("fig_mlp.png"), P("그림 3. 관절 모델 구조", CAP),
      table([["항목", "내용"],
             ["데이터", "시연 496개 (a4 57, carton 100, vinyl 52, yakult 166, yogurt 121)"],
             ["구조", "입력 7 (φ, d, 클래스 원-핫 5) → 32 → 32 → 6 (J1~J6), tanh, 파라미터 1,510개. J1은 식 J1 = %.3f·φ + %.1f" % (m["feat"][2], m["feat"][3])],
             ["학습", "MSE, Adam (lr 0.003), L2 0.01, 전체 배치, 최대 4,000 epoch, 학습 422 / 검증 74"],
             ["결과", "5겹×2 교차검증 평균 절대오차: J1 %.1f° (식 1.7°), J2 %.1f°, J3 %.1f°, J4 %.1f°, 그리퍼 %.1f" % (ov[0], ov[1], ov[2], ov[3], ov[5])]],
            [0.13, 0.87]),
      img("fig_cv.png", W * 0.9), P("그림 4. 교차검증 비교", CAP)]

# ---------------------------------------------------------------- 5. 한계와 개선
s += [P("5. 한계와 개선 방향", H1)] + bullets([
    "<b>시연 자세의 흔들림</b>: J2~J4 오차(5~11°)의 대부분은 같은 위치를 다른 자세로 맞춘 데서 온다. 시연 규칙(그리퍼 수직, 팔꿈치 높이)을 더 엄격히 하고 "
    "범위 가장자리 시연을 늘리면 줄어든다.",
    "<b>배경 오검출</b>: 인식 오류의 대부분은 배경을 물체(특히 비닐)로 잡는 경우다. 빈 책상·색종이만 있는 사진을 학습에 추가하면 줄일 수 있다.",
    "<b>카메라 고정</b>: 관절 모델은 학습 때의 카메라 위치를 기준으로 하므로, 지지대가 움직이면 다시 시연·학습해야 한다. 회전축 위치를 매번 자동으로 "
    "다시 찾거나 기준 표식(ArUco)으로 보정하는 방법이 있다.",
    "<b>잡기 확인</b>: 지금은 같은 자리에 물체가 남아 있는지로 실패를 판단한다. 그리퍼가 닫히다 멈춘 각도를 읽어(물체에 막힘) 잡았는지 바로 판단하면 "
    "더 빠르고 서보 부하도 줄일 수 있다.",
    "<b>동작 경로</b>: 단계별 경로는 사람이 정한 규칙이다. 로봇 링크 길이로 손끝 높이를 계산하는 순기구학을 넣으면 '바닥·카메라에 닿지 않는 경로'를 "
    "자동으로 만들 수 있다."])


def footer(c, doc):
    c.setFont("NG", 8); c.setFillColor(MUTED)
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, "%d" % doc.page)


doc = SimpleDocTemplate(os.path.join(D, "프로젝트_정리_시행착오_이론_모델.pdf"), pagesize=A4, leftMargin=18 * mm,
                        rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm, title="DofBot 분리수거 프로젝트 정리", author="")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print("ok")
