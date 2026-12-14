# PhysicalAI-task2

> **최종 코드는 [`notebooks/최종/`](notebooks/최종/README.md)에 있어요** — 1 시연수집 → 2 관절모델학습(Colab) → 3 회전상자 라벨링·인식모델학습(Colab) → 4 분리수거실행

피지컬AI실습 분리수거 과제 저장용

Dofbot + 카메라 2대(손목 카메라, 메타 뷰)로 종이·비닐·플라스틱을 분리수거하는 과제입니다.

## 파이프라인 요약 (처음 계획: 메타 뷰 + 손목 카메라)
1. **인식**: 메타 뷰 → YOLO 검출 → 클래스 + 픽셀 좌표 → 호모그래피로 책상 좌표(cm)
2. **접근**: IK(+실측 보정)로 물체 위 접근 자세
3. **집기**: 손목 카메라 기반 BC/ACT 정책 (집기 파라미터는 RL로 최적화)
4. **놓기**: 클래스별 고정 자세 → 색종이 위에서 그리퍼 열기
5. 남은 물체가 없거나 제한 시간(6분)이 될 때까지 반복

자세한 내용은 [docs/PIPELINE.md](docs/PIPELINE.md), 해야 할 일은 [docs/TODO.md](docs/TODO.md) 참고.

## 폴더 구조
```
config/      robot.json(관절 범위·자세), calib.json, homography.npy
calib/       보정용 이미지와 기록
data/        yolo/(검출 데이터셋), episodes/(모방학습 에피소드) — git 제외
models/      학습된 모델 — git 제외
notebooks/   01_camera_check ~ 07_run_task
docs/        설계 문서
```

## 지금 진행 중인 방식 (손목 카메라만 사용)
메타 뷰 없이 손목 카메라 하나로 진행하고 있습니다 (Yahboom 얼굴 추적 방식 참고).

1. **관찰 자세**: 바닥(23cm 부채꼴)만 보이도록 J1~J4를 정하고 추적 범위와 함께 `obs_pose.json`에 저장
2. **검출** (`CONFIG["detector"]`)
   - `"onnx"`: 직접 학습한 YOLO11n 모델(`best.onnx`). 노트북 폴더에 있으면 자동으로 사용 → 클래스·점수가 나옴
   - `"contrast"`: 학습 없이 책상(회색)과 색·밝기가 다른 덩어리를 물체로 봄 (색종이 색은 학습시켜 제외, 책상 이음선 무시). 클래스 구분 불가
3. **목표 고르기** (`TargetTracker`)
   - 학습 모델: **점수가 가장 높은 물체**를 목표로 고름
   - 이미 다른 물체에 고정돼 있어도, 점수가 `switch_margin`(0.2) 이상 높은 물체가 `switch_frames`(5)프레임 연속 보이면 그쪽으로 바꿈
   - 고정한 목표의 평균 점수가 `min_track_score`(0.3) 아래로 떨어지면 놓고 다시 고름
   - 색·밝기 방식: 가장 큰 물체를 고르고, 가까운 위치로 계속 따라감 (`max_jump`, `lost_max`)
4. **추적**: 목표가 화면 가운데에 오도록 J1(좌우)·J4(위아래)를 PID로 움직임. 가운데에 맞춰지면(ALIGNED) 그때의 J1·J4로 물체 방향·거리를 구할 예정
5. 다음 단계(예정): J4→거리 보정, 집기 동작, 클래스별 놓는 자세, 6분 전체 반복

### 학습 데이터 흐름
`collect_images.ipynb`로 촬영 → Roboflow에서 라벨링(Auto Label 후 확인) → YOLOv8 형식 zip으로 내보내기 → `train_yolo_colab.ipynb`에서 YOLO11n 학습(imgsz 416) → `best.onnx`를 손목 추적 노트북 폴더에 넣기.
지금 모델은 `vinyl` 한 클래스만 학습됨. 나머지(`a4`, `carton`, `yakult`, `yogurt`)도 모아 같이 학습하는 것이 목표.

## 지금 있는 코드
| 파일 | 내용 |
|---|---|
| `notebooks/wrist_object_tracking.ipynb` | 손목 카메라 추적 실행. 카메라 확인 → 설정(학습 모델 자동 선택) → 관찰 자세·추적 범위 정하기 → 추적 시작/정지, 책상 색·색종이 색 학습, 목표 다시 고르기, 마스크 보기 |
| `notebooks/object_tracker.py` | 위 노트북이 쓰는 코드: 검출기(ONNX YOLO, 색·밝기, COCO YOLO), 점수 기반 목표 고르기·바꾸기, PID, 카메라 열기, 자세 저장/불러오기 |
| `notebooks/collect_images.ipynb` | 학습용 사진 수집 (수동/자동 저장, 찍을 때마다 자세 무작위 변경, 선택하면 라벨 초안 저장) |
| `notebooks/collect_utils.py` | 위 노트북이 쓰는 저장·라벨 변환 코드, 이미 찍은 사진에 라벨 초안 붙이기(`label_existing`), 데이터 요약(`dataset_summary`) |
| `notebooks/train_yolo_colab.ipynb` | Colab에서 Roboflow 데이터(YOLOv8 zip)로 YOLO11n 학습: 장면 종류(단독/섞임) 인식, 연속 사진 묶어서 학습/검증 나누기, 용도(손목/탑뷰/둘 다)별 입력 크기·증강, 섞인 사진만 따로 평가, 추천 conf, ONNX 내보내기 |
| `notebooks/dual_camera_view.ipynb` | 손목 카메라 + 탑뷰 카메라를 동시에 켜서 나란히 보기, 두 화면 같은 순간 저장(`captures/`), 카메라 번호를 `cameras.json`에 저장 |
| `notebooks/dual_camera.py` | 위 노트북이 쓰는 코드: 실제 카메라만 찾기, 카메라별 스레드로 최신 프레임 읽기 |
| `notebooks/capture_pairs.ipynb` | 학습용 사진 찍기: 손목·탑뷰를 나란히 보며 스페이스바로 촬영 (둘 다 같은 번호로 / 손목만 / 탑뷰만), `dataset/pairs_.../wrist`, `top` 폴더에 저장 |
| `notebooks/top_detect_simple.ipynb`, `top_detect_simple.py` | 탑뷰 + 학습 모델 인식만 하는 단독 노트북·코드 (다른 파일 없이 `best.onnx`만 있으면 됨, Jupyter에서 `%run top_detect_simple.py`) |
| `notebooks/top_view_recognition.ipynb` | 탑뷰 + 학습 모델로 물체 인식: 여러 프레임 투표로 종류 확정, 위치(cm)·거리·각도, 색종이 위 물체 제외, 집을 순서·놓을 색종이, 결과를 `top_observation.json`에 저장 |
| `notebooks/top_perception.py` | 위 노트북이 쓰는 인식 코드 (`TopPerception.observe()`로 과제 실행 코드에서도 사용) |
| `notebooks/top_view_calibration.ipynb` | 탑뷰 보정: 책상 위 위치를 아는 점 4개 이상을 찍어 화면(px)→로봇 기준 책상 좌표(cm) 변환을 구하고 `top_calib.json`에 저장, 격자·물체 위치(x, y, r, θ)로 확인 |
| `notebooks/top_calib.py` | 위 노트북이 쓰는 변환·저장·격자 그리기 코드 |
| `notebooks/pixel_joint_collect.ipynb`, `pixel_joint_collect.py` | 탑뷰 화면에서 고른 지점의 픽셀 좌표 (u, v)와 로봇 관절값 J1~J6을 `pixel_joints.csv`에 저장 (보정 파일이 있으면 x, y, r, θ도). 단독 실행 |
| `notebooks/pixel_train.ipynb`, `pixel_train.py` | 픽셀 (u, v) → 극좌표 특징 (φ, d) → MLP로 J1~J4 예측 모델 학습. 선형/2차 회귀·가장 가까운 시연과 K겹 교차검증 비교, `pixel_ik_model.npz` 저장 (`pixel_move`에서 `MODEL_FILE`로 사용) |
| `notebooks/obb_label_colab.ipynb`, `obb_from_boxes.py` | [Colab] Roboflow 상자 라벨 → 우유곽·요구르트병만 상자 안 GrabCut + minAreaRect로 회전 상자(YOLO OBB) 자동 변환, 샘플·실패 그림 확인, (선택) yolo11n-obb 학습 |
| `notebooks/all_in_one.ipynb` | **한 번에**: 시연 수집(클래스별) → 클래스 입력 모델 학습(교차검증·저장·보고서 글 `train_report.txt`) → YOLO 인식해서 집기. `best.onnx`만 있으면 됨 (.py는 노트북이 만듦) |
| `notebooks/pixel_train_cls.ipynb`, `pixel_train_cls.py` | 클래스 입력 모델: [φ, d, 클래스 원-핫] → MLP → J1~J4 + 그리퍼 값. CSV 메모 = 클래스 이름. 클래스별 선형/클래스 입력 선형과 층화 K겹 교차검증 비교, `pixel_ik_cls.npz` 저장 (pick_detect가 인식 클래스를 자동 입력) |
| `notebooks/pick_detect.ipynb`, `pick_detect.py` | **분리수거**: 클래스 → 색종이 (종이류 정면·비닐 왼쪽·플라스틱 오른쪽), 색종이별 놓는 자세를 손으로 가르쳐 `drop_poses.json`에 저장, [자동 분리수거]로 하나씩 집어 놓기 (색종이 위 물체·두 번 실패한 물체 건너뜀). 회전 상자 모델(best_obb.onnx, 일반 상자 모델도 자동 구분) → 클래스별 처리 규칙(우유곽·요구르트병 손목 J5 회전, 클래스별 더 닫기, 버릴 위치) → 탑뷰 인식 → 상자 중심 픽셀(최근 5프레임 중앙값) → 관절 모델(pixel_ik_model.npz) → 집기. 집은 뒤 살짝 들어 바로 초기 자세 (90,150,0,0,90,30)로 (잡은 채, 똑바로 선 자세는 카메라에 부딪혀 안 거침), 이동 중 인식 정지 |
| `notebooks/pixel_goto.ipynb`, `pixel_goto.py` | 실시간 탑뷰 화면에서 클릭/슬라이더로 지점 선택 → 학습 모델 `pixel_ik_model.npz`가 관절 예측 → 이동 / 집기 후 초기 자세 복귀 / 놓기. 노트북에 코드가 들어 있어 npz만 있으면 됨 |
| `notebooks/pixel_move.ipynb`, `pixel_reach.py` | `pixel_joints.csv` 시연으로 탑뷰 픽셀 (u, v) → 관절값: J1은 회전축 기준 방향각 식, J2~J4는 회전축 거리 d 기준 가장 가까운 시연(이웃 보간). 접근·내려가기·집기·들어 올리기 |
| `notebooks/ik_collect.ipynb` | 학습형 역기구학 ① 시연 데이터 모으기: 탑뷰로 물체 위치 (r, θ) 측정 → 토크 끄고 손으로 집는 자세 맞추기 → 관절값 저장 (`ik_data.csv`) |
| `notebooks/ik_train.ipynb` | 학습형 역기구학 ② MLP 학습, 보간 방식과 K겹 교차검증 비교, `ik_model.npz`(+ONNX) 저장, 팔로 시험 |
| `notebooks/learned_ik.py` | numpy MLP(2→64→64→5, tanh, Adam), 보간 기준, `GraspIK.predict(r, θ)` (범위 밖이면 보간으로 대체) |
| `tests/test_object_tracker.py` | 카메라·로봇 없이 돌리는 시뮬레이션 테스트: 추적 수렴, 색종이·책상 처리, 점수 기반 목표 선택·바꾸기 (`python3 tests/test_object_tracker.py`) |
| `tests/test_collect_utils.py` | 수집 도구 테스트 (`python3 tests/test_collect_utils.py`) |
| `tests/test_dual_camera.py` | 카메라 2대 도구 테스트 (`python3 tests/test_dual_camera.py`) |
| `tests/test_top_calib.py` | 탑뷰 보정 테스트 (`python3 tests/test_top_calib.py`) |
| `tests/test_learned_ik.py` | 학습형 역기구학 테스트 (기울기 검사, 학습, 저장/불러오기, ONNX) |
| `tests/test_top_perception.py` | 탑뷰 인식(투표·순서·색종이 제외) 테스트 (`python3 tests/test_top_perception.py`) |
