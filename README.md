# 해금(Haegeum): UAV/UGV 통합 VAE 이상탐지와 Red Agent 공격 시뮬레이션

[![test](https://github.com/gawbi/haegeum-addon/actions/workflows/test.yml/badge.svg)](https://github.com/gawbi/haegeum-addon/actions/workflows/test.yml)

드론(UAV)과 지상 로봇(UGV)의 센서 값이 위조됐는지를 기체 안에서 실시간으로 판정하는 방어 모듈과, 그 방어를 시험하는 4단계 자동 공격 캠페인(Red Agent)을 담은 저장소입니다. 정상 센서 패턴만 학습한 VAE의 재구성 오차로 이상을 찾고, 피처별 기여도로 어떤 센서가 공격받았는지 가립니다.

DAH 2026(국방 AI 해커톤) 출전작이며, 팀 해금의 통합 시스템 가운데 L1 방어와 Red Agent 모듈 부분입니다.

모든 공격과 방어 코드는 합성 데이터 기반 시뮬레이션이며, ROS2 토픽 메시지 위조와 변조 실험에 한정됩니다. 실제 무기체계나 실기체에 대한 운용 정보는 없습니다.

![시스템 아키텍처](docs/images/architecture_diagram.png)

VAE 구조, 센서 융합 로직, 공격 단계별 파라미터, MITRE ATT&CK for ICS와 STANAG 4586 대응표는 [docs/구조와_위협모델.md](docs/구조와_위협모델.md)에 있습니다.

## 핵심 결과

합성 센서 데이터 기준입니다. 전체 분석은 [docs/실험결과_상세.md](docs/실험결과_상세.md)에 있습니다.

| | UAV | UGV |
|---|---|---|
| 명목 강도 공격 AUC | 1.0000 | 1.0000 |
| 공격으로 가득 찬 윈도우 Recall | 1.0000 | 1.0000 |
| 탐지 한계 근방 AUC | 0.8322 | 0.8271 |
| 탐지 하한 (편향 크기) | GPS 0.1σ, 고도 2σ | GPS 1σ, 휠 2σ |
| p99 추론 지연 (batch=1, CPU) | 0.119 ms | 0.041 ms |
| INT8 양자화 시 모델 크기 | -70.9 % | -71.4 % |

센서 발행 주기가 10 Hz(샘플당 예산 100 ms)이므로 p99 기준 예산의 0.12 % 이하를 씁니다.
양자화 후에도 탐지 F1은 전 공격에서 변하지 않습니다.

판정 근거를 보여주려고 SHAP을 붙이다가, 예전에 돌렸던 분석에 오류가 있던 걸 발견했습니다. 그냥 넘어가지 않고 다시 돌려서 고쳤습니다.

### 알아둘 것 세 가지

첫째, 임계값은 현재 최적이 아닙니다. 기본값 1.2301(UAV)은 "정상 점수 95 퍼센타일" 규칙으로 정한 값인데,
정상 점수 최댓값 1.4553보다 낮습니다. 명목 강도 공격에서는 [1.4553, 22.1077] 구간이 정상과 공격을 완전히
분리하므로, 임계값을 그 구간으로 올리면 Recall 1.0을 유지한 채 오탐률이 3.26 %에서 0 %가 됩니다.
현재 값은 파레토 열위이며, 기본값을 바꾸지 않고 근거만 문서화했습니다.

둘째, 기존에 보고하던 Recall 0.714는 모델의 미탐률이 아닙니다. 공격이 한 샘플도 주입되지 않은 윈도우까지
양성으로 라벨링한 결과입니다. 미탐 707건 중 693건(98.0 %)이 이 경우이고, 공격으로 가득 찬 윈도우의
미탐은 0건입니다. 초기 README의 설명("경계 윈도우 때문")은 틀렸으며 상세 문서에서 정정했습니다.

셋째, 전부 합성 데이터입니다. AUC 1.0은 모델이 뛰어나다는 뜻이 아니라 데이터가 쉽다는 뜻입니다.
실제 GPS 스푸핑 데이터셋 검증은 하지 않았습니다. 이 한계를 다루기 위해 아래 추가 연구에서
물리 시뮬레이션 데이터를 도입했습니다.

## 추가 연구 (2026-10): 제로데이 공격과 물리 시뮬레이션

위 결과가 쉬운 데이터에서 나왔다는 세 번째 한계를 다룬 후속 실험 두 가지입니다.

### 제로데이 공격 5종

학습에 없던 공격 패턴(GPS 동결, 재전송, 느린 드리프트 2종, 전체 센서 동결)을 기존 UAV VAE에 주입했습니다. `make zeroday`로 다시 돌릴 수 있고, 자세한 내용은 [docs/제로데이_상세.md](docs/제로데이_상세.md)에 있습니다.

| 공격 | Recall | 탐지 지연 | 비고 |
|---|---|---|---|
| GPS 동결 / 재전송 | 1.000 | 0 ms | residual(GPS−IMU) 불일치로 탐지. residual을 빼면 Recall 0 |
| GPS 드리프트 0.02 / 0.005 per step | 1.000 / 0.989 | 900 / 2,100 ms | 느릴수록 늦게 잡힘 |
| 전체 센서 동결 | 0.000 | 미탐 | 20행이 동일하면 복원이 가장 쉬워 점수가 정상 최솟값 아래로 내려감. `score > threshold` 단방향 규칙의 구조적 사각지대 |

### MuJoCo UGV 시뮬레이션

난수 합성 데이터 대신 물리 엔진 위에서 차동구동 UGV를 주행시키고, GPS 스푸핑을 측정 계층에 주입해
제어기로 되먹였습니다. 속은 GPS를 따라 차량이 실제로 경로를 이탈합니다. 이 장면을 담은 영상 `sim/out/demo_gps_spoof.mp4`는 저장소에 올리지 않았고 `make sim-video`로 만듭니다.
이 데이터로 VAE를 재학습하자 기존 10개 피처는 위치 수준 스푸핑에 거의 무력했고, GPS 위치와
휠 오도메트리의 잔차 2개를 추가하면 잡혔습니다. 자세한 내용은 [sim/README.md](sim/README.md)와 [sim/docs_feature_comparison.md](sim/docs_feature_comparison.md)에 있습니다.

| 공격 (시뮬레이션) | 10 피처 Recall | 12 피처(+위치 잔차) Recall |
|---|---|---|
| GPS 고정 편향 4 m | 0.029 | 0.732 |
| GPS 점진 드리프트 0.25 m/s | 0.289 | 1.000 |
| GPS 동결 | 0.000 | 1.000 |

![10피처 vs 12피처](sim/out/feature_comparison.png)

속도와 가속도만 보는 피처 집합은 경로를 통째로 평행이동시키는 공격을 볼 수 없습니다.
문제는 모델이 아니라 피처 설계였고, 난수 데이터에서는 이 사실이 드러나지 않았습니다.

## 안 된 것과 한계

- 합성 데이터 기반입니다. 정상 데이터와 공격 데이터를 시뮬레이션으로 만들었습니다. 실제 GPS 스푸핑 공개 데이터셋(예: Mendeley DOI 10.17632/z7dj3yyzt8.3)으로 바꿔 검증해야 합니다.
- 전체 센서 동결은 잡지 못합니다(Recall 0.000). 20행이 모두 같으면 복원이 가장 쉬워 점수가 정상 최솟값 아래로 내려갑니다. `score > threshold` 한쪽 방향 규칙의 구조적 사각지대입니다.
- MuJoCo 실험도 여전히 시뮬레이션입니다(평지, 무슬립, 단일 seed). 10 s 앵커 시정수 때문에 지속 편향은 약 48 s 후 점수가 임계값 아래로 돌아옵니다.
- 약한 편향은 탐지하지 못합니다. 정상 피처 표준편차 기준 GPS 0.1σ 미만, 고도와 휠 1σ 미만의 편향은 AUC가 0.5\~0.8 대로 떨어져 사실상 탐지 범위 밖입니다. 임계값을 내려 잡는 것은 해법이 아닙니다(오경보율이 비례해 폭증). 멀티스케일 윈도우, 변화율 기반 보조 탐지, 다른 센서 계층과의 융합이 필요합니다.
- 경계 구간에서 탐지가 늦습니다. 슬라이딩 윈도우 특성상 공격 시작 직후 윈도우에는 정상 데이터가 섞입니다. 다만 실측해 보면 20샘플 중 1\~2샘플만 오염돼도 탐지되어 지연은 100\~200 ms 수준이고, 점진적 공격에서만 300\~600 ms로 늘어납니다([docs/실험결과_상세.md](docs/실험결과_상세.md) 3-d).
- 점진적 스푸핑에 약합니다. 값을 아주 천천히 올리는 공격에서 지연이 커집니다(최대 500 ms 관측). 온라인 임계값 적응이나 변화율(rate) 기반 보조 탐지가 필요합니다.
- 임계값 기본값과 권고치가 다릅니다. 코드 기본값은 기존 실험과의 연속성을 위해 정상 95th percentile을 유지했습니다. 그러나 ROC 분석상 이 값은 정상 점수 최댓값보다 낮아 파레토 열위이며, 명목 강도 공격만 고려하면 UAV 1.4553 / UGV 1.4393 이상으로 올리는 편이 낫습니다(Recall 손실 0, FPR 0). 실데이터로 정상 분포를 다시 재기 전까지는 기본값을 바꾸지 않고 근거만 문서화했습니다.
- 오경보율 검증에 한계가 있습니다. 평가에 쓴 정상 데이터는 981 윈도우(10 Hz 기준 98초)뿐이라 0.1 % 미만의 FPR은 측정 자체가 불가능합니다. 실제 운용 기준(시간당 1건 미만 등)을 주장하려면 수십 시간 분량의 실제 정상 데이터가 필요합니다.
- 오탐이 조금 남습니다. 분산이 큰 피처(`residual`, `pitch_rate`)에서 소수의 오탐이 남습니다. 피처별 정규화나 robust threshold로 줄일 수 있습니다.
- 평가 라벨을 정정한 이력이 있습니다. 초기 노트북 평가는 공격 시계열 전체를 양성으로 라벨링해 Recall 0.714를 기록했습니다. 원인 분해 결과 그 FN의 98 %가 공격이 주입되지 않은 윈도우였습니다([docs/실험결과_상세.md](docs/실험결과_상세.md) 3-d). 노트북 자체의 라벨링은 이력 보존을 위해 그대로 두고, 교정된 평가를 별도로 제시합니다.
- 레이더 융합은 검증하지 못했습니다. 레이더와 카메라 융합 로직은 구현되어 있으나 정량 평가는 하지 않았습니다.
- 지연시간은 추론 커널만 측정했습니다. ROS2/DDS 전송 지연, 실제 온보드 SoC(Jetson 계열 등)에서의 재측정, 다중 노드 동시 구동 시의 간섭은 포함되지 않았습니다.
- 강한 공격에서는 설명이 무너집니다. 점수가 임계값의 수백 배를 넘는 구간에서 기존 피처별 재구성 오차 휴리스틱의 원인 지목이 무너지는 것을 SHAP 대조로 확인했습니다([explainability/README.md](explainability/README.md)). 온보드 경량 설명 기법의 개선이 필요합니다.

## 돌리는 법

```bash
git clone https://github.com/gawbi/haegeum-addon.git && cd haegeum-addon
pip install -r requirements.txt
make test          # 테스트 133개 (약 5초)
make benchmark     # 추론 지연 측정
```

ROS2 없이도 전부 동작합니다. 나머지 타깃은 아래와 같습니다.

```bash
# 로컬 (CPU)
make setup        # requirements.txt 설치
make test         # pytest 단위 테스트 (ROS2 불필요)
make benchmark    # 지연시간, 처리량, 양자화 벤치마크. 결과는 benchmarks/results.json
make explain      # SHAP 설명가능성 분석. 결과는 explainability/shap_results.json
make figures      # UGV 피처별 기여도 그림 재생성. 결과는 docs/images/ugv_feature_contribution.png
make attacks      # 기존 복합, 점진적 공격 실험 재실행
make threshold    # ROC 기반 임계값 선택 근거. 결과는 analysis/threshold_results.json
make reproduce    # test + benchmark + explain + figures + threshold 전체

# Docker (CPU 전용 이미지, ROS2 불필요)
make docker-build           # = docker build -t haegeum-addon:cpu .
make docker-run             # 컨테이너에서 make reproduce
make docker-test            # 컨테이너에서 make test
```

- 난수 시드는 `utils/seed.py`의 `set_seed(42)`로 python, numpy, torch를 함께 고정합니다.
- `benchmarks/`, `explainability/`, `analysis/`, `tests/`는 모두 ROS2 없이 동작합니다. `utils/load_model.py`가 rclpy가 없을 때만 최소 스텁을 주입해 `anomaly_detector.py` 원본을 수정하지 않고 동일한 `VAE` 클래스와 `vae_*.pth` 가중치를 로드합니다.
- 지연시간은 하드웨어와 부하에 따라 달라지므로, 다시 잴 때는 `results.json`의 `meta.environment`와 함께 읽어야 합니다.

`tests/`에 pytest 기준 133개 케이스가 있습니다(2026-12-30에 깨끗한 환경에서 다시 세어 133개 모두 통과. 예전에 적은 106개는 제로데이 공격 테스트를 더하기 전 숫자입니다). 푸시마다 GitHub Actions가 같은 테스트를 돌립니다. 호스트(Python 3.14.3)와 Docker 이미지(Python 3.12) 양쪽에서 전부 통과하고, 실행 시간은 약 5초입니다. 테스트 파일마다 무엇을 고정하는지는 [docs/테스트와_저장소구조.md](docs/테스트와_저장소구조.md)에 있습니다.

### 심화 실험 (ROS2 불필요)

```bash
pip install torch numpy matplotlib
python advanced_attacks.py
# docs 결과 PNG 3종과 advanced_attack_results.json을 다시 만든다
```

### ROS2 노드 (haegeum 통합 환경)

```bash
# 의존성
pip install torch numpy   # + ROS2 rclpy 환경

# 방어: anomaly_detector (UGV / UAV)
ros2 run haegeum_addon anomaly_detector --ros-args -p platform:=ugv -p robot_id:=ugv_01
ros2 run haegeum_addon anomaly_detector --ros-args -p platform:=uav -p robot_id:=uav_01

# 융합
ros2 run haegeum_addon target_fusion

# 공격 시뮬레이션
ros2 run haegeum_addon red_agent --ros-args -p swarm_size:=6

# 정상 센서 발행 (테스트)
ros2 run haegeum_addon sensor_publisher --ros-args -p platform:=ugv
```

`haegeum_interfaces` 커스텀 메시지가 없으면 각 노드는 콘솔 출력 시뮬레이션 모드로 동작합니다.

### VAE 재학습

`UGV_anomaly_vae.ipynb`와 `UAV_anomaly_vae_SEAD.ipynb`를 Google Colab에서 실행하면 합성 데이터로 VAE를 학습하고 `vae_*.pth`를 생성합니다.

## 파일 설명

- `anomaly_detector.py`: L1 VAE 이상탐지 ROS2 노드 (GPS/IMU와 레이더 융합)
- `target_fusion.py`: L2 다중 소스(레이더, VAE, 카메라) 가중 융합 노드
- `red_agent.py`: 4단계 자동 공격 캠페인 (RECON, EW, SWARM, PAYLOAD 순)
- `advanced_attacks.py`: 복합 공격과 점진적 공격 탐지 심화 실험
- `zeroday_attacks.py`: 제로데이 공격 5종 실험
- `sensor_publisher.py`, `ugv_agent.py`, `ugv_patrol.py`: 정상 센서 발행, UGV 상태 발행과 임무 수신, 순찰 웨이포인트 관리
- `analysis/`: ROC 기반 임계값 선택 근거와 Recall 원인 분해
- `benchmarks/`: CPU 추론 지연시간, 처리량, 양자화 벤치마크 ([benchmarks/README.md](benchmarks/README.md))
- `explainability/`: SHAP 기여도 분석 ([explainability/README.md](explainability/README.md))
- `sim/`: MuJoCo UGV 시뮬레이션 ([sim/README.md](sim/README.md))
- `tests/`: pytest 단위 테스트 133개
- `vae_uav.pth`, `vae_ugv.pth`: 학습된 VAE 가중치

전체 트리는 [docs/테스트와_저장소구조.md](docs/테스트와_저장소구조.md)에 있습니다.

## 더 읽을거리

- [docs/실험결과_상세.md](docs/실험결과_상세.md): 공격별 성능, ROC 기준 5종 비교, 탐지 하한 스윕, Recall 분해
- [docs/실시간성능_상세.md](docs/실시간성능_상세.md): 지연 분포, 배치별 처리량, 양자화 전후 비교
- [docs/설명가능성_상세.md](docs/설명가능성_상세.md): SHAP 기여도, 기존 분석과의 대조
- [docs/제로데이_상세.md](docs/제로데이_상세.md): 제로데이 공격 5종 실험
- [docs/구조와_위협모델.md](docs/구조와_위협모델.md): 시스템 구조, VAE 구조, 위협 모델, 기술 스택

## 참고

- MITRE ATT&CK for ICS: https://attack.mitre.org/matrices/ics/
- STANAG 4586: UAV 지상통제 스테이션 인터페이스 표준
