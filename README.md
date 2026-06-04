# Eco DR City
### 강화학습 기반 공동주택 수요반응(Demand Response) 최적화

공동주택 단지의 전력 수요반응(DR) 시스템을 강화학습으로 최적화하는 연구 프로젝트입니다.  
Q-Learning, DQN, A2C 세 알고리즘을 직접 구현하여 에너지 절감·주민 쾌적도·피크 억제를 동시에 최적화합니다.

---

## 빠른 시작

```bash
# 1. 패키지 설치
pip install -r requirements.txt

# 2. 학습 실행
python main.py
```

실행이 완료되면 `results/{timestamp}_eco_dr_result/` 폴더에 결과가 자동 저장됩니다.

---

## 프로젝트 구조

```
reinforcement/
├── main.py                      # 메인 학습 실행 파일
├── requirements.txt             # 의존 패키지 목록
└── results/                     # 실행 결과 저장 폴더
    └── {timestamp}_eco_dr_result/
        ├── output.txt               # 학습 결과 및 Best Policy 요약
        ├── learning_curves.png      # 에피소드별 보상 학습 곡선
        └── algorithm_comparison.png # 알고리즘 평균 보상 비교
```

---

## 환경 설계

### 상태 (State)

에이전트는 매 스텝 5차원 상태를 관찰합니다.

| 요소 | 범위 | 설명 |
|---|---|---|
| time | 0 – 23 | 현재 시간 |
| power | 0 – 200 | 현재 전력 사용량 (kW) |
| prev_power | 0 – 200 | 이전 시간 전력 사용량 (kW) |
| discomfort | 0 – 50 | 누적 주민 불쾌도 |
| dr_event | 0 / 1 | DR 이벤트 발생 여부 (발생 확률 30%) |

### 행동 (Action)

| 행동 | 명칭 | 에너지 절감 분포 | 불쾌도 증가 |
|---|---|---|---|
| 0 | Maintain | 없음 | 없음 |
| 1 | Lighting Control | N(5, 1) | 소 |
| 2 | Cooling Control | N(15, 3) | 중 |
| 3 | EV Delay | N(10, 2) | 최소 |
| 4 | Auto DR | N(25, 5) | 최대 |

### 보상 함수

```
R = α × E_save  −  β × D_user  −  γ × P_peak
```

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| α (alpha) | 1.0 | 에너지 절감 보상 가중치 |
| β (beta) | 0.8 | 불쾌도 패널티 가중치 |
| γ (gamma_penalty) | 0.1 | 피크 패널티 가중치 |

---

## 알고리즘

| 알고리즘 | 방식 | 주요 구현 특징 |
|---|---|---|
| Q-Learning | Tabular, Off-policy | 상태 이산화 (24×10×10×5×2), Q-table 크기 24,000 |
| DQN | Neural Network, Off-policy | Experience Replay (10,000), Target Network (10 ep마다 동기화) |
| A2C | Actor-Critic, On-policy | 공유 레이어, 엔트로피 보너스 (0.01) |
| Q-Learning (β=0) | Ablation | 불쾌도 패널티 제거 — 보상 설계 영향 검증용 |

---

## 실행 방법

### 하이퍼파라미터 변경

`main.py`의 `EcoDREnv` 클래스 기본값을 수정합니다.

```python
class EcoDREnv(gym.Env):
    def __init__(
        self,
        alpha=1.0,          # 에너지 절감 보상 가중치
        beta=0.8,           # 불쾌도 패널티 가중치
        gamma_penalty=0.1,  # 피크 패널티 가중치
        ablation=False      # True 시 불쾌도 패널티 제거
    ):
```

에피소드 수는 학습 섹션에서 변경합니다.

```python
episodes = 5000  # 원하는 수로 변경
```

## 실험 결과 요약

β=0.3 조건, 5000 에피소드 기준 최고 성능입니다.

| 알고리즘 | 평균 보상 | 표준편차 | 비고 |
|---|---|---|---|
| Q-Learning | 215.0 | 32.9 | β ≤ 0.5 에서 양수 달성 |
| **DQN** | **311.8** | **35.2** | 모든 β 조건에서 가장 안정적 |
| A2C | 218.3 | 42.6 | β = 0.3 에서만 양수 달성 |
| Q-Learning (β=0) | 372.8 | 34.9 | 불쾌도 무시 조건 (비교용) |

### 주요 발견

- **β(불쾌도 가중치)** 가 학습 성능을 결정하는 핵심 파라미터입니다.
- β=0.3에서 세 알고리즘 모두 양수 보상을 달성하였습니다.
- **DQN** 은 β 변화에 따라 정책을 합리적으로 전환합니다 (β↑ → EV Delay 중심 수렴).
- **A2C** 는 gradient clipping 미적용으로 인한 policy collapse가 발생합니다.
- 에피소드가 늘어날수록 DQN의 표준편차가 감소하며 안정적으로 수렴합니다.

---

## 개발 환경

| 항목 | 버전 |
|---|---|
| Python | 3.10 이상 권장 |
| gymnasium | 1.3.0 |
| torch | 2.11.0 |
| numpy | 2.4.6 |
| pandas | 3.0.3 |
| matplotlib | 3.10.9 |
