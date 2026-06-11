# 🏙️ Eco DR City
### 강화학습 기반 공동주택 수요반응(Demand Response) 최적화 게임

공동주택 단지의 전력 수요반응(DR) 시스템을 강화학습으로 최적화하는 인터랙티브 시뮬레이션입니다.  
**Q-Learning, DQN, A2C** 세 알고리즘을 브라우저에서 직접 실행하고 실시간으로 비교할 수 있습니다.

> 🎓 Sogang University AI·SW 대학원 강화학습 프로젝트  
> 👥 인현정(A74050) · 한아로(A74059) · 선푸름(A74040)

---

## 🚀 실행 방법

### 방법 1 — 파일 더블클릭 (가장 간단)
```
index.html 파일을 더블클릭 → 브라우저에서 바로 실행
```
별도 설치 불필요. npm, Node.js, 서버 전혀 필요 없습니다.

### 방법 2 — GitHub Pages 배포
1. 이 저장소를 GitHub에 push
2. Settings → Pages → Branch: `main` / Folder: `/ (root)` 선택
3. `https://{username}.github.io/{repo-name}/` 에서 접속

### 방법 3 — 로컬 서버 실행 (선택)
```bash
# Python
python -m http.server 8080

# Node.js
npx serve .
```
브라우저에서 `http://localhost:8080` 접속

---

## 🎮 게임 조작

| 버튼 | 설명 |
|---|---|
| **선택 알고리즘 1 Step** | 선택한 알고리즘 1 스텝 진행 |
| **1 Episode 실행** | 선택 알고리즘 1 에피소드(24 스텝) 완료 |
| **전체 알고리즘 1 Step** | Q-Learning · DQN · A2C 동시 1 스텝 |
| **자동학습 시작/중지** | 세 알고리즘 자동 학습 (속도 슬라이더로 100ms~2000ms 조절 가능) |
| **전체 초기화** | 모든 에이전트·환경 리셋 |

---

## 🧠 환경 설계

### 상태 (State) — 5차원

| 요소 | 범위 | 설명 |
|---|---|---|
| time | 0–23 | 현재 시간 |
| power | 0–100 | 현재 전력 사용량 (kW) |
| prev_power | 0–100 | 이전 시간 전력 사용량 (kW) |
| discomfort | 0–50 | 누적 주민 불쾌도 |
| dr_event | 0/1 | DR 이벤트 발생 여부 (발생 확률 30%) |

### 행동 (Action) — 5가지

| 행동 | 명칭 | 에너지 절감 | 불쾌도 |
|---|---|---|---|
| 0 | Maintain | 없음 | 없음 |
| 1 | Lighting Control | ~5 kW | 소 |
| 2 | Cooling Control | ~15 kW | 중 |
| 3 | EV Delay | ~10 kW | 최소 |
| 4 | Auto DR | ~25 kW | 최대 |

### 보상 함수

```
R = α × E_save  −  β × D_step  −  γ × P_peak
```

- `D_step`: 해당 스텝의 불쾌도 증분 (누적값이 아닌 매 스텝 단위로 계산)

---

## 📊 알고리즘

| 알고리즘 | 방식 | 특징 |
|---|---|---|
| **Q-Learning** | Tabular, Off-policy | 상태 이산화, ε-greedy 탐험 |
| **DQN** | Linear Approx, Off-policy | 선형 Q-network + Replay buffer |
| **A2C** | Actor-Critic, On-policy | Advantage 기반, 엔트로피 보너스 |

---

## 📁 파일 구조

```
eco-dr-city/
└── index.html   # 전체 게임 (단일 파일, 외부 의존성 없음)
└── README.md
```

---

## 🔬 관련 연구

Python 기반 전체 학습 코드 (gymnasium + PyTorch):  
👉 [https://github.com/purumium/eco-dr-rl](https://github.com/purumium/eco-dr-rl)

## 구현 범위 안내

- Q-Learning은 이산 상태 기반 Q-table 방식으로 구현되어 있습니다.
- DQN은 브라우저 단일 HTML 실행을 위해 선형 Q 근사로 단순화했습니다. Replay Buffer(최대 100개)에서 매 스텝 4개 샘플을 무작위 추출하여 미니배치 학습을 수행합니다.
- A2C는 Actor-Critic 구조를 이해하기 위한 교육용 단순화 구현입니다. Critic 학습률은 Actor의 2배로 설정하여 Advantage 추정을 안정화했습니다. 배치 학습·optimizer·Advantage 정규화는 포함하지 않았습니다.
- 전력 차트는 선택 알고리즘의 최근 24스텝 히스토리와 알고리즘별 현재 전력 비교를 모두 표시합니다.
