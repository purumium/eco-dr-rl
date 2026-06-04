# =========================================================
# 공동주택 수요반응(DR) 강화학습 프로젝트
# =========================================================

import gymnasium as gym
from gymnasium import spaces

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from collections import deque
import random
import sys
from datetime import datetime


# =========================================================
# 1. 환경(Environment)
# =========================================================

class EcoDREnv(gym.Env):

    def __init__(
        self,
        alpha=1.0,
        beta=0.8,
        gamma_penalty=0.1,
        ablation=False
    ):

        super(EcoDREnv, self).__init__()

        self.action_space = spaces.Discrete(5)

        low = np.array([0, 0, 0, 0, 0], dtype=np.float32)
        high = np.array([23, 200, 200, 50, 1], dtype=np.float32)

        self.observation_space = spaces.Box(
            low,
            high,
            dtype=np.float32
        )

        # 보상 가중치
        self.alpha = alpha
        self.beta = 0.0 if ablation else beta
        self.gamma_penalty = gamma_penalty

        self.max_steps = 24

        self.action_names = {
            0: "Maintain",
            1: "Lighting Control",
            2: "Cooling Control",
            3: "EV Delay",
            4: "Auto DR"
        }

        self.np_random = None

    # -----------------------------------------------------
    # 상태 정규화
    # -----------------------------------------------------

    def normalize_state(self, state):

        scale = np.array(
            [24, 200, 200, 50, 1],
            dtype=np.float32
        )

        return state / scale

    # -----------------------------------------------------
    # 초기화
    # -----------------------------------------------------

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.np_random, _ = gym.utils.seeding.np_random(seed)

        self.time_step = 0

        self.power = 50 + self.np_random.uniform(-10, 10)

        self.prev_power = self.power

        self.discomfort = 0.0

        self.dr_event = self.np_random.choice(
            [0.0, 1.0],
            p=[0.7, 0.3]
        )

        state = np.array([
            0,
            self.power,
            self.prev_power,
            self.discomfort,
            self.dr_event
        ], dtype=np.float32)

        return self.normalize_state(state), {}

    # -----------------------------------------------------
    # 스텝 실행
    # -----------------------------------------------------

    def step(self, action):

        self.time_step += 1

        self.prev_power = self.power

        baseline = 70 if 18 <= self.time_step <= 22 else 50

        sensitivity = self.np_random.uniform(0.8, 1.5)

        e_save = 0.0

        # 행동 처리

        if action == 1:

            e_save = self.np_random.normal(5, 1)

            self.discomfort += 1.0 * sensitivity

        elif action == 2:

            e_save = self.np_random.normal(15, 3)

            self.discomfort += 3.0 * sensitivity

        elif action == 3:

            e_save = self.np_random.normal(10, 2)

            self.discomfort += 0.5 * sensitivity

        elif action == 4:

            e_save = self.np_random.normal(25, 5)

            self.discomfort += 5.0 * sensitivity

        # 현재 전력량 계산

        self.power = max(0.0, baseline - e_save)

        # 피크 패널티 계산

        peak_threshold = 70 if self.dr_event else 90

        p_peak = max(0.0, self.power - peak_threshold)

        # =================================================
        # 보상 함수
        # =================================================
        #
        # R_t =
        # α × 에너지절감량
        # - β × 주민불쾌도
        # - γ × 피크초과량
        #
        # =================================================

        reward = (
            self.alpha * e_save
            - self.beta * self.discomfort
            - self.gamma_penalty * p_peak
        )

        # 불쾌도 자연 회복

        self.discomfort = max(0.0, self.discomfort - 1.5)

        state = np.array([
            min(self.time_step, 23),
            self.power,
            self.prev_power,
            self.discomfort,
            self.dr_event
        ], dtype=np.float32)

        terminated = self.time_step >= self.max_steps

        info = {
            "energy_saved": float(e_save),
            "discomfort": float(self.discomfort),
            "peak_penalty": float(p_peak),
            "action_name": self.action_names[int(action)]
        }

        return (
            self.normalize_state(state),
            float(reward),
            terminated,
            False,
            info
        )


# =========================================================
# 2. Q-Learning
# =========================================================

class QLearningAgent:

    def __init__(
        self,
        state_bins=(24, 10, 10, 5, 2),
        n_actions=5,
        lr=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05,
        seed=0
    ):

        self.n_actions = n_actions

        self.lr = lr

        self.gamma = gamma

        self.epsilon = epsilon

        self.epsilon_decay = epsilon_decay

        self.epsilon_min = epsilon_min

        self.rng = np.random.default_rng(seed)

        self.q_table = np.zeros(
            state_bins + (n_actions,)
        )

    def discretize_state(self, state):

        time = min(int(state[0] * 24), 23)

        power = min(int((state[1] * 200) // 20), 9)

        prev_power = min(int((state[2] * 200) // 20), 9)

        discomfort = min(int((state[3] * 50) // 10), 4)

        dr_event = int(state[4])

        return (
            time,
            power,
            prev_power,
            discomfort,
            dr_event
        )

    def select_action(self, state):

        if self.rng.random() < self.epsilon:

            return int(
                self.rng.integers(self.n_actions)
            )

        ds = self.discretize_state(state)

        return int(np.argmax(self.q_table[ds]))

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        s = self.discretize_state(state)

        ns = self.discretize_state(next_state)

        q_value = self.q_table[s][action]

        target = reward

        if not done:

            target += (
                self.gamma *
                np.max(self.q_table[ns])
            )

        self.q_table[s][action] += (
            self.lr *
            (target - q_value)
        )

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon * self.epsilon_decay,
            self.epsilon_min
        )


# =========================================================
# 3. DQN
# =========================================================

class DQNNetwork(nn.Module):

    def __init__(self, state_dim, action_dim):

        super(DQNNetwork, self).__init__()

        self.net = nn.Sequential(

            nn.Linear(state_dim, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, action_dim)
        )

    def forward(self, x):

        return self.net(x)


class DQNAgent:

    def __init__(self, state_dim, action_dim):

        self.action_dim = action_dim

        self.gamma = 0.99

        self.lr = 0.001

        self.rng = np.random.default_rng(0)

        self.epsilon = 1.0

        self.epsilon_decay = 0.995

        self.epsilon_min = 0.05

        self.batch_size = 64

        self.memory = deque(maxlen=10000)

        self.device = torch.device("cpu")

        self.q_net = DQNNetwork(
            state_dim,
            action_dim
        ).to(self.device)

        self.target_net = DQNNetwork(
            state_dim,
            action_dim
        ).to(self.device)

        self.target_net.load_state_dict(
            self.q_net.state_dict()
        )

        self.optimizer = optim.Adam(
            self.q_net.parameters(),
            lr=self.lr
        )

    def select_action(self, state):

        if self.rng.random() < self.epsilon:

            return int(
                self.rng.integers(self.action_dim)
            )

        state = torch.FloatTensor(
            state
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():

            q_values = self.q_net(state)

        return int(
            torch.argmax(q_values, dim=1).item()
        )

    def store(self, transition):

        self.memory.append(transition)

    def train(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        (
            states,
            actions,
            rewards,
            next_states,
            dones
        ) = zip(*batch)

        states = torch.FloatTensor(np.array(states))

        actions = torch.LongTensor(actions).unsqueeze(1)

        rewards = torch.FloatTensor(rewards).unsqueeze(1)

        next_states = torch.FloatTensor(np.array(next_states))

        dones = torch.FloatTensor(dones).unsqueeze(1)

        current_q = self.q_net(states).gather(
            1,
            actions
        )

        with torch.no_grad():

            next_q = self.target_net(
                next_states
            ).max(1, keepdim=True)[0]

        target_q = rewards + (
            self.gamma *
            next_q *
            (1 - dones)
        )

        loss = nn.MSELoss()(
            current_q,
            target_q
        )

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

    def update_target(self):

        self.target_net.load_state_dict(
            self.q_net.state_dict()
        )

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon * self.epsilon_decay,
            self.epsilon_min
        )


# =========================================================
# 4. A2C(ActorCritic)
# =========================================================

class ActorCritic(nn.Module):

    def __init__(self, state_dim, action_dim):

        super(ActorCritic, self).__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU()
        )

        self.actor = nn.Sequential(
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )

        self.critic = nn.Linear(64, 1)

    def forward(self, x):

        x = self.shared(x)

        return self.actor(x), self.critic(x)


class A2CAgent:

    def __init__(self, state_dim, action_dim):

        self.gamma = 0.99

        self.device = torch.device("cpu")

        self.model = ActorCritic(
            state_dim,
            action_dim
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=0.001
        )

    def select_action(self, state):

        state = torch.FloatTensor(
            state
        ).unsqueeze(0)

        probs, value = self.model(state)

        dist = torch.distributions.Categorical(probs)

        action = dist.sample()

        log_prob = dist.log_prob(action)

        entropy = dist.entropy().mean()

        return (
            int(action.item()),
            log_prob,
            value,
            entropy
        )

    def train_step(
        self,
        log_prob,
        value,
        reward,
        next_value,
        done,
        entropy
    ):

        reward_tensor = torch.FloatTensor(
            [[reward]]
        )

        done_tensor = torch.FloatTensor(
            [[float(done)]]
        )

        target = (
            reward_tensor +
            self.gamma *
            next_value.detach() *
            (1 - done_tensor)
        )

        advantage = target - value

        actor_loss = (
            -log_prob *
            advantage.detach()
        )

        critic_loss = nn.MSELoss()(
            value,
            target
        )

        loss = (
            actor_loss +
            0.5 * critic_loss -
            0.01 * entropy
        )

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()


# =========================================================
# 5. 유틸리티 함수
# =========================================================

def moving_average(data, window=20):

    data = np.asarray(data)

    if len(data) < window:
        return data

    return np.convolve(
        data,
        np.ones(window) / window,
        mode="valid"
    )


# ---------------------------------------------------------
# 행동 시퀀스 압축
# ---------------------------------------------------------

def compress_actions(action_list):

    compressed = []

    count = 1

    for i in range(1, len(action_list) + 1):

        if (
            i < len(action_list)
            and action_list[i] == action_list[i - 1]
        ):
            count += 1

        else:

            if count > 1:

                compressed.append(
                    f"{action_list[i-1]} x{count}"
                )

            else:

                compressed.append(action_list[i - 1])

            count = 1

    return " -> ".join(compressed)


# ---------------------------------------------------------
# 최고 에피소드 평가
# ---------------------------------------------------------

def evaluate_with_trace(policy_fn, env, episodes=10):

    logs = []

    best_episode = None

    best_reward = -999999

    for ep in range(episodes):

        state, _ = env.reset(seed=1000 + ep)

        done = False

        total_reward = 0

        total_energy = 0

        total_discomfort = 0

        total_peak = 0

        actions = []

        while not done:

            action = policy_fn(state)

            next_state, reward, done, _, info = env.step(action)

            actions.append(info["action_name"])

            total_reward += reward

            total_energy += info["energy_saved"]

            total_discomfort += info["discomfort"]

            total_peak += info["peak_penalty"]

            state = next_state

        episode_result = {

            "Episode": ep,

            "Reward": total_reward,

            "Energy": total_energy,

            "Discomfort": total_discomfort,

            "Peak": total_peak,

            "Actions": actions
        }

        logs.append(episode_result)

        if total_reward > best_reward:

            best_reward = total_reward

            best_episode = episode_result

    return logs, best_episode


# ---------------------------------------------------------
# best policy 요약
# ---------------------------------------------------------

def summarize_best_episode(best_ep):

    return {

        "Best Episode": best_ep["Episode"],

        "Best Total Reward": round(
            best_ep["Reward"],
            2
        ),

        "Best Action Pattern": compress_actions(
            best_ep["Actions"]
        ),

        "Energy Saved": round(
            best_ep["Energy"],
            2
        ),

        "Discomfort": round(
            best_ep["Discomfort"],
            2
        ),

        "Peak Penalty": round(
            best_ep["Peak"],
            2
        )
    }


# =========================================================
# 6. 학습(training)
# =========================================================

# 결과 폴더 생성
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
RESULT_DIR = os.path.join("results", f"{timestamp}_eco_dr_result")
os.makedirs(RESULT_DIR, exist_ok=True)

# 터미널 출력을 파일에도 동시에 저장
class Tee:
    def __init__(self, file):
        self.file = file
        self.terminal = sys.stdout
    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)
    def flush(self):
        self.terminal.flush()
        self.file.flush()

_log = open(os.path.join(RESULT_DIR, "output.txt"), "w", encoding="utf-8")
sys.stdout = Tee(_log)

env = EcoDREnv()

state_dim = env.observation_space.shape[0]

action_dim = env.action_space.n

episodes = 5000

results = {}


# =========================================================
# Q-learning 학습
# =========================================================

print("\nTraining Q-Learning")

ql_agent = QLearningAgent(seed=0)

ql_rewards = []

for ep in range(episodes):

    state, _ = env.reset(seed=ep)

    done = False

    total_reward = 0

    while not done:

        action = ql_agent.select_action(state)

        next_state, reward, done, _, _ = env.step(action)

        ql_agent.update(
            state,
            action,
            reward,
            next_state,
            done
        )

        state = next_state

        total_reward += reward

    ql_agent.decay_epsilon()

    ql_rewards.append(total_reward)

results["Q-Learning"] = ql_rewards

# 최고 정책 평가

ql_logs, ql_best = evaluate_with_trace(
    lambda s: int(
        np.argmax(
            ql_agent.q_table[
                ql_agent.discretize_state(s)
            ]
        )
    ),
    env
)

print("\nQ-Learning best policy summary:")

print(summarize_best_episode(ql_best))


# =========================================================
# DQN 학습
# =========================================================

print("\nTraining DQN")

dqn_agent = DQNAgent(
    state_dim,
    action_dim
)

dqn_rewards = []

for ep in range(episodes):

    state, _ = env.reset(seed=ep)

    done = False

    total_reward = 0

    while not done:

        action = dqn_agent.select_action(state)

        next_state, reward, done, _, _ = env.step(action)

        dqn_agent.store(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

        dqn_agent.train()

        state = next_state

        total_reward += reward

    if ep % 10 == 0:

        dqn_agent.update_target()

    dqn_agent.decay_epsilon()

    dqn_rewards.append(total_reward)

results["DQN"] = dqn_rewards

# 최고 정책 평가

def dqn_policy(state):

    with torch.no_grad():

        s = torch.FloatTensor(state).unsqueeze(0)

        q_values = dqn_agent.q_net(s)

        return int(
            torch.argmax(q_values, dim=1).item()
        )

dqn_logs, dqn_best = evaluate_with_trace(
    dqn_policy,
    env
)

print("\nDQN best policy summary:")

print(summarize_best_episode(dqn_best))


# =========================================================
# A2C 학습
# =========================================================

print("\nTraining A2C")

a2c_agent = A2CAgent(
    state_dim,
    action_dim
)

a2c_rewards = []

for ep in range(episodes):

    state, _ = env.reset(seed=ep)

    done = False

    total_reward = 0

    while not done:

        (
            action,
            log_prob,
            value,
            entropy
        ) = a2c_agent.select_action(state)

        next_state, reward, done, _, _ = env.step(action)

        next_state_tensor = torch.FloatTensor(
            next_state
        ).unsqueeze(0)

        _, next_value = a2c_agent.model(
            next_state_tensor
        )

        a2c_agent.train_step(
            log_prob,
            value,
            reward,
            next_value,
            done,
            entropy
        )

        state = next_state

        total_reward += reward

    a2c_rewards.append(total_reward)

results["A2C"] = a2c_rewards

# 최고 정책 평가

def a2c_policy(state):

    with torch.no_grad():

        s = torch.FloatTensor(state).unsqueeze(0)

        probs, _ = a2c_agent.model(s)

        return int(
            torch.argmax(probs, dim=1).item()
        )

a2c_logs, a2c_best = evaluate_with_trace(
    a2c_policy,
    env
)

print("\nA2C best policy summary:")

print(summarize_best_episode(a2c_best))


# =========================================================
# Ablation Study : Q-learning
# =========================================================

print("\nAblation Study")

ablation_env = EcoDREnv(ablation=True)

ablation_agent = QLearningAgent(seed=42)

ablation_rewards = []

for ep in range(episodes):

    state, _ = ablation_env.reset(seed=ep)

    done = False

    total_reward = 0

    while not done:

        action = ablation_agent.select_action(state)

        next_state, reward, done, _, _ = ablation_env.step(action)

        ablation_agent.update(
            state,
            action,
            reward,
            next_state,
            done
        )

        state = next_state

        total_reward += reward

    ablation_agent.decay_epsilon()

    ablation_rewards.append(total_reward)

results["Q-Learning (β=0)"] = ablation_rewards

# 최고 정책 평가

ablation_logs, ablation_best = evaluate_with_trace(
    lambda s: int(
        np.argmax(
            ablation_agent.q_table[
                ablation_agent.discretize_state(s)
            ]
        )
    ),
    ablation_env
)

print("\nAblation best policy summary:")

print(summarize_best_episode(ablation_best))


# =========================================================
# 7. 최종 결과 표
# =========================================================

final_results = []

for algo, rewards in results.items():

    final_results.append({

        "Algorithm": algo,

        "Reward Mean": np.mean(rewards),

        "Reward Std": np.std(rewards),

        "Best Episode Reward": np.max(rewards)
    })

df = pd.DataFrame(final_results)

print("\nFinal Results")

print(df.to_string(index=False))


# =========================================================
# 8. 학습 곡선
# =========================================================

plt.figure(figsize=(12, 6))

for name, rewards in results.items():

    rewards = np.array(rewards)

    plt.plot(
        rewards,
        alpha=0.15
    )

    smooth = moving_average(
        rewards,
        window=20
    )

    plt.plot(
        range(len(smooth)),
        smooth,
        label=name,
        linewidth=2
    )

plt.title("Training Reward Curves")

plt.xlabel("Episode")

plt.ylabel("Reward")

plt.legend()

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.7
)

plt.tight_layout()

plt.savefig(os.path.join(RESULT_DIR, "learning_curves.png"), dpi=150, bbox_inches="tight")
plt.close()


# =========================================================
# 9. 최종 막대그래프
# =========================================================

plt.figure(figsize=(10, 5))

plt.bar(
    df["Algorithm"],
    df["Reward Mean"]
)

plt.title("RL Algorithm Comparison")

plt.ylabel("Average Reward")

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.7
)

plt.tight_layout()

plt.savefig(os.path.join(RESULT_DIR, "algorithm_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()

# 로그 파일 닫기 및 stdout 복원
sys.stdout = _log.terminal
_log.file.close()
print(f"\n결과 저장 완료: {RESULT_DIR}/")