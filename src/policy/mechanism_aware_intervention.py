import json
import pickle
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO


class MechanismAwareInterventionPolicy:
    """
    Prefix-triggered multi-step damped intervention

    핵심 아이디어
    1. PPO가 raw action 예측
    2. (state, raw_action)을 KMeans cluster로 변환
    3. 최근 cluster history가 상위 failure mechanism의 prefix와 일치하면 조기 trigger
    4. trigger 후 recovery_horizon step 동안 damping intervention 유지
    """

    def __init__(
        self,
        model_path: str,
        kmeans_path: str,
        mechanisms_path: str,
        beta: float = 0.3,
        stronger_beta: float = 0.1,
        recovery_horizon: int = 4,
        top_k: int = 4,
        prefix_min_length: int = 1,
    ):
        self.model_path = Path(model_path)
        self.kmeans_path = Path(kmeans_path)
        self.mechanisms_path = Path(mechanisms_path)

        self.beta = float(beta)
        self.stronger_beta = float(stronger_beta)
        self.recovery_horizon = int(recovery_horizon)
        self.top_k = int(top_k)
        self.prefix_min_length = int(prefix_min_length)

        if not (0.0 <= self.stronger_beta <= self.beta <= 1.0):
            raise ValueError("0 <= stronger_beta <= beta <= 1 이어야 한다.")
        if self.recovery_horizon < 1:
            raise ValueError("recovery_horizon은 1 이상이어야 한다.")
        if self.top_k <= 0:
            raise ValueError("top_k는 1 이상이어야 한다.")
        if self.prefix_min_length < 1:
            raise ValueError("prefix_min_length는 1 이상이어야 한다.")

        self.policy = PPO.load(str(self.model_path))

        with open(self.kmeans_path, "rb") as f:
            self.kmeans = pickle.load(f)

        with open(self.mechanisms_path, "r") as f:
            mechanisms = json.load(f)

        mechanisms = mechanisms[: self.top_k]
        self.mechanisms = [tuple(m["mechanism"]) for m in mechanisms]

        self.max_mechanism_len = max((len(m) for m in self.mechanisms), default=1)
        self.cluster_history: deque[int] = deque(maxlen=self.max_mechanism_len)
        self.prev_action: np.ndarray | None = None

        # KMeans predict dtype 정합성
        self.kmeans_dtype = getattr(self.kmeans.cluster_centers_, "dtype", np.float64)

        # trigger 후 multi-step recovery 상태
        self.recovery_steps_left = 0

    def reset(self) -> None:
        self.cluster_history.clear()
        self.prev_action = None
        self.recovery_steps_left = 0

    def _state_action_vector(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=self.kmeans_dtype).reshape(-1)
        action = np.asarray(action, dtype=self.kmeans_dtype).reshape(-1)
        vec = np.concatenate([state, action], axis=0).reshape(1, -1)
        return np.ascontiguousarray(vec, dtype=self.kmeans_dtype)

    def _predict_cluster(self, state: np.ndarray, action: np.ndarray) -> int:
        vec = self._state_action_vector(state, action)
        return int(self.kmeans.predict(vec)[0])

    def _detect_prefix_trigger(self) -> bool:
        """
        mechanism 전체 일치가 아니라 prefix 일치로 조기 개입한다.
        예:
        mechanism = [13, 8, 13]
        history tail = [13] 또는 [13, 8] 이면 trigger 가능
        """
        history = tuple(self.cluster_history)

        if not history:
            return False

        for mechanism in self.mechanisms:
            max_prefix_len = len(mechanism) - 1
            if max_prefix_len < self.prefix_min_length:
                continue

            for prefix_len in range(self.prefix_min_length, max_prefix_len + 1):
                prefix = mechanism[:prefix_len]
                if len(history) >= prefix_len and history[-prefix_len:] == prefix:
                    return True

        return False

    def _apply_damped_action(self, raw_action: np.ndarray, beta: float) -> np.ndarray:
        if self.prev_action is None:
            return raw_action
        return beta * raw_action + (1.0 - beta) * self.prev_action

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, bool]:
        """
        반환값
        - action: 최종 실행 action
        - triggered_now: 이번 step에서 prefix-trigger가 새로 발생했는지 여부
        """
        raw_action, _ = self.policy.predict(obs, deterministic=deterministic)
        raw_action = np.asarray(raw_action, dtype=np.float32)

        cluster = self._predict_cluster(obs, raw_action)
        self.cluster_history.append(cluster)

        triggered_now = self._detect_prefix_trigger()

        if triggered_now:
            self.recovery_steps_left = self.recovery_horizon

        if self.recovery_steps_left > 0 and self.prev_action is not None:
            if triggered_now:
                action = self._apply_damped_action(raw_action, self.stronger_beta)
            else:
                action = self._apply_damped_action(raw_action, self.beta)
            self.recovery_steps_left -= 1
        else:
            action = raw_action

        self.prev_action = np.asarray(action, dtype=np.float32)
        return self.prev_action.copy(), triggered_now


def run_intervention_episode(
    env_id: str,
    policy_wrapper: MechanismAwareInterventionPolicy,
    seed: int = 0,
    deterministic: bool = True,
) -> dict[str, Any]:
    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)
    policy_wrapper.reset()

    done = False
    total_reward = 0.0
    steps = 0
    trigger_count = 0
    failed = False

    while not done:
        action, triggered = policy_wrapper.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, _ = env.step(action)

        total_reward += float(reward)
        steps += 1

        if triggered:
            trigger_count += 1
        if terminated:
            failed = True

        done = terminated or truncated

    env.close()

    return {
        "episode_reward": total_reward,
        "episode_length": steps,
        "mechanism_trigger_count": trigger_count,
        "failed": failed,
    }