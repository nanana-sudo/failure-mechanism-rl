import json
import pickle
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO


class MechanismSpecificInterventionPolicy:
    """
    mechanism-specific intervention policy

    핵심 아이디어
    1. failure mechanism이 감지되면 generic damping 대신
       mechanism별 recovery action prototype을 사용한다.
    2. recovery action prototype은 success trajectory에서
       해당 mechanism의 마지막 cluster 주변 action 평균으로 정의한다.
    3. prototype이 없으면 fallback으로 damped action을 사용한다.
    """

    def __init__(
        self,
        model_path: str,
        kmeans_path: str,
        mechanisms_path: str,
        trajectory_path: str,
        failure_traj_path: str,
        beta: float = 0.3,
        recovery_horizon: int = 4,
        top_k: int = 4,
    ):
        self.model_path = Path(model_path)
        self.kmeans_path = Path(kmeans_path)
        self.mechanisms_path = Path(mechanisms_path)
        self.trajectory_path = Path(trajectory_path)
        self.failure_traj_path = Path(failure_traj_path)

        self.beta = float(beta)
        self.recovery_horizon = int(recovery_horizon)
        self.top_k = int(top_k)

        if not (0.0 <= self.beta <= 1.0):
            raise ValueError("beta는 0 이상 1 이하여야 한다.")
        if self.recovery_horizon < 1:
            raise ValueError("recovery_horizon은 1 이상이어야 한다.")
        if self.top_k <= 0:
            raise ValueError("top_k는 1 이상이어야 한다.")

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
        self.recovery_steps_left = 0
        self.active_mechanism: tuple[int, ...] | None = None

        self.kmeans_dtype = getattr(self.kmeans.cluster_centers_, "dtype", np.float64)

        self.mechanism_action_prototypes = self._build_mechanism_action_prototypes()

    def reset(self) -> None:
        self.cluster_history.clear()
        self.prev_action = None
        self.recovery_steps_left = 0
        self.active_mechanism = None

    @staticmethod
    def _episode_key(ep: list[dict]) -> str:
        return json.dumps(ep, sort_keys=True)

    def _state_action_vector(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=self.kmeans_dtype).reshape(-1)
        action = np.asarray(action, dtype=self.kmeans_dtype).reshape(-1)
        vec = np.concatenate([state, action], axis=0).reshape(1, -1)
        return np.ascontiguousarray(vec, dtype=self.kmeans_dtype)

    def _predict_cluster(self, state: np.ndarray, action: np.ndarray) -> int:
        vec = self._state_action_vector(state, action)
        return int(self.kmeans.predict(vec)[0])

    def _predict_episode_clusters(self, episode: list[dict]) -> list[int]:
        clusters = []
        for step in episode:
            state = np.asarray(step["state"], dtype=self.kmeans_dtype)
            action = np.asarray(step["action"], dtype=self.kmeans_dtype)
            clusters.append(self._predict_cluster(state, action))
        return clusters

    def _build_mechanism_action_prototypes(self) -> dict[tuple[int, ...], np.ndarray]:
        """
        success trajectory에서 mechanism별 recovery action prototype 생성
        1) success trajectory 안에 같은 mechanism이 있으면 mechanism 마지막 step action 평균
        2) 없으면 mechanism 마지막 cluster의 success-side 평균 action
        """
        with open(self.trajectory_path, "r") as f:
            all_traj = json.load(f)

        with open(self.failure_traj_path, "r") as f:
            failure_traj = json.load(f)

        failure_keys = {self._episode_key(ep) for ep in failure_traj}
        success_traj = [ep for ep in all_traj if self._episode_key(ep) not in failure_keys]

        mechanism_actions: dict[tuple[int, ...], list[np.ndarray]] = defaultdict(list)
        last_cluster_actions: dict[int, list[np.ndarray]] = defaultdict(list)

        for ep in success_traj:
            if not ep:
                continue

            clusters = self._predict_episode_clusters(ep)

            for idx, step in enumerate(ep):
                c = clusters[idx]
                a = np.asarray(step["action"], dtype=np.float32)
                last_cluster_actions[c].append(a)

            for mechanism in self.mechanisms:
                m_len = len(mechanism)
                if len(clusters) < m_len:
                    continue

                for start in range(len(clusters) - m_len + 1):
                    subseq = tuple(clusters[start : start + m_len])
                    if subseq == mechanism:
                        action = np.asarray(
                            ep[start + m_len - 1]["action"],
                            dtype=np.float32,
                        )
                        mechanism_actions[mechanism].append(action)

        prototypes: dict[tuple[int, ...], np.ndarray] = {}

        for mechanism in self.mechanisms:
            if mechanism_actions[mechanism]:
                prototypes[mechanism] = np.mean(
                    np.stack(mechanism_actions[mechanism], axis=0),
                    axis=0,
                ).astype(np.float32)
                continue

            last_cluster = mechanism[-1]
            if last_cluster_actions[last_cluster]:
                prototypes[mechanism] = np.mean(
                    np.stack(last_cluster_actions[last_cluster], axis=0),
                    axis=0,
                ).astype(np.float32)

        return prototypes

    def _detect_mechanism(self) -> tuple[bool, tuple[int, ...] | None]:
        history = tuple(self.cluster_history)

        for mechanism in self.mechanisms:
            m_len = len(mechanism)
            if len(history) >= m_len and history[-m_len:] == mechanism:
                return True, mechanism

        return False, None

    def _apply_fallback_damping(self, raw_action: np.ndarray) -> np.ndarray:
        if self.prev_action is None:
            return raw_action
        return self.beta * raw_action + (1.0 - self.beta) * self.prev_action

    def _apply_mechanism_specific_intervention(
        self,
        raw_action: np.ndarray,
        mechanism: tuple[int, ...] | None,
    ) -> np.ndarray:
        if mechanism is None:
            return self._apply_fallback_damping(raw_action)

        prototype = self.mechanism_action_prototypes.get(mechanism)
        if prototype is None:
            return self._apply_fallback_damping(raw_action)

        # prototype 방향으로 action 이동
        return self.beta * raw_action + (1.0 - self.beta) * prototype

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, bool]:
        raw_action, _ = self.policy.predict(obs, deterministic=deterministic)
        raw_action = np.asarray(raw_action, dtype=np.float32)

        cluster = self._predict_cluster(obs, raw_action)
        self.cluster_history.append(cluster)

        triggered_now, detected_mechanism = self._detect_mechanism()

        if triggered_now:
            self.recovery_steps_left = self.recovery_horizon
            self.active_mechanism = detected_mechanism

        if self.recovery_steps_left > 0:
            action = self._apply_mechanism_specific_intervention(
                raw_action=raw_action,
                mechanism=self.active_mechanism,
            )
            self.recovery_steps_left -= 1
        else:
            action = raw_action

        self.prev_action = np.asarray(action, dtype=np.float32)
        return self.prev_action.copy(), triggered_now


def run_intervention_episode(
    env_id: str,
    policy_wrapper: MechanismSpecificInterventionPolicy,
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