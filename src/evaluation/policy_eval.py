import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from src.policy.mechanism_aware_intervention import MechanismAwareInterventionPolicy
from src.policy.mechanism_specific_intervention import (
    MechanismSpecificInterventionPolicy,
)


class PolicyEvaluator:
    """
    baseline PPO와 intervention policy를 동일 조건에서 평가한다.

    지원 intervention_type
    - "damping"
    - "mechanism_specific"

    계산 지표
    - avg_reward
    - std_reward
    - avg_episode_length
    - failure_rate
    - success_rate
    - avg_trigger_count
    - reward_delta
    - episode_length_delta
    - failure_rate_delta
    - failure_rate_reduction
    - trigger_count_delta
    """

    def __init__(
        self,
        env_id: str,
        baseline_model_path: str,
        kmeans_path: str,
        mechanisms_path: str,
        output_path: str,
        beta: float = 0.3,
        top_k: int = 4,
        episodes: int = 20,
        deterministic: bool = True,
        intervention_type: str = "damping",
        trajectory_path: str | None = None,
        failure_traj_path: str | None = None,
        recovery_horizon: int = 4,
        stronger_beta: float = 0.1,
        prefix_min_length: int = 1,
    ):
        self.env_id = env_id
        self.baseline_model_path = Path(baseline_model_path)
        self.kmeans_path = Path(kmeans_path)
        self.mechanisms_path = Path(mechanisms_path)
        self.output_path = Path(output_path)

        self.beta = float(beta)
        self.top_k = int(top_k)
        self.episodes = int(episodes)
        self.deterministic = bool(deterministic)

        self.intervention_type = intervention_type
        self.trajectory_path = Path(trajectory_path) if trajectory_path is not None else None
        self.failure_traj_path = (
            Path(failure_traj_path) if failure_traj_path is not None else None
        )
        self.recovery_horizon = int(recovery_horizon)
        self.stronger_beta = float(stronger_beta)
        self.prefix_min_length = int(prefix_min_length)

        self.baseline_policy = PPO.load(str(self.baseline_model_path))
        self.intervention_policy = self._build_intervention_policy()

    def _build_intervention_policy(self):
        if self.intervention_type == "mechanism_specific":
            if self.trajectory_path is None or self.failure_traj_path is None:
                raise ValueError(
                    "mechanism_specific 평가에는 trajectory_path와 failure_traj_path가 필요하다."
                )

            return MechanismSpecificInterventionPolicy(
                model_path=str(self.baseline_model_path),
                kmeans_path=str(self.kmeans_path),
                mechanisms_path=str(self.mechanisms_path),
                trajectory_path=str(self.trajectory_path),
                failure_traj_path=str(self.failure_traj_path),
                beta=self.beta,
                recovery_horizon=self.recovery_horizon,
                top_k=self.top_k,
            )

        if self.intervention_type == "damping":
            return MechanismAwareInterventionPolicy(
                model_path=str(self.baseline_model_path),
                kmeans_path=str(self.kmeans_path),
                mechanisms_path=str(self.mechanisms_path),
                beta=self.beta,
                stronger_beta=self.stronger_beta,
                recovery_horizon=self.recovery_horizon,
                top_k=self.top_k,
                prefix_min_length=self.prefix_min_length,
            )

        raise ValueError(
            "intervention_type은 'damping' 또는 'mechanism_specific' 이어야 한다."
        )

    def _run_baseline_episode(self, seed: int) -> dict[str, Any]:
        env = gym.make(self.env_id)
        obs, _ = env.reset(seed=seed)

        done = False
        total_reward = 0.0
        steps = 0
        failed = False

        while not done:
            action, _ = self.baseline_policy.predict(
                obs,
                deterministic=self.deterministic,
            )
            obs, reward, terminated, truncated, _ = env.step(action)

            total_reward += float(reward)
            steps += 1
            done = terminated or truncated

            if terminated:
                failed = True

        env.close()

        return {
            "episode_reward": total_reward,
            "episode_length": steps,
            "failed": failed,
            "trigger_count": 0,
        }

    def _run_intervention_episode(self, seed: int) -> dict[str, Any]:
        env = gym.make(self.env_id)
        obs, _ = env.reset(seed=seed)
        self.intervention_policy.reset()

        done = False
        total_reward = 0.0
        steps = 0
        trigger_count = 0
        failed = False

        while not done:
            action, triggered = self.intervention_policy.predict(
                obs,
                deterministic=self.deterministic,
            )
            obs, reward, terminated, truncated, _ = env.step(action)

            total_reward += float(reward)
            steps += 1
            done = terminated or truncated

            if triggered:
                trigger_count += 1

            if terminated:
                failed = True

        env.close()

        return {
            "episode_reward": total_reward,
            "episode_length": steps,
            "failed": failed,
            "trigger_count": trigger_count,
        }

    @staticmethod
    def _aggregate(results: list[dict[str, Any]]) -> dict[str, float]:
        rewards = [r["episode_reward"] for r in results]
        lengths = [r["episode_length"] for r in results]
        failures = [1 if r["failed"] else 0 for r in results]
        triggers = [r["trigger_count"] for r in results]

        failure_rate = float(np.mean(failures))
        success_rate = 1.0 - failure_rate

        return {
            "avg_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "avg_episode_length": float(np.mean(lengths)),
            "failure_rate": failure_rate,
            "success_rate": success_rate,
            "avg_trigger_count": float(np.mean(triggers)),
        }

    @staticmethod
    def _compare(
        baseline: dict[str, float],
        intervention: dict[str, float],
    ) -> dict[str, float]:
        baseline_failure = baseline["failure_rate"]
        intervention_failure = intervention["failure_rate"]

        if baseline_failure > 0:
            failure_rate_reduction = (
                baseline_failure - intervention_failure
            ) / baseline_failure
        else:
            failure_rate_reduction = 0.0

        return {
            "reward_delta": intervention["avg_reward"] - baseline["avg_reward"],
            "episode_length_delta": (
                intervention["avg_episode_length"] - baseline["avg_episode_length"]
            ),
            "failure_rate_delta": intervention_failure - baseline_failure,
            "failure_rate_reduction": failure_rate_reduction,
            "trigger_count_delta": (
                intervention["avg_trigger_count"] - baseline["avg_trigger_count"]
            ),
        }

    def evaluate(self) -> Path:
        baseline_results = []
        intervention_results = []

        for ep in range(self.episodes):
            seed = ep
            baseline_results.append(self._run_baseline_episode(seed=seed))
            intervention_results.append(self._run_intervention_episode(seed=seed))

        baseline_summary = self._aggregate(baseline_results)
        intervention_summary = self._aggregate(intervention_results)
        comparison = self._compare(
            baseline=baseline_summary,
            intervention=intervention_summary,
        )

        output = {
            "config": {
                "env_id": self.env_id,
                "episodes": self.episodes,
                "intervention_type": self.intervention_type,
                "beta": self.beta,
                "top_k": self.top_k,
                "recovery_horizon": self.recovery_horizon,
                "stronger_beta": self.stronger_beta,
                "prefix_min_length": self.prefix_min_length,
                "deterministic": self.deterministic,
                "trajectory_path": (
                    str(self.trajectory_path) if self.trajectory_path is not None else None
                ),
                "failure_traj_path": (
                    str(self.failure_traj_path)
                    if self.failure_traj_path is not None
                    else None
                ),
            },
            "baseline": baseline_summary,
            "intervention": intervention_summary,
            "comparison": comparison,
            "baseline_episode_results": baseline_results,
            "intervention_episode_results": intervention_results,
        }

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w") as f:
            json.dump(output, f, indent=2)

        return self.output_path