# src/core/trajectory_collector.py

import gymnasium as gym
import numpy as np
import json
from pathlib import Path
from stable_baselines3 import PPO


class TrajectoryCollector:
    """
    학습된 policy로 trajectory 수집
    """

    def __init__(
        self,
        model_path: str,
        output_path: str,
        episodes: int = 100,
        seed: int = 0,
    ):
        self.model_path = Path(model_path)
        self.output_path = Path(output_path)
        self.episodes = episodes
        self.seed = seed

        self.env = gym.make("Hopper-v5")

        self.model = PPO.load(self.model_path)

    def collect(self):

        trajectories = []

        for ep in range(self.episodes):

            obs, _ = self.env.reset(seed=self.seed + ep)

            done = False
            episode_data = []

            while not done:

                action, _ = self.model.predict(obs, deterministic=False)

                next_obs, reward, terminated, truncated, info = self.env.step(action)

                step_data = {
                    "state": obs.tolist(),
                    "action": action.tolist(),
                    "reward": float(reward),
                    "next_state": next_obs.tolist(),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }

                episode_data.append(step_data)

                obs = next_obs
                done = terminated or truncated

            trajectories.append(episode_data)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.output_path, "w") as f:
            json.dump(trajectories, f)

        return self.output_path