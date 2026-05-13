# src/core/env_runner.py

import gymnasium as gym
from stable_baselines3 import PPO
from pathlib import Path


class HopperTrainer:
    """
    Hopper-v5 초기 정책 학습 모듈
    """

    def __init__(
        self,
        model_path: str,
        total_timesteps: int = 200_000,
        seed: int = 0,
    ):
        self.model_path = Path(model_path)
        self.total_timesteps = total_timesteps
        self.seed = seed

        self.env = gym.make(
            "Hopper-v5",
            terminate_when_unhealthy=True,
            healthy_z_range=(0.8, float("inf")),
            healthy_angle_range=(-0.15, 0.15),
            reset_noise_scale=0.02,
        )

    def train(self):

        model = PPO(
            "MlpPolicy",
            self.env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.99,
            seed=self.seed,
        )

        model.learn(total_timesteps=self.total_timesteps)

        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        # Stable-Baselines3는 .zip 확장자 자동 추가
        model.save(str(self.model_path))

        saved_path = Path(str(self.model_path) + ".zip")

        return saved_path