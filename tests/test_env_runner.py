from src.core.env_runner import HopperTrainer
from pathlib import Path


def test_hopper_training(tmp_path):

    model_path = tmp_path / "hopper_test_model"

    trainer = HopperTrainer(
        model_path=str(model_path),
        total_timesteps=1000,
    )

    path = trainer.train()

    assert Path(path).exists()