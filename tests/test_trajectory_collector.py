from src.core.trajectory_collector import TrajectoryCollector
from pathlib import Path


def test_trajectory_collection(tmp_path):

    model_path = "results/models/hopper_initial.zip"
    output_path = tmp_path / "traj.json"

    collector = TrajectoryCollector(
        model_path=model_path,
        output_path=str(output_path),
        episodes=2
    )

    path = collector.collect()

    assert Path(path).exists()