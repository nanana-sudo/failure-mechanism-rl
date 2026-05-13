from src.failure_pattern.failure_filter import FailureTrajectoryFilter
import json
from pathlib import Path


def test_failure_filter(tmp_path):

    traj_file = tmp_path / "traj.json"
    output_file = tmp_path / "failure.json"

    sample_data = [
        [
            {"terminated": False, "truncated": False},
            {"terminated": True, "truncated": False},
        ],
        [
            {"terminated": False, "truncated": False},
            {"terminated": False, "truncated": True},
        ],
    ]

    with open(traj_file, "w") as f:
        json.dump(sample_data, f)

    filter_module = FailureTrajectoryFilter(
        trajectory_path=str(traj_file),
        output_path=str(output_file),
    )

    result = filter_module.extract()

    assert Path(result).exists()

    with open(result) as f:
        data = json.load(f)

    assert len(data) == 1