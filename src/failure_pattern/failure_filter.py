# src/failure_pattern/failure_filter.py

import json
from pathlib import Path


class FailureTrajectoryFilter:
    """
    trajectory dataset에서 failure trajectory만 추출
    """

    def __init__(
        self,
        trajectory_path: str,
        output_path: str,
    ):
        self.trajectory_path = Path(trajectory_path)
        self.output_path = Path(output_path)

    def extract(self):

        with open(self.trajectory_path, "r") as f:
            trajectories = json.load(f)

        failure_trajectories = []

        for episode in trajectories:

            if len(episode) == 0:
                continue

            last_step = episode[-1]

            if last_step["terminated"] is True:
                failure_trajectories.append(episode)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.output_path, "w") as f:
            json.dump(failure_trajectories, f)

        return self.output_path