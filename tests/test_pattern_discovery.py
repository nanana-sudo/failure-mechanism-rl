import json
from pathlib import Path

from src.failure_pattern.pattern_discovery import FailurePatternDiscovery


def test_pattern_discovery(tmp_path):
    traj_file = tmp_path / "traj.json"
    failure_file = tmp_path / "failure.json"
    output_dir = tmp_path / "patterns"

    # failure는 [10,10,10] 부근, success는 [0,0,0] 부근
    sample_failure = [
        [
            {"state": [10.0, 10.0], "action": [10.0]},
            {"state": [10.0, 10.0], "action": [10.0]},
        ],
        [
            {"state": [10.0, 10.0], "action": [10.0]},
            {"state": [10.0, 10.0], "action": [10.0]},
        ],
    ]

    sample_success = [
        [
            {"state": [0.0, 0.0], "action": [0.0]},
            {"state": [0.0, 0.0], "action": [0.0]},
        ],
        [
            {"state": [0.0, 0.0], "action": [0.0]},
            {"state": [0.0, 0.0], "action": [0.0]},
        ],
    ]

    sample_all = sample_failure + sample_success

    with open(traj_file, "w") as f:
        json.dump(sample_all, f)

    with open(failure_file, "w") as f:
        json.dump(sample_failure, f)

    model = FailurePatternDiscovery(
        trajectory_path=str(traj_file),
        failure_traj_path=str(failure_file),
        output_dir=str(output_dir),
        n_clusters=2,
        min_failure_count=1,
    )

    result = model.discover()

    assert Path(result).exists()

    model_file = output_dir / "kmeans_model.pkl"
    assert model_file.exists()

    with open(result, "r") as f:
        patterns = json.load(f)

    assert len(patterns) >= 1
    assert all(p["failure_contribution"] > 0 for p in patterns)
    assert all("avg_terminal_proximity" in p for p in patterns)
    assert all("score" in p for p in patterns)
    assert all("outgoing_transition_counts" in p for p in patterns)

    # 가장 핵심 패턴은 transition 정보가 리스트 형태여야 함
    assert isinstance(patterns[0]["outgoing_transition_counts"], list)