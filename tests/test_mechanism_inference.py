import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from src.failure_pattern.mechanism_inference import FailureMechanismInference


def test_mechanism_inference(tmp_path):
    traj_file = tmp_path / "traj.json"
    patterns_file = tmp_path / "patterns.json"
    model_file = tmp_path / "kmeans_model.pkl"
    output_file = tmp_path / "mechanisms.json"

    # 두 cluster가 분명히 분리되도록 구성
    x0 = [0.0, 0.0, 0.0]
    x1 = [10.0, 10.0, 10.0]
    X = np.array([x0, x1], dtype=float)

    kmeans = KMeans(n_clusters=2, random_state=0, n_init=10).fit(X)
    c0 = int(kmeans.predict(np.array(x0).reshape(1, -1))[0])
    c1 = int(kmeans.predict(np.array(x1).reshape(1, -1))[0])

    with open(model_file, "wb") as f:
        pickle.dump(kmeans, f)

    # 두 failure trajectory가 동일한 tail chain [c0, c1] 공유
    sample_traj = [
        [
            {"state": [0.0, 0.0], "action": [0.0]},
            {"state": [10.0, 10.0], "action": [10.0]},
        ],
        [
            {"state": [0.0, 0.0], "action": [0.0]},
            {"state": [10.0, 10.0], "action": [10.0]},
        ],
    ]

    with open(traj_file, "w") as f:
        json.dump(sample_traj, f)

    with open(patterns_file, "w") as f:
        json.dump(
            [
                {
                    "cluster": c0,
                    "failure_count": 2,
                    "success_count": 0,
                    "failure_contribution": 1.0,
                    "avg_terminal_proximity": 0.5,
                    "score": 0.5,
                    "outgoing_transition_counts": [{"to_cluster": c1, "count": 2}],
                },
                {
                    "cluster": c1,
                    "failure_count": 2,
                    "success_count": 0,
                    "failure_contribution": 1.0,
                    "avg_terminal_proximity": 1.0,
                    "score": 1.0,
                    "outgoing_transition_counts": [],
                },
            ],
            f,
        )

    model = FailureMechanismInference(
        trajectory_path=str(traj_file),
        patterns_path=str(patterns_file),
        model_path=str(model_file),
        output_path=str(output_file),
        chain_lengths=(2,),
        min_support=2,
        tail_horizon=0,
    )

    result = model.infer()

    assert Path(result).exists()

    with open(result, "r") as f:
        data = json.load(f)

    assert len(data) == 1
    assert data[0]["mechanism"] == [c0, c1]
    assert data[0]["support"] == 2
    assert data[0]["length"] == 2
    assert data[0]["avg_terminal_proximity"] > 0
    assert data[0]["avg_pattern_score"] > 0
    assert data[0]["mechanism_score"] > 0
    assert "transitions" in data[0]
    assert data[0]["transitions"][0]["from"] == c0
    assert data[0]["transitions"][0]["to"] == c1