import json
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans


class FailurePatternDiscovery:
    """
    failure trajectory와 전체 trajectory를 이용해
    failure-specific pattern cluster를 추출한다.

    핵심 점수
    - failure_contribution = P(c|F) - P(c|S)
    - avg_terminal_proximity = failure trajectory에서 terminal에 얼마나 가까운가
    - score = failure_contribution * avg_terminal_proximity

    추가 산출물
    - outgoing_transition_counts:
      failure episode 내부에서 각 cluster 이후 어떤 cluster로 얼마나 자주 이어지는지
      mechanism inference 단계의 입력 품질을 높이기 위한 정보
    """

    def __init__(
        self,
        trajectory_path: str,
        failure_traj_path: str,
        output_dir: str,
        n_clusters: int = 20,
        min_failure_count: int = 5,
        top_k: int | None = None,
    ):
        self.trajectory_path = Path(trajectory_path)
        self.failure_traj_path = Path(failure_traj_path)
        self.output_dir = Path(output_dir)
        self.n_clusters = n_clusters
        self.min_failure_count = min_failure_count
        self.top_k = top_k

    @staticmethod
    def _state_action_vector(step: dict) -> np.ndarray:
        return np.array(step["state"] + step["action"], dtype=float)

    def _load_vectors(self, trajectories: list[list[dict]]) -> np.ndarray:
        vectors = []
        for ep in trajectories:
            for step in ep:
                vectors.append(self._state_action_vector(step))
        return np.array(vectors, dtype=float)

    @staticmethod
    def _episode_key(ep: list[dict]) -> str:
        return json.dumps(ep, sort_keys=True)

    def _predict_episode_clusters(self, episode: list[dict], kmeans) -> list[int]:
        clusters = []
        for step in episode:
            vec = self._state_action_vector(step).reshape(1, -1)
            clusters.append(int(kmeans.predict(vec)[0]))
        return clusters

    def discover(self):
        with open(self.trajectory_path, "r") as f:
            all_traj = json.load(f)

        with open(self.failure_traj_path, "r") as f:
            failure_traj = json.load(f)

        failure_keys = {self._episode_key(ep) for ep in failure_traj}
        success_traj = [ep for ep in all_traj if self._episode_key(ep) not in failure_keys]

        if len(failure_traj) == 0:
            raise ValueError("failure trajectory가 비어 있다.")
        if len(success_traj) == 0:
            raise ValueError("success trajectory가 비어 있다.")
        if self.n_clusters <= 1:
            raise ValueError("n_clusters는 2 이상이어야 한다.")

        failure_vectors = self._load_vectors(failure_traj)
        success_vectors = self._load_vectors(success_traj)
        all_vectors = np.vstack([failure_vectors, success_vectors])

        if len(all_vectors) < self.n_clusters:
            raise ValueError("전체 벡터 수보다 n_clusters가 크다.")

        kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=0,
            n_init=10,
        )
        kmeans.fit(all_vectors)

        failure_counts = defaultdict(int)
        success_counts = defaultdict(int)
        terminal_proximity_sum = defaultdict(float)

        # mechanism inference를 위한 failure transition 통계
        transition_counts = defaultdict(lambda: defaultdict(int))

        for ep in failure_traj:
            ep_clusters = self._predict_episode_clusters(ep, kmeans)
            ep_len = len(ep_clusters)

            for idx, cluster in enumerate(ep_clusters):
                failure_counts[cluster] += 1

                # 뒤로 갈수록 terminal에 가까움
                terminal_weight = (idx + 1) / ep_len
                terminal_proximity_sum[cluster] += terminal_weight

                if idx < ep_len - 1:
                    next_cluster = ep_clusters[idx + 1]
                    transition_counts[cluster][next_cluster] += 1

        for ep in success_traj:
            ep_clusters = self._predict_episode_clusters(ep, kmeans)
            for cluster in ep_clusters:
                success_counts[cluster] += 1

        failure_size = len(failure_vectors)
        success_size = len(success_vectors)

        patterns = []
        for cluster in range(self.n_clusters):
            f_count = failure_counts[cluster]
            s_count = success_counts[cluster]

            if f_count < self.min_failure_count:
                continue

            p_fail = f_count / failure_size
            p_success = s_count / success_size
            failure_contribution = p_fail - p_success

            if failure_contribution <= 0:
                continue

            avg_terminal_proximity = terminal_proximity_sum[cluster] / f_count
            score = failure_contribution * avg_terminal_proximity

            outgoing = [
                {"to_cluster": int(to_c), "count": int(cnt)}
                for to_c, cnt in sorted(
                    transition_counts[cluster].items(),
                    key=lambda x: (-x[1], x[0])
                )
            ]

            patterns.append(
                {
                    "cluster": int(cluster),
                    "failure_count": int(f_count),
                    "success_count": int(s_count),
                    "failure_contribution": float(failure_contribution),
                    "avg_terminal_proximity": float(avg_terminal_proximity),
                    "score": float(score),
                    "outgoing_transition_counts": outgoing,
                }
            )

        patterns.sort(
            key=lambda x: (
                -x["score"],
                -x["failure_contribution"],
                -x["failure_count"],
                x["cluster"],
            )
        )

        if self.top_k is not None:
            patterns = patterns[: self.top_k]

        self.output_dir.mkdir(parents=True, exist_ok=True)

        model_file = self.output_dir / "kmeans_model.pkl"
        pattern_file = self.output_dir / "failure_patterns.json"

        with open(model_file, "wb") as f:
            pickle.dump(kmeans, f)

        with open(pattern_file, "w") as f:
            json.dump(patterns, f)

        return pattern_file