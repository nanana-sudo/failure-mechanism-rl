import json
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np


class FailureMechanismInference:
    """
    failure pattern score를 반영한 tail-weighted mechanism inference

    핵심 아이디어
    1. failure trajectory -> failure cluster sequence
    2. 연속 중복 cluster 압축
    3. terminal 근처 tail chain 후보 추출
    4. pattern score와 chain proximity를 함께 사용해 mechanism_score 계산
    5. support가 충분한 chain만 mechanism으로 채택
    """

    def __init__(
        self,
        trajectory_path: str,
        patterns_path: str,
        model_path: str,
        output_path: str,
        chain_lengths: tuple[int, ...] = (2, 3),
        min_support: int = 2,
        tail_horizon: int = 2,
    ):
        self.trajectory_path = Path(trajectory_path)
        self.patterns_path = Path(patterns_path)
        self.model_path = Path(model_path)
        self.output_path = Path(output_path)
        self.chain_lengths = tuple(sorted(set(chain_lengths)))
        self.min_support = min_support
        self.tail_horizon = tail_horizon

    def _load_model(self):
        with open(self.model_path, "rb") as f:
            return pickle.load(f)

    @staticmethod
    def _state_action_vector(step: dict) -> np.ndarray:
        return np.array(step["state"] + step["action"], dtype=float).reshape(1, -1)

    @staticmethod
    def _compress_consecutive(seq: list[int]) -> list[int]:
        if not seq:
            return []
        out = [seq[0]]
        for x in seq[1:]:
            if x != out[-1]:
                out.append(x)
        return out

    def _trajectory_to_failure_cluster_sequence(
        self,
        episode: list[dict],
        kmeans,
        failure_clusters: set[int],
    ) -> list[int]:
        seq: list[int] = []
        for step in episode:
            vec = self._state_action_vector(step)
            cluster = int(kmeans.predict(vec)[0])
            if cluster in failure_clusters:
                seq.append(cluster)
        return self._compress_consecutive(seq)

    def _extract_tail_chains_with_proximity(
        self,
        seq: list[int],
    ) -> list[tuple[tuple[int, ...], float]]:
        """
        terminal 근처에서만 chain 후보를 추출한다.
        proximity는 terminal에 가까울수록 커진다.
        """
        candidates: list[tuple[tuple[int, ...], float]] = []

        if len(seq) < 2:
            return candidates

        n = len(seq)

        for L in self.chain_lengths:
            if n < L:
                continue

            start_min = max(0, n - L - self.tail_horizon)
            start_max = n - L

            for start in range(start_min, start_max + 1):
                chain = tuple(seq[start : start + L])

                # 동일 cluster 반복만 있는 chain은 제외
                if len(set(chain)) == 1:
                    continue

                chain_end = start + L - 1
                terminal_distance = (n - 1) - chain_end
                proximity = 1.0 / (1.0 + terminal_distance)
                candidates.append((chain, proximity))

        return candidates

    def infer(self):
        with open(self.trajectory_path, "r") as f:
            trajectories = json.load(f)

        with open(self.patterns_path, "r") as f:
            patterns = json.load(f)

        kmeans = self._load_model()

        failure_clusters = {int(p["cluster"]) for p in patterns}
        pattern_score = {int(p["cluster"]): float(p.get("score", 0.0)) for p in patterns}
        pattern_terminal = {
            int(p["cluster"]): float(p.get("avg_terminal_proximity", 0.0)) for p in patterns
        }

        support_counter: defaultdict[tuple[int, ...], int] = defaultdict(int)
        proximity_sum: defaultdict[tuple[int, ...], float] = defaultdict(float)
        chain_pattern_score_sum: defaultdict[tuple[int, ...], float] = defaultdict(float)
        transition_counter: defaultdict[tuple[int, int], int] = defaultdict(int)

        for episode in trajectories:
            seq = self._trajectory_to_failure_cluster_sequence(
                episode=episode,
                kmeans=kmeans,
                failure_clusters=failure_clusters,
            )

            if len(seq) < 2:
                continue

            for i in range(len(seq) - 1):
                transition_counter[(seq[i], seq[i + 1])] += 1

            seen_in_episode: set[tuple[int, ...]] = set()

            for chain, proximity in self._extract_tail_chains_with_proximity(seq):
                if chain in seen_in_episode:
                    continue

                support_counter[chain] += 1
                proximity_sum[chain] += proximity

                avg_cluster_score = float(np.mean([pattern_score.get(c, 0.0) for c in chain]))
                avg_cluster_terminal = float(np.mean([pattern_terminal.get(c, 0.0) for c in chain]))
                chain_pattern_score_sum[chain] += avg_cluster_score * avg_cluster_terminal

                seen_in_episode.add(chain)

        results = []

        for chain, support in support_counter.items():
            if support < self.min_support:
                continue

            avg_terminal_proximity = proximity_sum[chain] / support
            avg_pattern_score = chain_pattern_score_sum[chain] / support
            mechanism_score = support * avg_terminal_proximity * avg_pattern_score

            transitions = [
                {
                    "from": int(chain[i]),
                    "to": int(chain[i + 1]),
                    "count": int(transition_counter[(chain[i], chain[i + 1])]),
                }
                for i in range(len(chain) - 1)
            ]

            results.append(
                {
                    "mechanism": list(chain),
                    "length": len(chain),
                    "support": int(support),
                    "avg_terminal_proximity": float(avg_terminal_proximity),
                    "avg_pattern_score": float(avg_pattern_score),
                    "mechanism_score": float(mechanism_score),
                    "transitions": transitions,
                }
            )

        results.sort(
            key=lambda x: (
                -x["mechanism_score"],
                -x["support"],
                -x["avg_terminal_proximity"],
                -x["avg_pattern_score"],
                x["mechanism"],
            )
        )

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w") as f:
            json.dump(results, f)

        return self.output_path