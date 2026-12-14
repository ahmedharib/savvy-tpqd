from pathlib import Path
from typing import List
import numpy as np


class LinUCBScheduler:
    """
    Disjoint LinUCB Contextual Bandit for runtime TPQD exit branch selection.
    Operates strictly inside the deterministic SSC admissible exit envelope.
    """

    def __init__(self, n_arms: int = 3, context_dim: int = 6, alpha: float = 0.5):
        self.n_arms = n_arms
        self.d = context_dim
        self.alpha = alpha
        self.A = np.array([np.eye(self.d, dtype=np.float64) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, self.d), dtype=np.float64)

    @staticmethod
    def build_context(
        ego_speed_mps: float,
        radar_dist_m: float,
        ttc_sec: float,
        rolling_gpu_ms: float,
        budget_ms: float,
    ) -> np.ndarray:
        """Constructs normalized 6D context vector from live vehicle & GPU telemetry."""
        return np.array(
            [
                1.0,
                np.clip(ego_speed_mps / 25.0, 0.0, 1.5),
                np.clip(radar_dist_m / 75.0, 0.0, 1.0),
                np.clip(min(ttc_sec, 10.0) / 10.0, 0.0, 1.0),
                np.clip(rolling_gpu_ms / 25.0, 0.0, 2.0),
                np.clip(max(budget_ms, 0.0) / 25.0, 0.0, 1.0),
            ],
            dtype=np.float64,
        )

    def select_action(self, context: np.ndarray, admissible_exits: List[int]) -> int:
        """
        Selects optimal exit_id in {1, 2, 3} among SSC-admissible exits.
        Returns 0 (SSC emergency override) when admissible_exits is empty.
        """
        if not admissible_exits:
            return 0

        best_exit = admissible_exits[0]
        best_ucb = -1e9

        for exit_id in admissible_exits:
            arm = exit_id - 1
            A_inv = np.linalg.inv(self.A[arm])
            theta = A_inv @ self.b[arm]
            mean_reward = float(theta @ context)
            uncertainty = float(np.sqrt(context @ A_inv @ context))
            ucb = mean_reward + self.alpha * uncertainty
            if ucb > best_ucb:
                best_ucb = ucb
                best_exit = exit_id

        return best_exit

    def update(self, context: np.ndarray, exit_id: int, reward: float) -> None:
        """Updates ridge regression sufficient statistics for chosen arm."""
        if exit_id not in (1, 2, 3):
            return
        arm = exit_id - 1
        self.A[arm] += np.outer(context, context)
        self.b[arm] += reward * context

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, A=self.A, b=self.b, alpha=np.array([self.alpha]))

    @classmethod
    def load(cls, path: str) -> "LinUCBScheduler":
        data = np.load(path)
        A, b = data["A"], data["b"]
        alpha = float(data["alpha"][0])
        obj = cls(n_arms=A.shape[0], context_dim=A.shape[1], alpha=alpha)
        obj.A = A
        obj.b = b
        return obj
