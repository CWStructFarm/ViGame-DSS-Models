"""Hoc thich ung da tay boi canh (Contextual Bandits: LinUCB & Thompson Sampling)."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class ContextualBanditSimulator:
    """Danh gia va van hanh chinh sach chon mau tin dong theo ngu canh (Cong thuc 7.2 - 7.4)."""

    def __init__(self, n_arms: int, alpha_ucb: float = 0.25, v_ts: float = 0.05, seed: int = 42):
        self.n_arms = n_arms
        self.alpha_ucb = alpha_ucb
        self.v_ts = v_ts
        self.rng = np.random.default_rng(seed)
        self.imputer = SimpleImputer(strategy="constant", fill_value=0.0)
        self.scaler = StandardScaler()
        self.A: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.is_fitted = False

    def fit_offline_logs(self, X_raw: np.ndarray, actual_arms: np.ndarray, rewards: np.ndarray) -> "ContextualBanditSimulator":
        """Cap nhat ma tran hiep phuong sai A_a va vector phan thuong b_a tu log chien dich."""
        X = self.scaler.fit_transform(self.imputer.fit_transform(X_raw))
        _, d = X.shape
        self.A = [np.eye(d) for _ in range(self.n_arms)]
        self.b = [np.zeros(d) for _ in range(self.n_arms)]

        for t in range(len(X)):
            act = int(actual_arms[t])
            if 0 <= act < self.n_arms:
                x = X[t]
                self.A[act] += np.outer(x, x)
                self.b[act] += float(rewards[t]) * x
        self.is_fitted = True
        return self

    def compute_ucb_bonus(self, X_raw: np.ndarray, chosen_arms: np.ndarray) -> np.ndarray:
        """Tinh phan thuong kham pha UCB = alpha * sqrt(x^T A_a^-1 x) cho tap cham diem."""
        if not self.is_fitted:
            return np.zeros(len(X_raw), dtype=float)
        X = self.scaler.transform(self.imputer.transform(X_raw))
        A_inv = [np.linalg.inv(self.A[a]) for a in range(self.n_arms)]
        bonuses = np.zeros(len(X), dtype=float)

        for a in range(self.n_arms):
            mask = chosen_arms == a
            if np.any(mask):
                X_sub = X[mask]
                quad = np.einsum("ij,jk,ik->i", X_sub, A_inv[a], X_sub)
                bonuses[mask] = self.alpha_ucb * np.sqrt(np.maximum(quad, 0.0))
        return bonuses

    def evaluate_policy(
        self,
        X_raw: np.ndarray,
        actual_arms: np.ndarray,
        rewards: np.ndarray,
        oracle_probs: np.ndarray,
        mode: str = "linucb",
    ) -> dict:
        """Mo phong replay va tinh Average Reward, Cumulative Regret, Exploration Rate."""
        X = self.scaler.fit_transform(self.imputer.fit_transform(X_raw))
        n_steps, d = X.shape
        A = [np.eye(d) for _ in range(self.n_arms)]
        b = [np.zeros(d) for _ in range(self.n_arms)]

        best_oracle = oracle_probs.max(axis=1)
        got_rewards, regrets, explores = [], [], []

        for t in range(n_steps):
            x = X[t]
            thetas = [np.linalg.solve(A[a], b[a]) for a in range(self.n_arms)]
            greedy_arm = int(np.argmax([th @ x for th in thetas]))

            if mode == "linucb":
                scores = [
                    thetas[a] @ x + self.alpha_ucb * np.sqrt(max(float(x @ np.linalg.solve(A[a], x)), 0.0))
                    for a in range(self.n_arms)
                ]
            else:
                scores = [
                    self.rng.multivariate_normal(thetas[a], self.v_ts * np.linalg.inv(A[a])) @ x
                    for a in range(self.n_arms)
                ]

            chosen = int(np.argmax(scores))
            explores.append(int(chosen != greedy_arm))
            r_exp = float(oracle_probs[t, chosen])
            got_rewards.append(r_exp)
            regrets.append(float(best_oracle[t] - r_exp))

            act = int(actual_arms[t])
            if 0 <= act < self.n_arms:
                A[act] += np.outer(x, x)
                b[act] += float(rewards[t]) * x

        self.A, self.b, self.is_fitted = A, b, True
        return {
            "avg_reward": float(np.mean(got_rewards)),
            "cum_regret": float(np.sum(regrets)),
            "exploration_rate": float(np.mean(explores)),
        }