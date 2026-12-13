"""Hoc thich ung da tay boi canh (Contextual Bandits: LinUCB & Thompson Sampling)."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class ContextualBanditSimulator:
    """Danh gia chinh sach chon mau tin dong theo ngu canh (Cong thuc 7.2 - 7.4)."""

    def __init__(self, n_arms: int, alpha_ucb: float = 0.25, v_ts: float = 0.05, seed: int = 42):
        self.n_arms = n_arms
        self.alpha_ucb = alpha_ucb
        self.v_ts = v_ts
        self.rng = np.random.default_rng(seed)
        self.imputer = SimpleImputer(strategy="constant", fill_value=0.0)
        self.scaler = StandardScaler()

    def evaluate_policy(self, X_raw: np.ndarray, actual_arms: np.ndarray, rewards: np.ndarray, oracle_probs: np.ndarray, mode: str = "linucb") -> dict:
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
                scores = [thetas[a] @ x + self.alpha_ucb * np.sqrt(x @ np.linalg.solve(A[a], x)) for a in range(self.n_arms)]
            else:
                scores = [self.rng.multivariate_normal(thetas[a], self.v_ts * np.linalg.inv(A[a])) @ x for a in range(self.n_arms)]

            chosen = int(np.argmax(scores))
            explores.append(int(chosen != greedy_arm))
            r_exp = float(oracle_probs[t, chosen])
            got_rewards.append(r_exp)
            regrets.append(float(best_oracle[t] - r_exp))

            act = int(actual_arms[t])
            A[act] += np.outer(x, x)
            b[act] += rewards[t] * x

        return {
            "avg_reward": float(np.mean(got_rewards)),
            "cum_regret": float(np.sum(regrets)),
            "exploration_rate": float(np.mean(explores)),
        }
