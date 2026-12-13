"""Mo hinh tac dong gia tang (Uplift Modeling): T-Learner va X-Learner."""
import lightgbm as lgb
import numpy as np
import pandas as pd


class UpliftSuite:
    """Uoc luong hieu ung tac dong nhan qua co dieu kien CATE(x)."""

    def __init__(self, random_state: int = 42):
        cls_params = dict(
            learning_rate=0.05, num_leaves=31, min_child_samples=100,
            n_estimators=150, random_state=random_state, n_jobs=-1, verbose=-1
        )
        reg_params = dict(
            learning_rate=0.05, num_leaves=31, min_child_samples=100,
            n_estimators=150, random_state=random_state, n_jobs=-1, verbose=-1
        )
        self.mu1 = lgb.LGBMClassifier(**cls_params)
        self.mu0 = lgb.LGBMClassifier(**cls_params)
        self.tau1 = lgb.LGBMRegressor(**reg_params)
        self.tau0 = lgb.LGBMRegressor(**reg_params)
        self.propensity_w = 0.88

    def fit(self, X: pd.DataFrame, w_treat: np.ndarray, y: np.ndarray) -> "UpliftSuite":
        """Huan luyen dong thoi T-Learner va X-Learner (3 giai doan)."""
        self.propensity_w = float(w_treat.mean())
        self.mu1.fit(X[w_treat == 1], y[w_treat == 1])
        self.mu0.fit(X[w_treat == 0], y[w_treat == 0])

        # Giai doan 2 X-Learner: Tinh hieu ung quy nap D1, D0
        d1 = y[w_treat == 1] - self.mu0.predict_proba(X[w_treat == 1])[:, 1]
        d0 = self.mu1.predict_proba(X[w_treat == 0])[:, 1] - y[w_treat == 0]

        # Giai doan 3 X-Learner: Hoi quy tren nhan gia dinh
        self.tau1.fit(X[w_treat == 1], d1)
        self.tau0.fit(X[w_treat == 0], d0)
        return self

    def predict_t_learner(self, X: pd.DataFrame) -> np.ndarray:
        return self.mu1.predict_proba(X)[:, 1] - self.mu0.predict_proba(X)[:, 1]

    def predict_x_learner(self, X: pd.DataFrame) -> np.ndarray:
        g = self.propensity_w
        return g * self.tau0.predict(X) + (1.0 - g) * self.tau1.predict(X)
