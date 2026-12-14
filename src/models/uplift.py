"""Mo hinh tac dong gia tang (Uplift Modeling): T-Learner, X-Learner va DR-Learner."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


class UpliftSuite:
    """Uoc luong hieu ung tac dong nhan qua co dieu kien CATE(x) va phan khuc thue bao."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        cls_params = dict(
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=100,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=150,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        reg_params = dict(
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=100,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=150,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.mu1 = lgb.LGBMClassifier(**cls_params)
        self.mu0 = lgb.LGBMClassifier(**cls_params)
        self.tau1 = lgb.LGBMRegressor(**reg_params)
        self.tau0 = lgb.LGBMRegressor(**reg_params)
        self.propensity_model = lgb.LGBMClassifier(
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=150,
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.tau_dr = lgb.LGBMRegressor(**reg_params)
        self.propensity_w = 0.88

    def fit(self, X: pd.DataFrame, w_treat: np.ndarray, y: np.ndarray) -> "UpliftSuite":
        """Huan luyen dong thoi T-Learner, X-Learner va DR-Learner (Doubly Robust)."""
        w_arr = np.asarray(w_treat, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        self.propensity_w = float(w_arr.mean())

        # 1. T-Learner
        self.mu1.fit(X[w_arr == 1], y_arr[w_arr == 1])
        self.mu0.fit(X[w_arr == 0], y_arr[w_arr == 0])

        # 2. X-Learner (3 giai doan)
        d1 = y_arr[w_arr == 1] - self.mu0.predict_proba(X[w_arr == 1])[:, 1]
        d0 = self.mu1.predict_proba(X[w_arr == 0])[:, 1] - y_arr[w_arr == 0]
        self.tau1.fit(X[w_arr == 1], d1)
        self.tau0.fit(X[w_arr == 0], d0)

        # 3. DR-Learner voi Out-of-Fold Cross-Fitting
        n = len(X)
        mu1_oof = np.zeros(n, dtype=float)
        mu0_oof = np.zeros(n, dtype=float)
        e_oof = np.full(n, self.propensity_w, dtype=float)

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        for tr_idx, va_idx in skf.split(X, w_arr):
            X_tr, w_tr, y_tr = X.iloc[tr_idx], w_arr[tr_idx], y_arr[tr_idx]
            X_va = X.iloc[va_idx]

            m1 = lgb.LGBMClassifier(
                learning_rate=0.05, num_leaves=31, min_child_samples=100,
                n_estimators=120, random_state=self.random_state, n_jobs=-1, verbose=-1
            ).fit(X_tr[w_tr == 1], y_tr[w_tr == 1])
            m0 = lgb.LGBMClassifier(
                learning_rate=0.05, num_leaves=31, min_child_samples=100,
                n_estimators=120, random_state=self.random_state, n_jobs=-1, verbose=-1
            ).fit(X_tr[w_tr == 0], y_tr[w_tr == 0])
            ep = lgb.LGBMClassifier(
                learning_rate=0.05, num_leaves=15, min_child_samples=150,
                n_estimators=80, random_state=self.random_state, n_jobs=-1, verbose=-1
            ).fit(X_tr, w_tr)

            mu1_oof[va_idx] = m1.predict_proba(X_va)[:, 1]
            mu0_oof[va_idx] = m0.predict_proba(X_va)[:, 1]
            e_oof[va_idx] = np.clip(ep.predict_proba(X_va)[:, 1], 0.05, 0.95)

        dr_pseudo = (
            (mu1_oof - mu0_oof)
            + (w_arr * (y_arr - mu1_oof)) / e_oof
            - ((1 - w_arr) * (y_arr - mu0_oof)) / (1.0 - e_oof)
        )
        self.tau_dr.fit(X, dr_pseudo)
        return self

    def predict_t_learner(self, X: pd.DataFrame) -> np.ndarray:
        return self.mu1.predict_proba(X)[:, 1] - self.mu0.predict_proba(X)[:, 1]

    def predict_x_learner(self, X: pd.DataFrame) -> np.ndarray:
        g = self.propensity_w
        return g * self.tau0.predict(X) + (1.0 - g) * self.tau1.predict(X)

    def predict_dr_learner(self, X: pd.DataFrame) -> np.ndarray:
        return self.tau_dr.predict(X)

    def predict_consensus_cate(self, X: pd.DataFrame) -> np.ndarray:
        """Ket hop on dinh giua T-Learner va DR-Learner de giam phuong sai uoc luong."""
        return 0.5 * self.predict_t_learner(X) + 0.5 * self.predict_dr_learner(X)

    @staticmethod
    def segment_subscribers(
        tau_pred: np.ndarray,
        min_cate_threshold: float = -0.0005,
        persuadable_quantile: float = 0.70,
    ) -> np.ndarray:
        """Phan khuc thue bao theo CATE(x): Persuadable, Neutral, Sleeping_Dog."""
        q_cut = float(np.quantile(tau_pred, persuadable_quantile))
        return np.where(
            tau_pred < min_cate_threshold,
            "Sleeping_Dog",
            np.where(tau_pred >= max(q_cut, 0.0005), "Persuadable", "Neutral"),
        )