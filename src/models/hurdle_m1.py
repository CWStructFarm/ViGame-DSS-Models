"""Nhom mo hinh Two-Stage Hurdle: M1 Propensity-to-Buy (LightGBM) + Gamma Regressor."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.mbms.calibration import ProbabilityCalibrator


class TwoStageHurdleModel:
    """Mo hinh hai giai doan du doan xac suat mua M1 va menh gia nap ky vong."""

    def __init__(self, random_state: int = 42):
        self.params = dict(
            objective="binary",
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_estimators=600,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.stage1_gbm = lgb.LGBMClassifier(**self.params)
        self.calibrator = ProbabilityCalibrator()
        self.stage2_gamma = make_pipeline(
            SimpleImputer(strategy="constant", fill_value=0.0),
            StandardScaler(),
            GammaRegressor(alpha=1.0, max_iter=500),
        )
        self.best_iteration = 100

    def fit_stage1(self, X_tr: pd.DataFrame, y_tr: np.ndarray) -> "TwoStageHurdleModel":
        """Huan luyen M1 voi 10% early stopping de giu tap valid sach."""
        rng = np.random.default_rng(0)
        in_train = rng.random(len(X_tr)) < 0.9
        self.stage1_gbm.fit(
            X_tr[in_train],
            y_tr[in_train],
            eval_set=[(X_tr[~in_train], y_tr[~in_train])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        self.best_iteration = max(int(self.stage1_gbm.best_iteration_), 50)
        p_holdout = self.stage1_gbm.predict_proba(X_tr[~in_train])[:, 1]
        self.calibrator.fit(p_holdout, y_tr[~in_train])
        return self

    def refit_stage1_full(self, X_all: pd.DataFrame, y_all: np.ndarray, X_cal: pd.DataFrame, y_cal: np.ndarray) -> "TwoStageHurdleModel":
        """Huan luyen lai tren tap train + valid truoc khi cham diem tap score."""
        full_params = {**self.params, "n_estimators": self.best_iteration}
        self.stage1_gbm = lgb.LGBMClassifier(**full_params).fit(X_all, y_all)
        self.calibrator.fit(self.stage1_gbm.predict_proba(X_cal)[:, 1], y_cal)
        return self

    def predict_propensity(self, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        p_raw = self.stage1_gbm.predict_proba(X)[:, 1]
        return self.calibrator.transform(p_raw) if calibrated else p_raw

    def fit_stage2_value(self, X_pos: pd.DataFrame, amount_pos: np.ndarray) -> "TwoStageHurdleModel":
        """Huan luyen Gamma GLM uoc luong menh gia ky vong tren nhom co giao dich duong."""
        self.stage2_gamma.fit(X_pos, amount_pos)
        return self

    def predict_expected_value(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.stage2_gamma.predict(X), 10_000.0, 500_000.0)
