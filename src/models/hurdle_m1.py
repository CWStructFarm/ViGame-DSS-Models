"""Nhom mo hinh Two-Stage Hurdle: M1 Propensity-to-Buy (LightGBM) + Gamma Value."""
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

    def __init__(
        self,
        calibration_method: str = "isotonic",
        stage2_backend: str = "gamma_glm",
        random_state: int = 42,
    ):
        self.calibration_method = calibration_method
        self.stage2_backend = stage2_backend
        self.random_state = random_state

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
        self.calibrator = ProbabilityCalibrator(method=calibration_method)

        if stage2_backend == "lgbm_gamma":
            self.stage2_gamma = lgb.LGBMRegressor(
                objective="gamma",
                learning_rate=0.04,
                num_leaves=31,
                min_child_samples=50,
                n_estimators=250,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            self.stage2_gamma = make_pipeline(
                SimpleImputer(strategy="constant", fill_value=0.0),
                StandardScaler(),
                GammaRegressor(alpha=1.0, max_iter=500),
            )
        self.best_iteration = 150
        self.feature_names_: list[str] = []

    def fit_stage1(
        self,
        X_tr: pd.DataFrame,
        y_tr: np.ndarray,
        use_oof_calibration: bool = True,
    ) -> "TwoStageHurdleModel":
        """Huan luyen M1 voi early stopping va hieu chuan khong ro ri (OOF)."""
        self.feature_names_ = list(X_tr.columns)
        rng = np.random.default_rng(self.random_state)
        in_train = rng.random(len(X_tr)) < 0.9

        self.stage1_gbm.fit(
            X_tr[in_train],
            y_tr[in_train],
            eval_set=[(X_tr[~in_train], y_tr[~in_train])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        self.best_iteration = max(int(self.stage1_gbm.best_iteration_), 60)

        if use_oof_calibration and len(X_tr) >= 1000:
            oof_params = {**self.params, "n_estimators": self.best_iteration}
            self.calibrator, _ = ProbabilityCalibrator.fit_oof_calibrator(
                estimator_factory=lambda: lgb.LGBMClassifier(**oof_params),
                X=X_tr,
                y=y_tr,
                method=self.calibration_method,
                n_splits=5,
                random_state=self.random_state,
            )
            full_params = {**self.params, "n_estimators": self.best_iteration}
            self.stage1_gbm = lgb.LGBMClassifier(**full_params).fit(X_tr, y_tr)
        else:
            p_holdout = self.stage1_gbm.predict_proba(X_tr[~in_train])[:, 1]
            self.calibrator.fit(p_holdout, y_tr[~in_train])

        return self

    def refit_stage1_full(
        self,
        X_all: pd.DataFrame,
        y_all: np.ndarray,
        X_cal: pd.DataFrame,
        y_cal: np.ndarray,
    ) -> "TwoStageHurdleModel":
        """Huan luyen lai tren tap train + valid truoc khi cham diem tap score."""
        self.feature_names_ = list(X_all.columns)
        full_params = {**self.params, "n_estimators": self.best_iteration}
        self.stage1_gbm = lgb.LGBMClassifier(**full_params).fit(X_all, y_all)
        self.calibrator.fit(self.stage1_gbm.predict_proba(X_cal)[:, 1], y_cal)
        return self

    def predict_propensity(self, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        p_raw = self.stage1_gbm.predict_proba(X)[:, 1]
        return self.calibrator.transform(p_raw) if calibrated else p_raw

    def fit_stage2_value(self, X_pos: pd.DataFrame, amount_pos: np.ndarray) -> "TwoStageHurdleModel":
        """Huan luyen mo hinh Gamma uoc luong menh gia ky vong tren tap giao dich duong."""
        y_pos = np.clip(np.asarray(amount_pos, dtype=float), 10_000.0, 500_000.0)
        self.stage2_gamma.fit(X_pos, y_pos)
        return self

    def predict_expected_value(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.stage2_gamma.predict(X), 10_000.0, 500_000.0)

    def get_feature_importance(self, top_k: int = 15) -> pd.DataFrame:
        """Xuat bang do quan trong dac trung phuc vu bao cao SHAP/Gain."""
        importances = self.stage1_gbm.feature_importances_
        names = self.feature_names_ or [f"f_{i}" for i in range(len(importances))]
        df = pd.DataFrame({"feature": names, "importance_split": importances})
        df["importance_pct"] = df["importance_split"] / max(df["importance_split"].sum(), 1) * 100.0
        return df.sort_values("importance_split", ascending=False).head(top_k).reset_index(drop=True)