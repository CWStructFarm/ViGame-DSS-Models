"""Mo hinh du doan roi bo pheu chuyen doi sau buoc click (Funnel Drop-off)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from src.mbms.calibration import ProbabilityCalibrator


class FunnelDropoffModel:
    """Du doan xac suat khach hang roi bo sau khi click link va uoc luong r_pay(i)."""

    def __init__(self, calibration_method: str = "isotonic", random_state: int = 42):
        self.calibration_method = calibration_method
        self.random_state = random_state
        self.params = dict(
            objective="binary",
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=80,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.clf = lgb.LGBMClassifier(**self.params)
        self.calibrator = ProbabilityCalibrator(method=calibration_method)
        self.base_dropoff_rate = 0.65

    def fit(self, X: pd.DataFrame, y_dropped: np.ndarray) -> "FunnelDropoffModel":
        y_arr = np.asarray(y_dropped, dtype=int)
        self.base_dropoff_rate = float(y_arr.mean())

        if len(X) >= 500:
            self.calibrator, _ = ProbabilityCalibrator.fit_oof_calibrator(
                estimator_factory=lambda: lgb.LGBMClassifier(**self.params),
                X=X,
                y=y_arr,
                method=self.calibration_method,
                n_splits=5,
                random_state=self.random_state,
            )
            self.clf.fit(X, y_arr)
        else:
            split = max(int(len(X) * 0.8), 1)
            self.clf.fit(X.iloc[:split], y_arr[:split])
            p_cal_raw = self.clf.predict_proba(X.iloc[split:])[:, 1]
            self.calibrator.fit(p_cal_raw, y_arr[split:])
        return self

    def predict_dropoff_prob(self, X: pd.DataFrame) -> np.ndarray:
        """Xac suat roi bo sau click (da hieu chuan)."""
        return self.calibrator.transform(self.clf.predict_proba(X)[:, 1])

    def predict_payment_conversion(self, X: pd.DataFrame, clip_bounds: tuple[float, float] = (0.05, 0.90)) -> np.ndarray:
        """Xac suat hoan tat thanh toan sau click: r_pay(i) = 1 - P(dropoff | click, x_i)."""
        p_drop = self.predict_dropoff_prob(X)
        return np.clip(1.0 - p_drop, clip_bounds[0], clip_bounds[1])