"""Mo hinh du doan roi bo pheu chuyen doi sau buoc click (Funnel Drop-off)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from src.mbms.calibration import ProbabilityCalibrator


class FunnelDropoffModel:
    """Du doan xac suat khach hang roi bo sau khi click link va hieu chuan Isotonic."""

    def __init__(self, random_state: int = 42):
        self.clf = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=80,
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.calibrator = ProbabilityCalibrator()

    def fit(self, X: pd.DataFrame, y_dropped: np.ndarray) -> "FunnelDropoffModel":
        split = int(len(X) * 0.85)
        self.clf.fit(X.iloc[:split], y_dropped[:split])
        p_cal_raw = self.clf.predict_proba(X.iloc[split:])[:, 1]
        self.calibrator.fit(p_cal_raw, y_dropped[split:])
        return self

    def predict_dropoff_prob(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.transform(self.clf.predict_proba(X)[:, 1])
