"""Hieu chuan xac suat dau ra va kiem tra sai lech decile / ECE."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


class ProbabilityCalibrator:
    """Hieu chuan xac suat tho sang xac suat thuc nghiem bang Isotonic Regression."""

    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip")

    def fit(self, p_raw: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        self.iso.fit(p_raw, y_true)
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        return self.iso.predict(p_raw)

    @staticmethod
    def max_decile_error(p_cal: np.ndarray, y_true: np.ndarray) -> float:
        """Do sai lech lon nhat giua xac suat du bao va ti le thuc te tren 10 decile."""
        df = pd.DataFrame({"p": p_cal, "y": y_true})
        df["bin"] = pd.qcut(df["p"].rank(method="first"), 10, labels=False)
        agg = df.groupby("bin").agg(p_mean=("p", "mean"), y_mean=("y", "mean"))
        return float(np.abs(agg["p_mean"] - agg["y_mean"]).max())

    @staticmethod
    def expected_calibration_error(p_cal: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
        """Tinh Expected Calibration Error (ECE) theo Cong thuc 6.3."""
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = len(y_true)
        for b in range(n_bins):
            mask = (p_cal >= bins[b]) & (p_cal < bins[b + 1] if b < n_bins - 1 else p_cal <= bins[b + 1])
            if mask.sum() > 0:
                ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(p_cal[mask].mean()))
        return float(ece)
