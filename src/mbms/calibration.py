"""Hieu chuan xac suat dau ra (Isotonic / Platt Scaling) va kiem dinh do tin cay."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


class ProbabilityCalibrator:
    """Bo hieu chuan xac suat tho sang xac suat hau nghiem thuc nghiem."""

    def __init__(self, method: str = "isotonic"):
        if method not in ("isotonic", "platt", "none"):
            raise ValueError(f"Phuong phap hieu chuan khong hop le: {method}")
        self.method = method
        self.iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        self.platt = LogisticRegression(C=1.0, solver="lbfgs")
        self.is_fitted = False

    def fit(self, p_raw: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        p_raw = np.asarray(p_raw, dtype=float)
        y_true = np.asarray(y_true, dtype=int)
        if self.method == "isotonic":
            self.iso.fit(p_raw, y_true)
        elif self.method == "platt":
            self.platt.fit(_logit(p_raw).reshape(-1, 1), y_true)
        self.is_fitted = True
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p_raw = np.asarray(p_raw, dtype=float)
        if not self.is_fitted or self.method == "none":
            return np.clip(p_raw, 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            return np.clip(self.iso.predict(p_raw), 1e-6, 1.0 - 1e-6)
        return np.clip(self.platt.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)

    @classmethod
    def fit_oof_calibrator(
        cls,
        estimator_factory,
        X: pd.DataFrame,
        y: np.ndarray,
        method: str = "isotonic",
        n_splits: int = 5,
        random_state: int = 42,
    ) -> tuple["ProbabilityCalibrator", np.ndarray]:
        """Huan luyen bo hieu chuan tren du bao Out-of-Fold de loai bo hoan toan ro ri."""
        y_arr = np.asarray(y, dtype=int)
        oof_raw = np.zeros(len(y_arr), dtype=float)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

        for tr_idx, va_idx in skf.split(X, y_arr):
            est = estimator_factory()
            est.fit(X.iloc[tr_idx], y_arr[tr_idx])
            oof_raw[va_idx] = est.predict_proba(X.iloc[va_idx])[:, 1]

        calibrator = cls(method=method).fit(oof_raw, y_arr)
        return calibrator, calibrator.transform(oof_raw)

    @staticmethod
    def reliability_table(p_cal: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
        """Bang thong ke do tin cay theo decile phuc vu ve bieu do Calibration."""
        df = pd.DataFrame({"p": p_cal, "y": y_true})
        df["decile"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False) + 1
        agg = (
            df.groupby("decile", as_index=False)
            .agg(count=("y", "size"), p_mean=("p", "mean"), y_mean=("y", "mean"))
        )
        agg["abs_err"] = np.abs(agg["p_mean"] - agg["y_mean"])
        return agg

    @classmethod
    def max_decile_error(cls, p_cal: np.ndarray, y_true: np.ndarray) -> float:
        """Sai lech lon nhat giua xac suat du bao va ti le thuc te tren 10 decile."""
        agg = cls.reliability_table(p_cal, y_true, n_bins=10)
        return float(agg["abs_err"].max())

    @staticmethod
    def expected_calibration_error(p_cal: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
        """Tinh Expected Calibration Error (ECE) theo Cong thuc 6.3."""
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = max(len(y_true), 1)
        for b in range(n_bins):
            if b < n_bins - 1:
                mask = (p_cal >= bins[b]) & (p_cal < bins[b + 1])
            else:
                mask = (p_cal >= bins[b]) & (p_cal <= bins[b + 1])
            if mask.sum() > 0:
                ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(p_cal[mask].mean()))
        return float(ece)

    @staticmethod
    def brier_decomposition(p_cal: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> dict:
        """Phan ra Brier Score = Reliability - Resolution + Uncertainty."""
        y_arr = np.asarray(y_true, dtype=float)
        o_bar = float(y_arr.mean())
        uncertainty = o_bar * (1.0 - o_bar)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        n = max(len(y_arr), 1)
        reliability, resolution = 0.0, 0.0
        for b in range(n_bins):
            mask = (p_cal >= bins[b]) & (p_cal < bins[b + 1] if b < n_bins - 1 else p_cal <= bins[b + 1])
            nk = mask.sum()
            if nk > 0:
                pk = float(p_cal[mask].mean())
                ok = float(y_arr[mask].mean())
                reliability += (nk / n) * ((pk - ok) ** 2)
                resolution += (nk / n) * ((ok - o_bar) ** 2)
        return {
            "brier": float(reliability - resolution + uncertainty),
            "reliability": float(reliability),
            "resolution": float(resolution),
            "uncertainty": float(uncertainty),
        }