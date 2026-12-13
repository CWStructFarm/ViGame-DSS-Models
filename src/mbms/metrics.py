"""Bo chi so danh gia toan he thong theo Bang 9.1 dac ta mo hinh."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_percentage_error,
    mean_gamma_deviance,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def compute_rig(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Relative Information Gain (RIG) so voi mo hinh du doan hang so."""
    p_bar = float(np.clip(y_true.mean(), 1e-7, 1.0 - 1e-7))
    base_ll = -(p_bar * np.log(p_bar) + (1.0 - p_bar) * np.log(1.0 - p_bar))
    return float(1.0 - (log_loss(y_true, p_pred) / base_ll))


def compute_lift_at_k(y_true: np.ndarray, scores: np.ndarray, k: float = 0.05) -> float:
    """Tinh he so Lift tai top k% dan so."""
    order = np.argsort(-scores)
    top_n = max(int(len(y_true) * k), 1)
    return float(y_true[order][:top_n].mean() / max(y_true.mean(), 1e-9))


def evaluate_binary_classifier(y_true: np.ndarray, p_pred: np.ndarray, threshold: float = 0.5) -> dict:
    """Chi so danh gia bo phan loai nhi phan."""
    y_hat = (p_pred >= threshold).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y_true, p_pred)),
        "pr_auc": float(average_precision_score(y_true, p_pred)),
        "log_loss": float(log_loss(y_true, p_pred)),
        "rig": compute_rig(y_true, p_pred),
        "lift_5pct": compute_lift_at_k(y_true, p_pred, 0.05),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "brier": float(brier_score_loss(y_true, p_pred)),
    }


def evaluate_positive_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Chi so hoi quy menh gia duong (RMSE+, MAPE+, Gamma Deviance)."""
    y_pred_clip = np.clip(y_pred, 1000.0, None)
    return {
        "rmse_pos": float(root_mean_squared_error(y_true, y_pred_clip)),
        "mape_pos_pct": float(mean_absolute_percentage_error(y_true, y_pred_clip) * 100.0),
        "gamma_deviance": float(mean_gamma_deviance(y_true, y_pred_clip)),
    }


def evaluate_uplift(y_true: np.ndarray, w_treat: np.ndarray, tau_pred: np.ndarray) -> dict:
    """Tinh AUUC, He so Qini (Q_coeff) va Uplift@20% theo Cong thuc 2.5."""
    order = np.argsort(-tau_pred)
    y_s, w_s = y_true[order], w_treat[order]
    n = len(y_true)
    nt = np.maximum(np.cumsum(w_s == 1), 1)
    nc = np.maximum(np.cumsum(w_s == 0), 1)
    yt = np.cumsum(y_s * (w_s == 1))
    yc = np.cumsum(y_s * (w_s == 0))

    uplift_curve = (yt / nt - yc / nc) * (nt + nc)
    qini_curve = yt - yc * (nt / nc)
    auuc = float(np.trapezoid(uplift_curve) / (n * n))
    auqc_mod = float(np.trapezoid(qini_curve) / n)
    auqc_rnd = float(qini_curve[-1] / 2.0)
    q_coeff = float((auqc_mod - auqc_rnd) / max(abs(auqc_rnd), 1e-6))

    k20 = max(int(n * 0.20), 1)
    up_20 = float(y_s[:k20][w_s[:k20] == 1].mean() - y_s[:k20][w_s[:k20] == 0].mean())
    return {"auuc": auuc, "qini_coeff": q_coeff, "uplift_20pct": up_20}
