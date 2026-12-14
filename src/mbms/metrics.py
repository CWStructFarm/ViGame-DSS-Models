"""Bo chi so danh gia toan he thong theo Bang 9.1 dac ta mo hinh Vigame DSS."""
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
from src.mbms.calibration import ProbabilityCalibrator


def compute_rig(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Relative Information Gain (RIG) so voi mo hinh du doan hang so."""
    p_bar = float(np.clip(y_true.mean(), 1e-7, 1.0 - 1e-7))
    base_ll = -(p_bar * np.log(p_bar) + (1.0 - p_bar) * np.log(1.0 - p_bar))
    p_clip = np.clip(p_pred, 1e-7, 1.0 - 1e-7)
    return float(1.0 - (log_loss(y_true, p_clip) / base_ll))


def compute_lift_at_k(y_true: np.ndarray, scores: np.ndarray, k: float = 0.05) -> float:
    """Tinh he so Lift tai top k% dan so."""
    order = np.argsort(-scores)
    top_n = max(int(len(y_true) * k), 1)
    return float(y_true[order][:top_n].mean() / max(y_true.mean(), 1e-9))


def evaluate_binary_classifier(y_true: np.ndarray, p_pred: np.ndarray, threshold: float = 0.5) -> dict:
    """Chi so danh gia bo phan loai nhi phan kem chi so hieu chuan."""
    p_clip = np.clip(p_pred, 1e-7, 1.0 - 1e-7)
    y_hat = (p_clip >= threshold).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y_true, p_clip)),
        "pr_auc": float(average_precision_score(y_true, p_clip)),
        "log_loss": float(log_loss(y_true, p_clip)),
        "rig": compute_rig(y_true, p_clip),
        "lift_5pct": compute_lift_at_k(y_true, p_clip, 0.05),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "brier": float(brier_score_loss(y_true, p_clip)),
        "ece": ProbabilityCalibrator.expected_calibration_error(p_clip, y_true),
        "max_decile_error": ProbabilityCalibrator.max_decile_error(p_clip, y_true),
    }


def evaluate_positive_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Chi so hoi quy menh gia duong (RMSE+, MAPE+, Gamma Deviance)."""
    y_true_clip = np.clip(y_true, 1000.0, None)
    y_pred_clip = np.clip(y_pred, 1000.0, None)
    return {
        "rmse_pos": float(root_mean_squared_error(y_true_clip, y_pred_clip)),
        "mape_pos_pct": float(mean_absolute_percentage_error(y_true_clip, y_pred_clip) * 100.0),
        "gamma_deviance": float(mean_gamma_deviance(y_true_clip, y_pred_clip)),
    }


def evaluate_uplift(y_true: np.ndarray, w_treat: np.ndarray, tau_pred: np.ndarray) -> dict:
    """Tinh AUUC, He so Qini (Q_coeff), Uplift@20% va ty le Sleeping Dogs."""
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
    t_slice = y_s[:k20][w_s[:k20] == 1]
    c_slice = y_s[:k20][w_s[:k20] == 0]
    up_20 = float((t_slice.mean() if len(t_slice) else 0.0) - (c_slice.mean() if len(c_slice) else 0.0))

    return {
        "auuc": auuc,
        "qini_coeff": q_coeff,
        "uplift_20pct": up_20,
        "sleeping_dog_rate": float((tau_pred < 0).mean()),
    }


def evaluate_ranking_slots(slot_probs: np.ndarray, true_slot_idx: np.ndarray) -> dict:
    """Tinh HitRate@1, HitRate@2, MRR va NDCG@3 cho bai toan toi uu khung gio (STO)."""
    n_ev = len(true_slot_idx)
    true_scores = slot_probs[np.arange(n_ev), true_slot_idx][:, None]
    ranks = 1 + (slot_probs > true_scores).sum(axis=1)
    ndcg_3 = np.where(ranks <= 3, 1.0 / np.log2(ranks + 1.0), 0.0)
    return {
        "hit_rate_1": float((ranks <= 1).mean()),
        "hit_rate_2": float((ranks <= 2).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "ndcg_3": float(ndcg_3.mean()),
    }