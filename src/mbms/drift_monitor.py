"""Giam sat troi dat phan phoi du lieu va mo hinh (PSI & KL Divergence)."""
import numpy as np


def compute_drift_metrics(p_base: np.ndarray, p_curr: np.ndarray, n_bins: int = 10) -> dict:
    """Tinh PSI va KL Divergence giua phan phoi goc va phan phoi hien hanh (Cong thuc 9.2)."""
    quantiles = np.quantile(p_base, np.linspace(0.0, 1.0, n_bins + 1))
    quantiles[0], quantiles[-1] = -np.inf, np.inf
    q_base = np.clip(np.histogram(p_base, bins=quantiles)[0] / max(len(p_base), 1), 1e-6, 1.0)
    q_curr = np.clip(np.histogram(p_curr, bins=quantiles)[0] / max(len(p_curr), 1), 1e-6, 1.0)

    psi = float(np.sum((q_curr - q_base) * np.log(q_curr / q_base)))
    kl_div = float(np.sum(q_curr * np.log(q_curr / q_base)))

    if psi >= 0.25:
        status = "RETRAIN_REQUIRED"
    elif psi >= 0.10:
        status = "WARNING_DRIFT"
    else:
        status = "STABLE"

    return {"psi": psi, "kl_divergence": kl_div, "status": status}
