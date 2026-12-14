"""Giam sat troi dat du lieu, phan phoi diem so va suy giam hieu nang mo hinh (MBMS)."""
import numpy as np
import pandas as pd


def compute_drift_metrics(
    p_base: np.ndarray,
    p_curr: np.ndarray,
    n_bins: int = 10,
    psi_warn: float = 0.10,
    psi_retrain: float = 0.25,
) -> dict:
    """Tinh PSI va KL Divergence giua phan phoi goc va phan phoi hien hanh (Cong thuc 9.2)."""
    p_base = np.asarray(p_base, dtype=float)
    p_curr = np.asarray(p_curr, dtype=float)
    p_base = p_base[np.isfinite(p_base)]
    p_curr = p_curr[np.isfinite(p_curr)]

    if len(p_base) == 0 or len(p_curr) == 0:
        return {"psi": 0.0, "kl_divergence": 0.0, "status": "INSUFFICIENT_DATA"}

    quantiles = np.unique(np.quantile(p_base, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(quantiles) < 3:
        return {"psi": 0.0, "kl_divergence": 0.0, "status": "STABLE"}

    quantiles[0], quantiles[-1] = -np.inf, np.inf
    q_base = np.clip(np.histogram(p_base, bins=quantiles)[0] / len(p_base), 1e-6, 1.0)
    q_curr = np.clip(np.histogram(p_curr, bins=quantiles)[0] / len(p_curr), 1e-6, 1.0)

    psi = float(np.sum((q_curr - q_base) * np.log(q_curr / q_base)))
    kl_div = float(np.sum(q_curr * np.log(q_curr / q_base)))

    if psi >= psi_retrain:
        status = "RETRAIN_REQUIRED"
    elif psi >= psi_warn:
        status = "WARNING_DRIFT"
    else:
        status = "STABLE"

    return {"psi": psi, "kl_divergence": kl_div, "status": status}


def monitor_feature_drift(
    X_base: pd.DataFrame,
    X_curr: pd.DataFrame,
    feature_cols: list[str],
    psi_warn: float = 0.10,
    psi_retrain: float = 0.25,
) -> pd.DataFrame:
    """Tinh chi so troi dat PSI & KL tren tung dac trung dau vao va xep hang muc do bien dong."""
    rows = []
    for col in feature_cols:
        if col not in X_base.columns or col not in X_curr.columns:
            continue
        res = compute_drift_metrics(
            X_base[col].values,
            X_curr[col].values,
            psi_warn=psi_warn,
            psi_retrain=psi_retrain,
        )
        rows.append({
            "feature": col,
            "base_mean": float(np.nanmean(X_base[col].values)),
            "curr_mean": float(np.nanmean(X_curr[col].values)),
            "psi": res["psi"],
            "kl_divergence": res["kl_divergence"],
            "status": res["status"],
        })
    if not rows:
        return pd.DataFrame(columns=["feature", "base_mean", "curr_mean", "psi", "kl_divergence", "status"])
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def evaluate_model_health(
    score_drift: dict,
    feature_drift_df: pd.DataFrame,
    auc_baseline: float | None = None,
    auc_current: float | None = None,
    auc_drop_retrain: float = 0.03,
) -> dict:
    """Tong hop trang thai suc khoe mo hinh dua tren Score Drift, Feature Drift va AUC Drop."""
    reasons = []
    status = "STABLE"

    if score_drift["status"] == "RETRAIN_REQUIRED":
        status = "RETRAIN_REQUIRED"
        reasons.append(f"Score PSI={score_drift['psi']:.4f} vuot nguong huan luyen lai")
    elif score_drift["status"] == "WARNING_DRIFT":
        status = "WARNING_DRIFT"
        reasons.append(f"Score PSI={score_drift['psi']:.4f} o muc canh bao")

    drifted_feats = feature_drift_df[feature_drift_df["status"] == "RETRAIN_REQUIRED"]
    if len(drifted_feats) >= 3:
        status = "RETRAIN_REQUIRED"
        reasons.append(f"Co {len(drifted_feats)} dac trung troi dat manh ({', '.join(drifted_feats['feature'].head(3))})")
    elif len(drifted_feats) > 0 and status == "STABLE":
        status = "WARNING_DRIFT"
        reasons.append(f"Dac trung troi dat: {', '.join(drifted_feats['feature'].head(3))}")

    auc_drop = 0.0
    if auc_baseline is not None and auc_current is not None:
        auc_drop = float(auc_baseline - auc_current)
        if auc_drop >= auc_drop_retrain:
            status = "RETRAIN_REQUIRED"
            reasons.append(f"AUC giam {auc_drop:.4f} >= nguong {auc_drop_retrain:.4f}")

    return {
        "overall_status": status,
        "score_psi": score_drift["psi"],
        "score_kl": score_drift["kl_divergence"],
        "n_drifted_features": int(len(drifted_feats)),
        "top_drifted_feature": str(feature_drift_df.iloc[0]["feature"]) if len(feature_drift_df) > 0 else "",
        "max_feature_psi": float(feature_drift_df["psi"].max()) if len(feature_drift_df) > 0 else 0.0,
        "auc_drop": auc_drop,
        "reasons": reasons if reasons else ["Phan phoi va hieu nang on dinh"],
    }