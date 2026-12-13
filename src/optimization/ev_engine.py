"""Dong co lien ket mo hinh va tinh doanh thu ky vong EV(i, t, s)."""
import numpy as np
import pandas as pd


def apply_denomination_rules(sc_df: pd.DataFrame) -> np.ndarray:
    """Ap bo luat menh gia V0-V6 dua tren chi tieu Garena trung binh thang."""
    monthly_g_spend = sc_df["g_amt_90d"].fillna(0).values / 3.0
    ever_garena = sc_df["ever_garena"].fillna(0).values
    return np.select(
        [
            ever_garena == 0,
            monthly_g_spend <= 11_100,
            monthly_g_spend <= 22_200,
            monthly_g_spend <= 55_600,
            monthly_g_spend <= 111_100,
            monthly_g_spend <= 222_200,
        ],
        [20_000, 10_000, 20_000, 50_000, 100_000, 200_000],
        default=500_000,
    ).astype(float)


def compute_ev_m1_fallback(p_buy: np.ndarray, denom_vnd: np.ndarray, theta: float = 0.05, eps: float = 0.002, mult: float = 1.21) -> np.ndarray:
    """Cong thuc EV du phong khi chi co mo hinh M1."""
    return (theta * p_buy + eps * (1.0 - p_buy)) * denom_vnd * mult


def compute_ev_calibrated(p_click: np.ndarray, r_pay: float, denom_vnd: np.ndarray) -> np.ndarray:
    """Cong thuc EV chuan hoa theo pheu that: EV = p_click * r_pay * v(i)."""
    return p_click * r_pay * denom_vnd
