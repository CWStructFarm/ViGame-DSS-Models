"""Bo giai toi uu phan bo quota SMS (Greedy suy giam & MILP Branch-and-Cut)."""
import time
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def allocate_quota_multi_round(
    msisdn_hashes: np.ndarray,
    base_ev: np.ndarray,
    quota: int = 300_000,
    kmax: int = 4,
    delta: float = 0.6,
    temp_ids: np.ndarray = None,
    slots: np.ndarray = None,
) -> pd.DataFrame:
    """Phan bo toi da kmax luot/thue bao voi he so suy giam delta^(k-1) cho tong quota."""
    n = len(msisdn_hashes)
    all_ev = np.concatenate([base_ev * (delta ** k) for k in range(kmax)])
    all_who = np.tile(np.arange(n), kmax)
    all_round = np.repeat(np.arange(1, kmax + 1), n)

    take = np.argsort(-all_ev)[:quota]
    out = pd.DataFrame({
        "msisdn_hash": msisdn_hashes[all_who[take]],
        "temp_id": temp_ids[all_who[take]] if temp_ids is not None else "",
        "khung_gio": slots[all_who[take]] if slots is not None else "",
        "ev": np.round(all_ev[take], 2),
        "send_round": all_round[take],
    })
    return out


def benchmark_milp_vs_greedy(eiv_matrix: np.ndarray, q_total: int = 800, q_slot: int = 220) -> dict:
    """So sanh nghiem toi uu toan cuc MILP (Branch-and-Cut) voi xep hang Greedy."""
    n_sub, n_slots = eiv_matrix.shape
    n_vars = n_sub * n_slots
    c_obj = -eiv_matrix.ravel()

    rows_a, ub_list = [], []
    # Moi thue bao toi da 1 tin/ngay
    for i in range(n_sub):
        row = np.zeros(n_vars)
        row[i * n_slots:(i + 1) * n_slots] = 1.0
        rows_a.append(row)
        ub_list.append(1.0)
    # Tran cong suat tung khung gio Q_t
    for j in range(n_slots):
        row = np.zeros(n_vars)
        row[j::n_slots] = 1.0
        rows_a.append(row)
        ub_list.append(float(q_slot))
    # Tong ngan sach quota Q
    rows_a.append(np.ones(n_vars))
    ub_list.append(float(q_total))

    t0 = time.time()
    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.array(rows_a), -np.inf, np.array(ub_list)),
    )
    solve_sec = time.time() - t0
    z_milp = float(-res.fun)
    gap_pct = float(getattr(res, "mip_gap", 0.0) * 100.0)

    # Greedy co rang buoc
    order = np.argsort(-eiv_matrix.ravel())
    used_u, used_s, z_greedy, cnt = np.zeros(n_sub), np.zeros(n_slots), 0.0, 0
    for idx in order:
        if cnt >= q_total:
            break
        u_i, s_j = divmod(idx, n_slots)
        if used_u[u_i] < 1 and used_s[s_j] < q_slot:
            used_u[u_i] = 1
            used_s[s_j] += 1
            z_greedy += float(eiv_matrix[u_i, s_j])
            cnt += 1

    uplift_milp_pct = (z_milp - z_greedy) / max(z_greedy, 1e-6) * 100.0
    return {
        "z_milp": z_milp,
        "z_greedy": z_greedy,
        "gap_pct": gap_pct,
        "uplift_lift_milp_pct": float(uplift_milp_pct),
        "solve_time_sec": float(solve_sec),
    }
