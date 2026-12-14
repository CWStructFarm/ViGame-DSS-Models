"""Bo giai toi uu phan bo quota SMS (Constrained Decay-Greedy & MILP Branch-and-Cut)."""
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
    slot_capacity_ratios: dict[str, float] | None = None,
    subscriber_keys: np.ndarray = None,
    template_codes: np.ndarray = None,
) -> pd.DataFrame:
    """
    Phan bo toi da kmax luot/thue bao voi he so suy giam delta^(k-1) cho tong quota,
    dong thoi tuan thu tran cong suat tung khung gio (neu co).
    """
    n = len(msisdn_hashes)
    valid_mask = base_ev > 0
    if not np.any(valid_mask):
        return pd.DataFrame(columns=["msisdn_hash", "temp_id", "khung_gio", "ev", "send_round"])

    all_ev = np.concatenate([base_ev * (delta ** k) for k in range(kmax)])
    all_who = np.tile(np.arange(n), kmax)
    all_round = np.repeat(np.arange(1, kmax + 1), n)

    # Loc bo cac ung vien co EV <= 0 (vd: nhom Sleeping Dogs bi chan)
    pos_idx = np.where(all_ev > 0)[0]
    order = pos_idx[np.argsort(-all_ev[pos_idx])]

    if slots is None or not slot_capacity_ratios:
        take = order[:quota]
    else:
        slot_caps = {s: int(np.ceil(quota * ratio)) for s, ratio in slot_capacity_ratios.items()}
        slot_used = {s: 0 for s in slot_caps}
        chosen = []
        for idx in order:
            if len(chosen) >= quota:
                break
            s_code = str(slots[all_who[idx]])
            cap = slot_caps.get(s_code, quota)
            if slot_used.get(s_code, 0) < cap:
                slot_used[s_code] = slot_used.get(s_code, 0) + 1
                chosen.append(idx)
        take = np.array(chosen, dtype=int)

    who_take = all_who[take]
    out = pd.DataFrame({
        "msisdn_hash": msisdn_hashes[who_take],
        "temp_id": temp_ids[who_take] if temp_ids is not None else "",
        "khung_gio": slots[who_take] if slots is not None else "",
        "ev": np.round(all_ev[take], 2),
        "send_round": all_round[take],
    })
    if subscriber_keys is not None:
        out.insert(0, "subscriber_key", subscriber_keys[who_take])
    if template_codes is not None:
        out["template_code"] = template_codes[who_take]
    return out


def benchmark_milp_vs_greedy(
    eiv_matrix: np.ndarray,
    q_total: int = 800,
    q_slot: int = 220,
    time_limit_sec: float = 15.0,
) -> dict:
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
        options={"time_limit": time_limit_sec},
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