"""Bo giai Toi uu hoa Quyet dinh: Block-MILP Branch-and-Cut & Constrained Decay-Greedy."""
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
    routing_branches: np.ndarray = None,
) -> pd.DataFrame:
    """Phan bo toi da kmax luot/thue bao voi suy giam delta^(k-1) & tran khung gio."""
    n = len(msisdn_hashes)
    if n == 0 or not np.any(base_ev > 0):
        return pd.DataFrame(
            columns=["subscriber_key", "msisdn_hash", "routing_branch", "temp_id", "template_code", "khung_gio", "eiv", "send_round"]
        )

    all_eiv = np.concatenate([base_ev * (delta ** k) for k in range(kmax)])
    all_who = np.tile(np.arange(n), kmax)
    all_round = np.repeat(np.arange(1, kmax + 1), n)

    pos_idx = np.where(all_eiv > 0)[0]
    order = pos_idx[np.argsort(-all_eiv[pos_idx])]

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
        "eiv": np.round(all_eiv[take], 2),
        "send_round": all_round[take],
    })
    if subscriber_keys is not None:
        out.insert(0, "subscriber_key", subscriber_keys[who_take])
    if routing_branches is not None:
        out.insert(2 if subscriber_keys is not None else 1, "routing_branch", routing_branches[who_take])
    if template_codes is not None:
        out["template_code"] = template_codes[who_take]
    return out


def solve_block_milp_allocation(
    scored_df: pd.DataFrame,
    eiv_slot_matrix: np.ndarray,
    slots: list[str],
    quota: int = 300_000,
    kmax: int = 4,
    delta: float = 0.6,
    slot_capacity_ratios: dict[str, float] | None = None,
    block_size: int = 2_000,
) -> pd.DataFrame:
    """
    Giai bai toan MILP theo lo (Block-MILP) chon bo ba (Thue bao i, Mau tin m*, Khung gio t)
    de toi da hoa tong doanh thu gia tang ky vong EIV(i, m, t) duoi rang buoc Tri thuc.
    """
    valid_mask = scored_df["eiv_best_vnd"].values > 0
    df_pos = scored_df[valid_mask].reset_index(drop=True)
    mat_pos = eiv_slot_matrix[valid_mask]
    if len(df_pos) == 0:
        return allocate_quota_multi_round(np.array([]), np.array([]))

    n_slots = len(slots)
    ratios = slot_capacity_ratios or {s: 1.0 / n_slots for s in slots}
    slot_caps = {j: int(np.ceil(quota * ratios.get(s, 1.0 / n_slots))) for j, s in enumerate(slots)}
    slot_used = {j: 0 for j in range(n_slots)}

    selected_rows = []
    total_sent = 0

    for r in range(1, kmax + 1):
        if total_sent >= quota:
            break
        round_decay = delta ** (r - 1)
        order_sub = np.argsort(-(df_pos["eiv_best_vnd"].values * round_decay))

        for start in range(0, len(order_sub), block_size):
            rem_quota = quota - total_sent
            if rem_quota <= 0:
                break
            idx_block = order_sub[start:start + block_size]
            m_sub = len(idx_block)
            sub_mat = mat_pos[idx_block] * round_decay
            n_vars = m_sub * n_slots

            # Ap dung rang buoc Phan he Tri thuc: 1 tin/thue bao/luot, tran khung gio & ngan sach
            rows_a, ub_list = [], []
            for i in range(m_sub):
                row = np.zeros(n_vars)
                row[i * n_slots:(i + 1) * n_slots] = 1.0
                rows_a.append(row)
                ub_list.append(1.0)

            for j in range(n_slots):
                row = np.zeros(n_vars)
                row[j::n_slots] = 1.0
                rows_a.append(row)
                ub_list.append(float(max(slot_caps[j] - slot_used[j], 0)))

            rows_a.append(np.ones(n_vars))
            ub_list.append(float(rem_quota))

            res = milp(
                c=-sub_mat.ravel(),
                integrality=np.ones(n_vars),
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(np.array(rows_a), -np.inf, np.array(ub_list)),
                options={"time_limit": 5.0},
            )
            if res.x is None:
                continue

            sol_mat = np.rint(res.x).reshape(m_sub, n_slots)
            chosen_i, chosen_j = np.where(sol_mat == 1)
            for i_loc, j_slot in zip(chosen_i, chosen_j):
                orig_idx = idx_block[i_loc]
                row_sub = df_pos.iloc[orig_idx]
                selected_rows.append({
                    "subscriber_key": row_sub["subscriber_key"],
                    "msisdn_hash": row_sub["msisdn_hash"],
                    "routing_branch": row_sub["routing_branch"],
                    "temp_id": int(row_sub["best_temp_id"]),
                    "template_code": row_sub["best_template_code"],
                    "khung_gio": slots[j_slot],
                    "eiv": round(float(sub_mat[i_loc, j_slot]), 2),
                    "send_round": r,
                })
                slot_used[j_slot] += 1
                total_sent += 1

    return pd.DataFrame(selected_rows)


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
    for i in range(n_sub):
        row = np.zeros(n_vars)
        row[i * n_slots:(i + 1) * n_slots] = 1.0
        rows_a.append(row)
        ub_list.append(1.0)
    for j in range(n_slots):
        row = np.zeros(n_vars)
        row[j::n_slots] = 1.0
        rows_a.append(row)
        ub_list.append(float(q_slot))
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