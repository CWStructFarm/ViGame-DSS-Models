"""Buoc 3: Cham diem EIV(i,m,t), tach 12% Control Group phan tang, toi uu phan bo & luu DWH."""
from datetime import datetime, timezone
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.data_contract import SCORE_OUTPUT_COLS, SEND_PLAN_OUTPUT_COLS, VigameDataContract
from src.data.vigame_data import load_parquet_or_table, query, write
from src.models.ctr_sto import SLOTS
from src.optimization.ev_engine import EVEngine, apply_denomination_rules, compute_ev_m1_fallback
from src.optimization.quota_solver import allocate_quota_multi_round, solve_block_milp_allocation


def _split_stratified_control_group(
    scored_df: pd.DataFrame,
    eiv_slot_matrix: np.ndarray,
    control_ratio: float = 0.12,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Tach ngau nhien co phan tang 10%-15% tap doi chung (is_control_group = 1) theo Slide 8."""
    if control_ratio <= 0.0:
        return scored_df, eiv_slot_matrix, scored_df.iloc[0:0].copy()

    rng = np.random.default_rng(seed)
    strata = scored_df["routing_branch"].astype(str) + "_" + scored_df["uplift_segment"].astype(str)
    is_ctrl = np.zeros(len(scored_df), dtype=bool)

    for _, idx_grp in scored_df.groupby(strata).groups.items():
        idx_arr = np.asarray(idx_grp, dtype=int)
        n_ctrl = int(np.floor(len(idx_arr) * control_ratio))
        if n_ctrl > 0:
            chosen = rng.choice(idx_arr, size=n_ctrl, replace=False)
            is_ctrl[chosen] = True

    treat_df = scored_df[~is_ctrl].reset_index(drop=True)
    treat_mat = eiv_slot_matrix[~is_ctrl]
    ctrl_df = scored_df[is_ctrl].reset_index(drop=True)
    return treat_df, treat_mat, ctrl_df


def main():
    cfg = json.loads(Path("config/campaign_params.json").read_text(encoding="utf-8"))
    kc = cfg.get("knowledge_constraints", {})
    run_id = datetime.now(timezone.utc).astimezone().strftime("SCORE_%Y%m%d_%H%M%S")

    with open("out/artifacts/trained_models.pkl", "rb") as f:
        bundle = pickle.load(f)

    feats = bundle["feats"]
    hurdle = bundle["hurdle"]
    ctr_sto = bundle["ctr_sto"]
    uplift = bundle.get("uplift")
    dropoff = bundle.get("dropoff")
    bandit = bundle.get("bandit")

    print(f"1. Nap du lieu & huan luyen lai M1 tren Train + Valid (Run: {run_id})...")
    tr_raw = load_parquet_or_table(f"dac_trung_train_{cfg['t_train']}.parquet")
    va_raw = load_parquet_or_table(f"dac_trung_valid_{cfg['t_valid']}.parquet")
    sc_raw = load_parquet_or_table(f"dac_trung_score_{cfg['t_score']}.parquet")
    map_tb = load_parquet_or_table("ma_thue_bao.parquet", fallback_table="subscriber")

    tr, _ = VigameDataContract.align_subscriber_features(tr_raw, expected_feats=feats)
    va, _ = VigameDataContract.align_subscriber_features(va_raw, expected_feats=feats)
    sc, _ = VigameDataContract.align_subscriber_features(sc_raw, expected_feats=feats)

    hurdle.refit_stage1_full(
        pd.concat([tr[feats], va[feats]], ignore_index=True),
        np.concatenate([tr["label_buy_garena_30d"].values, va["label_buy_garena_30d"].values]),
        va[feats],
        va["label_buy_garena_30d"].values,
    )

    sc_m = sc.merge(map_tb[["subscriber_key", "msisdn_hash"]], on="subscriber_key", how="inner")
    p_buy_all = hurdle.predict_propensity(sc_m[feats], calibrated=True)
    denom_all = apply_denomination_rules(sc_m)

    quota_sms = int(kc.get("quota_sms", 300_000))
    kmax = int(kc.get("max_rounds_per_sub", 4))
    delta = float(kc.get("decay_delta", 0.6))

    # 1) Phuong an du phong M1 (xep_hang_trung.csv)
    fb = cfg["m1_fallback_params"]
    ev_m1 = compute_ev_m1_fallback(p_buy_all, denom_all, theta=fb["theta"], eps=fb["eps"], mult=fb["mult"])
    rank_m1 = allocate_quota_multi_round(
        sc_m["msisdn_hash"].values,
        ev_m1,
        quota=quota_sms,
        kmax=kmax,
        delta=delta,
    ).rename(columns={"eiv": "ev"})
    Path("out").mkdir(parents=True, exist_ok=True)
    rank_m1.to_csv("out/xep_hang_trung.csv", index=False, encoding="utf-8")

    # 2) Cham diem hop nhat qua EVEngine (Model Routing DCB vs 888 & EIV(i,m,t))
    r_pay_df = query("SELECT AVG(paid) AS r_pay FROM {funnel} WHERE is_control_group = 0 AND clicked = 1")
    r_pay_real = float(r_pay_df["r_pay"].iloc[0]) if len(r_pay_df) and pd.notna(r_pay_df["r_pay"].iloc[0]) else 0.25

    sc_m["p_buy_30d"] = p_buy_all
    pool_size = min(int(cfg.get("candidate_pool_size", 150_000)), len(sc_m))
    top_sc = sc_m.sort_values("p_buy_30d", ascending=False).head(pool_size).reset_index(drop=True)

    print(f"2. Thuc thi Model Routing & tinh EIV(i,m,t) tren {len(top_sc):,} thue bao ung vien...")
    scored_df, eiv_mat = EVEngine(cfg).score_candidates(
        candidates_df=top_sc,
        feature_cols=feats,
        hurdle_model=hurdle,
        ctr_sto_model=ctr_sto,
        uplift_model=uplift,
        dropoff_model=dropoff,
        bandit_model=bandit,
        r_pay_empirical=r_pay_real,
    )
    print(f"   -> Phan luong Model Routing: {scored_df['routing_branch'].value_counts().to_dict()}")
    print(f"   -> Phan khuc Uplift CATE : {scored_df['uplift_segment'].value_counts().to_dict()}")

    # 3) Tach ngau nhien phan tang 12% Control Group (Slide 8)
    ctrl_ratio = float(kc.get("control_group_ratio", 0.12))
    treat_df, treat_mat, ctrl_df = _split_stratified_control_group(scored_df, eiv_mat, control_ratio=ctrl_ratio)
    print(f"   -> Tach nhom doi chung (Control Holdout {ctrl_ratio*100:.0f}%): {len(ctrl_df):,} thue bao")

    # 4) Ap dat rang buoc Phan he Tri thuc & Giai bai toan phan bo 300,000 SMS
    slots = list(kc.get("valid_slots", {}).keys()) or SLOTS
    slot_ratios = kc.get("slot_capacity_ratios")
    if cfg.get("solver_mode") == "block_milp":
        active_plan = solve_block_milp_allocation(
            treat_df, treat_mat, slots=slots, quota=quota_sms, kmax=kmax, delta=delta, slot_capacity_ratios=slot_ratios
        )
    else:
        active_plan = allocate_quota_multi_round(
            msisdn_hashes=treat_df["msisdn_hash"].values,
            base_ev=treat_df["eiv_best_vnd"].values,
            quota=quota_sms,
            kmax=kmax,
            delta=delta,
            temp_ids=treat_df["best_temp_id"].values,
            slots=treat_df["best_send_slot"].values,
            slot_capacity_ratios=slot_ratios,
            subscriber_keys=treat_df["subscriber_key"].values,
            template_codes=treat_df["best_template_code"].values,
            routing_branches=treat_df["routing_branch"].values,
        )
    active_plan["is_control_group"] = 0

    # Xuat tep CSV van hanh SMS Gateway (chi chua tap gui tin thuc te is_control_group = 0)
    csv_out = active_plan[["msisdn_hash", "temp_id", "khung_gio", "eiv", "send_round"]].rename(columns={"eiv": "ev"})
    csv_out.to_csv("out/xep_hang_trung_calibrated.csv", index=False, encoding="utf-8")

    # Luu bang diem & ke hoach day du (bao gom ca Control Group) vao DWH
    scored_dwh = scored_df.copy()
    scored_dwh["run_id"] = run_id
    scored_dwh["score_date"] = cfg["t_score"]
    write(scored_dwh[SCORE_OUTPUT_COLS], "score", mode="replace")

    ctrl_plan = pd.DataFrame({
        "subscriber_key": ctrl_df["subscriber_key"].values,
        "msisdn_hash": ctrl_df["msisdn_hash"].values,
        "routing_branch": ctrl_df["routing_branch"].values,
        "is_control_group": 1,
        "temp_id": 0,
        "template_code": "CONTROL",
        "khung_gio": "NONE",
        "eiv": 0.0,
        "send_round": 0,
    })
    full_plan_dwh = pd.concat([active_plan, ctrl_plan], ignore_index=True)
    full_plan_dwh["run_id"] = run_id
    full_plan_dwh["campaign_name"] = cfg["campaign_name"]
    full_plan_dwh["rank_order"] = np.arange(1, len(full_plan_dwh) + 1)
    write(full_plan_dwh[SEND_PLAN_OUTPUT_COLS], "plan", mode="replace")

    print(
        f"   -> Hoan tat: {len(active_plan):,} luot gui SMS (Tong EIV = {active_plan['eiv'].sum()/1e6:,.2f} trieu VND) "
        f"+ {len(ctrl_plan):,} thue bao Control Group"
    )


if __name__ == "__main__":
    main()