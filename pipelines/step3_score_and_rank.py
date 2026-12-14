"""Buoc 3: Cham diem tap score bang EVEngine hop nhat, toi uu phan bo va luu DWH + CSV."""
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
from src.optimization.ev_engine import EVEngine, apply_denomination_rules, compute_ev_m1_fallback
from src.optimization.quota_solver import allocate_quota_multi_round


def main():
    cfg = json.loads(Path("config/campaign_params.json").read_text(encoding="utf-8"))
    run_id = datetime.now(timezone.utc).astimezone().strftime("SCORE_%Y%m%d_%H%M%S")

    with open("out/artifacts/trained_models.pkl", "rb") as f:
        bundle = pickle.load(f)

    feats = bundle["feats"]
    hurdle = bundle["hurdle"]
    ctr_sto = bundle["ctr_sto"]
    uplift = bundle.get("uplift")
    dropoff = bundle.get("dropoff")
    bandit = bundle.get("bandit")

    print(f"1. Nap du lieu & huan luyen lai M1 tren Train + Valid (Run ID: {run_id})...")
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

    # 1) Phuong an du phong M1 (xep_hang_trung.csv - giu nguyen cau truc tuong thich nguoc)
    fb = cfg["m1_fallback_params"]
    ev_m1 = compute_ev_m1_fallback(p_buy_all, denom_all, theta=fb["theta"], eps=fb["eps"], mult=fb["mult"])
    rank_m1 = allocate_quota_multi_round(
        sc_m["msisdn_hash"].values,
        ev_m1,
        quota=int(cfg["quota_sms"]),
        kmax=int(cfg["max_rounds_per_sub"]),
        delta=float(cfg["decay_delta"]),
    )
    Path("out").mkdir(parents=True, exist_ok=True)
    rank_m1.to_csv("out/xep_hang_trung.csv", index=False, encoding="utf-8")
    print(f"   -> Ban du phong M1: out/xep_hang_trung.csv ({len(rank_m1):,} luot gui)")

    # 2) Phuong an hop nhat 5 nhom mo hinh qua EVEngine
    r_pay_df = query(
        "SELECT AVG(paid) AS r_pay FROM {funnel} WHERE is_control_group = 0 AND clicked = 1"
    )
    r_pay_real = float(r_pay_df["r_pay"].iloc[0]) if len(r_pay_df) and pd.notna(r_pay_df["r_pay"].iloc[0]) else 0.25

    sc_m["p_buy_30d"] = p_buy_all
    pool_size = min(int(cfg.get("candidate_pool_size", 150_000)), len(sc_m))
    top_sc = sc_m.sort_values("p_buy_30d", ascending=False).head(pool_size).reset_index(drop=True)

    print(f"2. Cham diem EVEngine hop nhat tren {len(top_sc):,} thue bao ung vien...")
    engine = EVEngine(cfg)
    scored_df, _ = engine.score_candidates(
        candidates_df=top_sc,
        feature_cols=feats,
        hurdle_model=hurdle,
        ctr_sto_model=ctr_sto,
        uplift_model=uplift,
        dropoff_model=dropoff,
        bandit_model=bandit,
        r_pay_empirical=r_pay_real,
    )

    # Thong ke phan khuc Uplift
    seg_counts = scored_df["uplift_segment"].value_counts().to_dict()
    print(f"   -> Phan khuc CATE: {seg_counts}")

    # Toi uu phan bo quota 300,000 SMS co rang buoc tran cong suat khung gio
    rank_cal = allocate_quota_multi_round(
        msisdn_hashes=scored_df["msisdn_hash"].values,
        base_ev=scored_df["ev_best_vnd"].values,
        quota=int(cfg["quota_sms"]),
        kmax=int(cfg["max_rounds_per_sub"]),
        delta=float(cfg["decay_delta"]),
        temp_ids=scored_df["best_temp_id"].values,
        slots=scored_df["best_send_slot"].values,
        slot_capacity_ratios=cfg.get("slot_capacity_ratios"),
        subscriber_keys=scored_df["subscriber_key"].values,
        template_codes=scored_df["best_template_code"].values,
    )

    # Xuat tep CSV phuc vu van hanh gui tin
    csv_cols = ["msisdn_hash", "temp_id", "khung_gio", "ev", "send_round"]
    rank_cal[csv_cols].to_csv("out/xep_hang_trung_calibrated.csv", index=False, encoding="utf-8")

    # Luu bang diem chi tiet & ke hoach gui vao DWH (fact_propensity_score & fact_send_plan)
    scored_dwh = scored_df.copy()
    scored_dwh["run_id"] = run_id
    scored_dwh["score_date"] = cfg["t_score"]
    write(scored_dwh[SCORE_OUTPUT_COLS], "score", mode="replace")

    plan_dwh = rank_cal.copy()
    plan_dwh["run_id"] = run_id
    plan_dwh["campaign_name"] = cfg["campaign_name"]
    plan_dwh["rank_order"] = np.arange(1, len(plan_dwh) + 1)
    write(plan_dwh[SEND_PLAN_OUTPUT_COLS], "plan", mode="replace")

    print(
        f"   -> Ban hop nhat: out/xep_hang_trung_calibrated.csv ({len(rank_cal):,} luot) | "
        f"Tong EV = {rank_cal['ev'].sum()/1e6:,.2f} trieu VND"
    )
    print("   -> Da ghi dong bo vao kho DWH: bang [fact_propensity_score] va [fact_send_plan]")


if __name__ == "__main__":
    main()