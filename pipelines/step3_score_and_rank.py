"""Buoc 3: Cham diem tap score, tinh EV va xuat bang xep hang gui Trong."""
import json
import pickle
import sys
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.optimization.ev_engine import apply_denomination_rules, compute_ev_calibrated, compute_ev_m1_fallback
from src.optimization.quota_solver import allocate_quota_multi_round


def _find_parquet(name: str) -> Path:
    p1 = Path("data/processed") / name
    return p1 if p1.exists() else Path(name)


def main():
    cfg = json.load(open("config/campaign_params.json", encoding="utf-8"))
    with open("out/artifacts/trained_models.pkl", "rb") as f:
        bundle = pickle.load(f)

    feats = bundle["feats"]
    hurdle = bundle["hurdle"]
    ctr_sto = bundle["ctr_sto"]

    tr = pd.read_parquet(_find_parquet("dac_trung_train_2026-07-12.parquet"))
    va = pd.read_parquet(_find_parquet("dac_trung_valid_2026-08-11.parquet"))
    sc = pd.read_parquet(_find_parquet("dac_trung_score_2026-09-10.parquet"))
    map_tb = pd.read_parquet(_find_parquet("ma_thue_bao.parquet"))

    # Huan luyen lai M1 tren train + valid truoc khi cham diem tap score
    hurdle.refit_stage1_full(
        pd.concat([tr[feats], va[feats]], ignore_index=True),
        np.concatenate([tr["label_buy_garena_30d"].values, va["label_buy_garena_30d"].values]),
        va[feats],
        va["label_buy_garena_30d"].values,
    )

    sc_m = sc.merge(map_tb, on="subscriber_key", how="inner")
    p_buy = hurdle.predict_propensity(sc_m[feats], calibrated=True)
    denom_vnd = apply_denomination_rules(sc_m)

    # 1) Xuat ban du phong M1 (xep_hang_trung.csv - de trong temp_id, khung_gio)
    fb = cfg["m1_fallback_params"]
    ev_m1 = compute_ev_m1_fallback(p_buy, denom_vnd, theta=fb["theta"], eps=fb["eps"], mult=fb["mult"])
    rank_m1 = allocate_quota_multi_round(
        sc_m["msisdn_hash"].values, ev_m1,
        quota=cfg["quota_sms"], kmax=cfg["max_rounds_per_sub"], delta=cfg["decay_delta"]
    )
    rank_m1.to_csv("out/xep_hang_trung.csv", index=False, encoding="utf-8")
    print(f"Da xuat ban du phong M1: out/xep_hang_trung.csv ({len(rank_m1):,} luot gui)")

    # 2) Xuat ban lien ket M1 + CTR + r_pay thuc nghiem (xep_hang_trung_calibrated.csv)
    con = duckdb.connect("out/dwh.duckdb", read_only=True)
    r_pay_real = float(con.execute(
        "SELECT AVG(paid) FROM fact_campaign_funnel WHERE is_control_group = 0 AND clicked = 1"
    ).fetchone()[0])
    con.close()

    sc_m["p_buy_30d"] = p_buy
    sc_m["denom_vnd"] = denom_vnd
    top_sc = sc_m.sort_values("p_buy_30d", ascending=False).head(125_000).reset_index(drop=True)

    best_slot = np.where(top_sc["g_evening_share"].fillna(0) >= 0.4, "S5", "S3")
    best_temp = np.where(
        top_sc["ever_garena"] == 0, "T09",
        np.where(top_sc["fc_mobile_n"].fillna(0) > 0, "T06", "T02")
    )
    cand = top_sc[feats].copy()
    cand["template_code"] = best_temp
    cand["send_slot"] = best_slot
    p_click = ctr_sto.predict_ctr(cand)

    ev_cal = compute_ev_calibrated(p_click, r_pay_real, top_sc["denom_vnd"].values)
    rank_cal = allocate_quota_multi_round(
        top_sc["msisdn_hash"].values, ev_cal,
        quota=cfg["quota_sms"], kmax=cfg["max_rounds_per_sub"], delta=cfg["decay_delta"],
        temp_ids=best_temp, slots=best_slot
    )
    rank_cal.to_csv("out/xep_hang_trung_calibrated.csv", index=False, encoding="utf-8")
    print(f"Da xuat ban hieu chuan CTR: out/xep_hang_trung_calibrated.csv | Doanh thu ky vong = {rank_cal['ev'].sum()/1e6:,.2f} trieu VND")


if __name__ == "__main__":
    main()
