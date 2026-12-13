"""Buoc 2: Huan luyen va luu trong so cac nhom mo hinh vao out/artifacts/."""
import pickle
import sys
from pathlib import Path
import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.funnel_dropoff import FunnelDropoffModel
from src.models.hurdle_m1 import TwoStageHurdleModel
from src.models.ctr_sto import CTRAndSTOModel
from src.models.uplift import UpliftSuite


def _find_parquet(name: str) -> Path:
    p1 = Path("data/processed") / name
    return p1 if p1.exists() else Path(name)


def main():
    print("1. Dang doc du lieu dac trung va kho dwh.duckdb...")
    tr = pd.read_parquet(_find_parquet("dac_trung_train_2026-07-12.parquet"))
    va = pd.read_parquet(_find_parquet("dac_trung_valid_2026-08-11.parquet"))
    feats = [c for c in tr.columns if c not in ("subscriber_key", "label_buy_garena_30d")]
    feats_latest = pd.concat([va, tr], ignore_index=True).drop_duplicates("subscriber_key")

    con = duckdb.connect("out/dwh.duckdb", read_only=True)
    funnel = con.execute("SELECT * FROM fact_campaign_funnel").df()
    con.close()

    print("2. Huan luyen Nhom 1: Two-Stage Hurdle Model (M1 + Gamma Value)...")
    hurdle = TwoStageHurdleModel().fit_stage1(tr[feats], tr["label_buy_garena_30d"].values)
    paid_df = funnel[funnel["paid"] == 1].merge(feats_latest, on="subscriber_key", how="inner")
    hurdle.fit_stage2_value(paid_df[feats], paid_df["amount_vnd"].values)

    print("3. Huan luyen Nhom 2 & 3: CTR Prediction & STO...")
    sent_df = funnel[funnel["is_control_group"] == 0].merge(feats_latest, on="subscriber_key", how="inner")
    sent_df = sent_df.sort_values("sent_ts").reset_index(drop=True)
    sp = int(len(sent_df) * 0.8)
    ctr_sto = CTRAndSTOModel(feats).fit(
        sent_df.iloc[:sp], sent_df["clicked"].values[:sp],
        sent_df.iloc[sp:], sent_df["clicked"].values[sp:]
    )

    print("4. Huan luyen Nhom 4: Uplift Modeling (T-Learner & X-Learner)...")
    up_df = funnel.merge(feats_latest, on="subscriber_key", how="inner")
    sp_u = int(len(up_df) * 0.8)
    uplift = UpliftSuite().fit(
        up_df[feats].iloc[:sp_u],
        1 - up_df["is_control_group"].values[:sp_u],
        up_df["paid"].values[:sp_u],
    )

    print("5. Huan luyen Nhom 5: Funnel Drop-off Prediction...")
    clickers = sent_df[sent_df["clicked"] == 1].copy()
    clickers["dropped"] = (1 - clickers["paid"]).astype(int)
    sp_f = int(len(clickers) * 0.8)
    dropoff = FunnelDropoffModel().fit(clickers[feats].iloc[:sp_f], clickers["dropped"].values[:sp_f])

    art_dir = Path("out/artifacts")
    art_dir.mkdir(parents=True, exist_ok=True)
    with open(art_dir / "trained_models.pkl", "wb") as f:
        pickle.dump({
            "feats": feats,
            "hurdle": hurdle,
            "ctr_sto": ctr_sto,
            "uplift": uplift,
            "dropoff": dropoff,
        }, f)
    print("Da luu toan bo mo hinh tai out/artifacts/trained_models.pkl")


if __name__ == "__main__":
    main()
