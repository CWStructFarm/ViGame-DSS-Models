"""Khoi tao kho du lieu DuckDB va sinh du lieu pheu chien dich theo quy luat nhan qua."""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd


class SyntheticDWHBuilder:
    """Xay dung cac bang Staging, Dimension va Fact pheu neo tren tap thue bao that."""

    def __init__(self, processed_dir: str = "data/processed", db_path: str = "out/dwh.duckdb", seed: int = 42):
        self.processed_dir = Path(processed_dir)
        self.db_path = Path(db_path)
        self.rng = np.random.default_rng(seed)

    def _resolve_file(self, filename: str) -> Path:
        # Ho tro tim tep o data/processed/ hoac thu muc goc neu nguoi dung chua di chuyen tep
        p1 = self.processed_dir / filename
        p2 = Path(filename)
        if p1.exists():
            return p1
        if p2.exists():
            return p2
        raise FileNotFoundError(f"Khong tim thay tep {filename} tai {p1} hoac thu muc hien tai.")

    def build(self, n_samples: int = 500_000, control_ratio: float = 0.12) -> dict:
        """Sinh du lieu pheu va nap vao DuckDB."""
        map_tb = pd.read_parquet(self._resolve_file("ma_thue_bao.parquet"))
        tr = pd.read_parquet(self._resolve_file("dac_trung_train_2026-07-12.parquet"))
        va = pd.read_parquet(self._resolve_file("dac_trung_valid_2026-08-11.parquet"))
        sc = pd.read_parquet(self._resolve_file("dac_trung_score_2026-09-10.parquet"))

        # Lay anh chup dac trung moi nhat cho tung thue bao
        profile = (
            pd.concat([va, tr, sc], ignore_index=True)
            .drop_duplicates(subset=["subscriber_key"], keep="first")
            .merge(map_tb, on="subscriber_key", how="inner")
        )

        # Tao danh muc 9 mau tin T01-T09 gan voi TEMP_ID <= 1284
        templates = [
            ("T01", "Free Fire", "Level Up"),
            ("T02", "Free Fire", "Kim cuong"),
            ("T03", "Free Fire", "The thanh vien"),
            ("T04", "Free Fire", "Airdrop"),
            ("T05", "Free Fire", "Chung"),
            ("T06", "FC Mobile", "Chung"),
            ("T07", "Delta Force", "Chung"),
            ("T08", "FC Online", "Chung"),
            ("T09", "NewUser", "Khach moi"),
        ]
        camp_rows = []
        for idx, temp_id in enumerate(range(1201, 1285)):
            t_code, game, item = templates[idx % len(templates)]
            camp_rows.append({
                "campaign_key": idx + 1,
                "temp_id": temp_id,
                "sms_code": f"VIGAME_{temp_id}",
                "camp_code": f"CAMP_2026_{temp_id}",
                "template_code": t_code,
                "target_game": game,
                "target_item": item,
            })
        dim_campaign = pd.DataFrame(camp_rows)

        dim_time_slot = pd.DataFrame([
            {"time_key": 800, "send_slot": "S1", "time_range": "08:00-09:59", "start_hour": 8},
            {"time_key": 1000, "send_slot": "S2", "time_range": "10:00-11:29", "start_hour": 10},
            {"time_key": 1330, "send_slot": "S3", "time_range": "13:30-16:59", "start_hour": 14},
            {"time_key": 1700, "send_slot": "S4", "time_range": "17:00-19:29", "start_hour": 18},
            {"time_key": 1930, "send_slot": "S5", "time_range": "19:30-21:29", "start_hour": 20},
        ])

        subs = profile.iloc[self.rng.integers(0, len(profile), size=n_samples)].reset_index(drop=True)
        camps = dim_campaign.iloc[self.rng.integers(0, len(dim_campaign), size=n_samples)].reset_index(drop=True)
        slots = dim_time_slot.iloc[self.rng.integers(0, len(dim_time_slot), size=n_samples)].reset_index(drop=True)

        is_control = (self.rng.random(n_samples) < control_ratio).astype(np.int8)
        base_dates = pd.to_datetime("2026-07-15") + pd.to_timedelta(self.rng.integers(0, 65, size=n_samples), unit="D")
        sent_ts = (
            base_dates
            + pd.to_timedelta(slots["start_hour"].values, unit="h")
            + pd.to_timedelta(self.rng.integers(0, 55, size=n_samples), unit="m")
        )

        # Sinh hanh vi click theo quy luat nhan qua tu dac trung hanh vi
        ever_g = subs["ever_garena"].fillna(0).values
        g_n_90d = subs["g_n_90d"].fillna(0).values
        g_amt_90d = subs["g_amt_90d"].fillna(0).values
        even_share = subs["g_evening_share"].fillna(0.3).values
        has_888 = subs["has_888"].fillna(0).values

        match_new = ((ever_g == 0) & (camps["template_code"].values == "T09")).astype(float)
        match_ff = ((subs["ff_diamond_n"].fillna(0).values > 0) & (camps["template_code"].values == "T02")).astype(float)
        match_fcm = ((subs["fc_mobile_n"].fillna(0).values > 0) & (camps["template_code"].values == "T06")).astype(float)
        match_slot = ((slots["send_slot"].isin(["S4", "S5"]).values) & (even_share > 0.4)).astype(float)

        logit_click = (
            -5.45
            + 0.85 * ever_g
            + 0.35 * np.log1p(g_n_90d)
            + 0.25 * has_888
            + 0.75 * match_new
            + 0.80 * match_ff
            + 0.85 * match_fcm
            + 0.55 * match_slot
            + self.rng.normal(0, 0.25, size=n_samples)
        )
        p_click_true = 1.0 / (1.0 + np.exp(-logit_click))
        clicked = np.where(is_control == 0, (self.rng.random(n_samples) < p_click_true).astype(np.int8), 0)

        p_qr = np.clip(0.45 + 0.15 * ever_g + 0.05 * match_ff, 0.1, 0.9)
        qr_displayed = np.where(clicked == 1, (self.rng.random(n_samples) < p_qr).astype(np.int8), 0)

        p_pay = np.clip(0.38 + 0.18 * ever_g + 0.05 * np.log1p(g_n_90d), 0.1, 0.85)
        paid_sms = np.where(qr_displayed == 1, (self.rng.random(n_samples) < p_pay).astype(np.int8), 0)

        # Chuyen doi tu nhien cho nhom doi chung (phuc vu Uplift Modeling)
        p_organic = np.clip(0.0008 + 0.004 * ever_g + 0.0015 * np.log1p(g_n_90d), 0.0, 0.05)
        paid_organic = (self.rng.random(n_samples) < p_organic).astype(np.int8)
        paid_total = np.maximum(paid_sms, paid_organic)

        denoms = np.array([10_000, 20_000, 50_000, 100_000, 200_000, 500_000])
        tier = np.clip(np.digitize(g_amt_90d / 3.0, [11_100, 22_200, 55_600, 111_100, 222_200]), 0, 5)
        amount_vnd = np.where(paid_total == 1, denoms[tier], 0.0)

        sent_mask = is_control == 0
        stg_mt_queue = pd.DataFrame({
            "ID": np.arange(1, sent_mask.sum() + 1),
            "MSISDN": subs.loc[sent_mask, "msisdn_hash"].values,
            "SMS_CODE": camps.loc[sent_mask, "sms_code"].values,
            "CREATE_TIME": sent_ts[sent_mask] + pd.Timedelta(hours=7),
        })

        fact_sms_sent = pd.DataFrame({
            "sms_id": np.arange(1, sent_mask.sum() + 1),
            "subscriber_key": subs.loc[sent_mask, "subscriber_key"].values,
            "campaign_key": camps.loc[sent_mask, "campaign_key"].values,
            "temp_id": camps.loc[sent_mask, "temp_id"].values,
            "template_code": camps.loc[sent_mask, "template_code"].values,
            "send_slot": slots.loc[sent_mask, "send_slot"].values,
            "date_key": sent_ts[sent_mask].strftime("%Y%m%d").astype(int),
            "sent_ts": sent_ts[sent_mask],
        })

        fact_campaign_funnel = pd.DataFrame({
            "subscriber_key": subs["subscriber_key"].values,
            "msisdn_hash": subs["msisdn_hash"].values,
            "campaign_key": camps["campaign_key"].values,
            "temp_id": camps["temp_id"].values,
            "template_code": camps["template_code"].values,
            "send_slot": slots["send_slot"].values,
            "sent_ts": sent_ts,
            "is_control_group": is_control,
            "clicked": clicked,
            "qr_displayed": qr_displayed,
            "paid": paid_total,
            "amount_vnd": amount_vnd,
        })

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("CREATE OR REPLACE TABLE dim_subscriber AS SELECT * FROM map_tb")
            con.execute("CREATE OR REPLACE TABLE dim_campaign AS SELECT * FROM dim_campaign")
            con.execute("CREATE OR REPLACE TABLE dim_time_slot AS SELECT * FROM dim_time_slot")
            con.execute("CREATE OR REPLACE TABLE stg_cic_temp_bak AS SELECT * FROM dim_campaign")
            con.execute("CREATE OR REPLACE TABLE stg_mt_queue AS SELECT * FROM stg_mt_queue")
            con.execute("CREATE OR REPLACE TABLE fact_sms_sent AS SELECT * FROM fact_sms_sent")
            con.execute("CREATE OR REPLACE TABLE fact_campaign_funnel AS SELECT * FROM fact_campaign_funnel")

        sent_only = fact_campaign_funnel[fact_campaign_funnel["is_control_group"] == 0]
        ctr_rate = float(sent_only["clicked"].mean())
        r_pay = float(sent_only.loc[sent_only["clicked"] == 1, "paid"].mean())
        return {
            "total_rows": n_samples,
            "sent_sms": int(len(sent_only)),
            "ctr_rate": ctr_rate,
            "r_pay": r_pay,
        }
