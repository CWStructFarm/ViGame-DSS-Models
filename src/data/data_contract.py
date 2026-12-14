"""Hop dong luoc do du lieu (Data & Feature Contract) cho phan he mo hinh Vigame DSS."""
from dataclasses import dataclass
from typing import Iterable
import numpy as np
import pandas as pd

# Cac cot dinh danh va nhan muc tieu khong dua vao vector dac trung X
NON_FEATURE_COLS = frozenset({
    "subscriber_key",
    "msisdn_hash",
    "snapshot_date",
    "label_buy_garena_30d",
    "label_amount_garena_30d",
    "campaign_key",
    "temp_id",
    "template_code",
    "send_slot",
    "sent_ts",
    "date_key",
    "is_control_group",
    "clicked",
    "qr_displayed",
    "paid",
    "amount_vnd",
})

# Cac cot hanh vi cot loi phai co (hoac tu dong dien 0 neu ETL thieu)
CORE_BEHAVIORAL_COLS = [
    "ever_garena",
    "g_n_90d",
    "g_amt_90d",
    "g_evening_share",
    "has_888",
    "ff_diamond_n",
    "fc_mobile_n",
]

FUNNEL_REQUIRED_COLS = [
    "subscriber_key",
    "template_code",
    "send_slot",
    "sent_ts",
    "is_control_group",
    "clicked",
    "paid",
    "amount_vnd",
]

SCORE_OUTPUT_COLS = [
    "run_id",
    "score_date",
    "subscriber_key",
    "msisdn_hash",
    "p_buy_30d",
    "v_expected_vnd",
    "p_ctr_best",
    "r_pay_est",
    "uplift_cate",
    "uplift_segment",
    "best_template_code",
    "best_temp_id",
    "best_send_slot",
    "ev_best_vnd",
]

SEND_PLAN_OUTPUT_COLS = [
    "run_id",
    "campaign_name",
    "rank_order",
    "subscriber_key",
    "msisdn_hash",
    "temp_id",
    "template_code",
    "khung_gio",
    "send_round",
    "ev",
]


@dataclass
class SchemaValidationReport:
    """Ket qua kiem tra tinh hop le cua bang du lieu theo hop dong."""
    entity_name: str
    row_count: int
    missing_required: list[str]
    auto_filled_cols: list[str]
    is_valid: bool


class VigameDataContract:
    """Chuan hoa va kiem tra luoc do giua tang ETL/DWH va tang Mo hinh."""

    @staticmethod
    def infer_feature_columns(df: pd.DataFrame) -> list[str]:
        """Tu dong trich xuat danh sach cot dac trung so tu bang snapshot thue bao."""
        feats = []
        for col in df.columns:
            if col in NON_FEATURE_COLS:
                continue
            if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                feats.append(col)
        return feats

    @classmethod
    def align_subscriber_features(
        cls,
        df: pd.DataFrame,
        expected_feats: Iterable[str] | None = None,
    ) -> tuple[pd.DataFrame, SchemaValidationReport]:
        """Chuan hoa bang dac trung thue bao, tu dong bo sung cot thieu de tranh vo pipeline."""
        out = df.copy()
        missing_req = [c for c in ["subscriber_key"] if c not in out.columns]
        auto_filled = []

        # Dam bao cac cot hanh vi cot loi luon ton tai
        for col in CORE_BEHAVIORAL_COLS:
            if col not in out.columns:
                out[col] = 0.0
                auto_filled.append(col)

        # Neu da co danh sach dac trung tu luc huan luyen, khoa chat thu tu va ten cot
        if expected_feats is not None:
            for col in expected_feats:
                if col not in out.columns:
                    out[col] = 0.0
                    auto_filled.append(col)

        # Ep kieu an toan cho cac cot so
        target_cols = list(expected_feats) if expected_feats is not None else cls.infer_feature_columns(out)
        for col in target_cols:
            if pd.api.types.is_bool_dtype(out[col]):
                out[col] = out[col].astype(np.float32)
            else:
                out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)

        report = SchemaValidationReport(
            entity_name="subscriber_features",
            row_count=len(out),
            missing_required=missing_req,
            auto_filled_cols=auto_filled,
            is_valid=len(missing_req) == 0,
        )
        return out, report

    @staticmethod
    def validate_funnel_events(df: pd.DataFrame) -> tuple[pd.DataFrame, SchemaValidationReport]:
        """Kiem tra va chuan hoa bang log su kien pheu chien dich."""
        out = df.copy()
        missing_req = [c for c in FUNNEL_REQUIRED_COLS if c not in out.columns]
        auto_filled = []

        if "qr_displayed" not in out.columns and "paid" in out.columns:
            out["qr_displayed"] = out["paid"]
            auto_filled.append("qr_displayed")

        if not missing_req:
            out["sent_ts"] = pd.to_datetime(out["sent_ts"])
            for col in ["is_control_group", "clicked", "paid"]:
                out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(np.int8)
            out["amount_vnd"] = pd.to_numeric(out["amount_vnd"], errors="coerce").fillna(0.0).astype(float)
            out["template_code"] = out["template_code"].astype(str).str.strip()
            out["send_slot"] = out["send_slot"].astype(str).str.strip()

        report = SchemaValidationReport(
            entity_name="fact_campaign_funnel",
            row_count=len(out),
            missing_required=missing_req,
            auto_filled_cols=auto_filled,
            is_valid=len(missing_req) == 0,
        )
        return out, report