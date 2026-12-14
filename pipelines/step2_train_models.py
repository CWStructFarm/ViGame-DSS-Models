"""Buoc 2: Huan luyen dong bo 5 nhom mo hinh, luu trong so va cap nhat MBMS Registry."""
from datetime import datetime, timezone
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.data_contract import VigameDataContract
from src.data.vigame_data import load_parquet_or_table, read, write
from src.mbms.registry import ModelRegistryManager
from src.models.bandits import ContextualBanditSimulator
from src.models.ctr_sto import CTRAndSTOModel, TEMPLATES
from src.models.funnel_dropoff import FunnelDropoffModel
from src.models.hurdle_m1 import TwoStageHurdleModel
from src.models.uplift import UpliftSuite


def main():
    cfg = json.loads(Path("config/campaign_params.json").read_text(encoding="utf-8"))
    run_id = datetime.now(timezone.utc).astimezone().strftime("TRAIN_%Y%m%d_%H%M%S")

    print(f"1. Nap va chuan hoa du lieu theo Data Contract (Run ID: {run_id})...")
    tr_raw = load_parquet_or_table(f"dac_trung_train_{cfg['t_train']}.parquet")
    va_raw = load_parquet_or_table(f"dac_trung_valid_{cfg['t_valid']}.parquet")

    feats = VigameDataContract.infer_feature_columns(tr_raw)
    tr, rep_tr = VigameDataContract.align_subscriber_features(tr_raw, expected_feats=feats)
    va, rep_va = VigameDataContract.align_subscriber_features(va_raw, expected_feats=feats)
    if not rep_tr.is_valid or not rep_va.is_valid:
        raise ValueError(f"Du lieu thieu cot bat buoc: train={rep_tr.missing_required}, valid={rep_va.missing_required}")

    feats_latest = pd.concat([va, tr], ignore_index=True).drop_duplicates("subscriber_key")
    funnel_raw = read("funnel")
    funnel, rep_fn = VigameDataContract.validate_funnel_events(funnel_raw)
    if not rep_fn.is_valid:
        raise ValueError(f"Bang fact_campaign_funnel thieu cot bat buoc: {rep_fn.missing_required}")

    print(f"   -> So dac trung chuan hoa: {len(feats)} | Ban ghi pheu DWH: {len(funnel):,}")

    print("2. Huan luyen Nhom 1: Two-Stage Hurdle Model (M1 OOF Calibrated + Gamma Value)...")
    hurdle = TwoStageHurdleModel(calibration_method="isotonic", stage2_backend="gamma_glm")
    hurdle.fit_stage1(tr[feats], tr["label_buy_garena_30d"].values, use_oof_calibration=True)
    paid_df = funnel[funnel["paid"] == 1].merge(feats_latest, on="subscriber_key", how="inner")
    hurdle.fit_stage2_value(paid_df[feats], paid_df["amount_vnd"].values)

    print("3. Huan luyen Nhom 2 & 3: CTR Prediction (Calibrated) & Fourier STO...")
    sent_df = funnel[funnel["is_control_group"] == 0].merge(feats_latest, on="subscriber_key", how="inner")
    sent_df = sent_df.sort_values("sent_ts").reset_index(drop=True)
    sp = int(len(sent_df) * 0.8)
    ctr_sto = CTRAndSTOModel(feats, calibration_method="isotonic").fit(
        sent_df.iloc[:sp],
        sent_df["clicked"].values[:sp],
        sent_df.iloc[sp:],
        sent_df["clicked"].values[sp:],
    )

    print("4. Huan luyen Nhom 4: Causal Uplift Suite (T-Learner, X-Learner, DR-Learner)...")
    up_df = funnel.merge(feats_latest, on="subscriber_key", how="inner")
    sp_u = int(len(up_df) * 0.8)
    uplift = UpliftSuite().fit(
        up_df[feats].iloc[:sp_u],
        1 - up_df["is_control_group"].values[:sp_u],
        up_df["paid"].values[:sp_u],
    )

    print("5. Huan luyen Nhom 5: Funnel Drop-off Prediction (OOF Calibrated)...")
    clickers = sent_df[sent_df["clicked"] == 1].copy()
    clickers["dropped"] = (1 - clickers["paid"]).astype(int)
    sp_f = int(len(clickers) * 0.8)
    dropoff = FunnelDropoffModel(calibration_method="isotonic").fit(
        clickers[feats].iloc[:sp_f],
        clickers["dropped"].values[:sp_f],
    )

    print("6. Cap nhat ma tran ngu canh Nhom 6: Contextual Multi-Armed Bandits (LinUCB)...")
    templates = cfg.get("templates", TEMPLATES)
    bd_cfg = cfg.get("bandit_policy", {})
    bandit = ContextualBanditSimulator(
        n_arms=len(templates),
        alpha_ucb=float(bd_cfg.get("alpha_ucb", 0.15)),
        v_ts=float(bd_cfg.get("v_ts", 0.05)),
    )
    arm_codes = pd.Categorical(sent_df["template_code"], categories=templates).codes
    valid_arms = arm_codes >= 0
    bandit.fit_offline_logs(
        sent_df.loc[valid_arms, feats].values,
        arm_codes[valid_arms],
        sent_df.loc[valid_arms, "clicked"].values.astype(float),
    )

    # Luu trong so mo hinh va metadata phien ban
    art_dir = Path("out/artifacts")
    art_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "run_id": run_id,
        "trained_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "campaign_version": cfg.get("version", "2.0.0"),
        "feats": feats,
        "hurdle": hurdle,
        "ctr_sto": ctr_sto,
        "uplift": uplift,
        "dropoff": dropoff,
        "bandit": bandit,
    }
    with open(art_dir / "trained_models.pkl", "wb") as f:
        pickle.dump(bundle, f)

    # Xuat top dac trung quan trong & cap nhat trang thai MBMS Registry
    Path("reports").mkdir(parents=True, exist_ok=True)
    fi_df = hurdle.get_feature_importance(top_k=20)
    fi_df.to_csv("reports/feature_importance.csv", index=False, encoding="utf-8")

    reg = ModelRegistryManager("config/model_registry.json")
    for mid in ["M1_HURDLE", "M2_CTR_STO", "M3_UPLIFT", "M4_DROPOFF", "M5_CMAB", "M6_MILP"]:
        entry = reg.get_model_entry(mid)
        entry["status"] = "TRAINED_PENDING_AUDIT"
    reg.save("reports/mbms_audit.json")
    write(reg.to_log_dataframe(run_id), "model_log", mode="append")

    print(f"-> Da dong goi toan bo 5 nhom mo hinh tai out/artifacts/trained_models.pkl (Run: {run_id})")


if __name__ == "__main__":
    main()