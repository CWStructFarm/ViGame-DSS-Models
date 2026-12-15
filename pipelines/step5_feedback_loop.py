"""Buoc 5: Tiep nhan phan hoi thuc te (Ground Truth), cap nhat LinUCB & bao cao ve MBMS."""
from datetime import datetime, timezone
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.data_contract import VigameDataContract
from src.data.vigame_data import load_parquet_or_table, read, table_exists, write
from src.mbms.metrics import evaluate_binary_classifier
from src.mbms.registry import ModelRegistryManager
from src.models.ctr_sto import TEMPLATES


def main():
    cfg = json.loads(Path("config/campaign_params.json").read_text(encoding="utf-8"))
    run_id = datetime.now(timezone.utc).astimezone().strftime("FDBK_%Y%m%d_%H%M%S")

    if not table_exists("plan"):
        print("-> Chua co bang [fact_send_plan] trong DWH. Bo qua buoc dong bo phan hoi.")
        return

    plan_df = read("plan")
    # Uu tien doc bang fact_campaign_feedback tu ETL that; neu chua co thi lay du lieu pheu hien hanh
    if table_exists("feedback"):
        fb_df = read("feedback")
    elif table_exists("funnel"):
        fb_df = read("funnel")
    else:
        print("-> Chua co du lieu Ground Truth de doi soat.")
        return

    with open("out/artifacts/trained_models.pkl", "rb") as f:
        bundle = pickle.load(f)

    feats = bundle["feats"]
    bandit = bundle["bandit"]
    hurdle = bundle["hurdle"]

    sc_raw = load_parquet_or_table(f"dac_trung_score_{cfg['t_score']}.parquet")
    sc, _ = VigameDataContract.align_subscriber_features(sc_raw, expected_feats=feats)

    # Gop ke hoach gui (Treatment + Control Holdout) voi ket qua Ground Truth
    sub_outcomes = (
        fb_df.groupby("subscriber_key", as_index=False)
        .agg(real_clicked=("clicked", "max"), real_paid=("paid", "max"), real_amount=("amount_vnd", "sum"))
    )
    merged = (
        plan_df[["subscriber_key", "routing_branch", "is_control_group", "template_code"]]
        .drop_duplicates("subscriber_key")
        .merge(sub_outcomes, on="subscriber_key", how="inner")
        .merge(sc[["subscriber_key"] + feats], on="subscriber_key", how="inner")
    )

    if len(merged) == 0:
        print("-> Chua co ban ghi khop giua [fact_send_plan] va Ground Truth.")
        return

    # 1. Tinh tac dong gia tang thuc te (Treatment vs 12% Control Holdout)
    treat = merged[merged["is_control_group"] == 0]
    ctrl = merged[merged["is_control_group"] == 1]
    conv_treat = float(treat["real_paid"].mean()) if len(treat) else 0.0
    conv_ctrl = float(ctrl["real_paid"].mean()) if len(ctrl) else 0.0
    realized_uplift = conv_treat - conv_ctrl

    # 2. Cap nhat truc tuyen ma tran LinUCB tu phan hoi thuc te
    templates = cfg.get("templates", TEMPLATES)
    arm_codes = pd.Categorical(treat["template_code"], categories=templates).codes
    valid_arms = arm_codes >= 0
    if np.any(valid_arms):
        bandit.fit_offline_logs(
            treat.loc[valid_arms, feats].values,
            arm_codes[valid_arms],
            treat.loc[valid_arms, "real_clicked"].values.astype(float),
        )
        bundle["bandit"] = bandit
        bundle["last_feedback_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        with open("out/artifacts/trained_models.pkl", "wb") as f:
            pickle.dump(bundle, f)

    # 3. Chuyen tin hieu hieu nang thuc te ve MBMS Registry
    reg = ModelRegistryManager("config/model_registry.json")
    auc_drop_limit = float(cfg.get("mbms_lifecycle", {}).get("auc_drop_retrain", 0.03))
    realized_metrics = {
        "realized_treat_conv": conv_treat,
        "realized_ctrl_conv": conv_ctrl,
        "realized_incremental_uplift": realized_uplift,
    }

    if merged["real_paid"].nunique() > 1:
        p_pred = hurdle.predict_propensity(merged[feats], calibrated=True)
        cls_real = evaluate_binary_classifier(merged["real_paid"].values, p_pred)
        realized_metrics["realized_auc_roc"] = cls_real["auc_roc"]

        base_auc = reg.get_model_entry("M1_HURDLE").get("baseline_metrics", {}).get("auc_roc")
        if base_auc is not None and (base_auc - cls_real["auc_roc"]) >= auc_drop_limit:
            reg.get_model_entry("M1_HURDLE")["status"] = "RETRAIN_REQUIRED"
            reg.get_model_entry("M1_HURDLE")["drift_status"] = "CONCEPT_DRIFT_GROUND_TRUTH"

    reg.update_model_metrics("M3_UPLIFT", realized_metrics)
    reg.save("reports/mbms_audit.json")
    write(reg.to_log_dataframe(run_id), "model_log", mode="append")

    print("=" * 78)
    print(f"  DONG BO PHAN HOI GROUND TRUTH -> MBMS (Run: {run_id})")
    print(f"  Ty le chuyen doi Nhom gui SMS : {conv_treat*100:.3f}% (n={len(treat):,})")
    print(f"  Ty le chuyen doi Control Group: {conv_ctrl*100:.3f}% (n={len(ctrl):,})")
    print(f"  Uplift gia tang thuc te       : {realized_uplift*100:+.3f}%")
    print("=" * 78)


if __name__ == "__main__":
    main()