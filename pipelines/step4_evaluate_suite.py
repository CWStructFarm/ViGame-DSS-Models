"""Buoc 4: Kiem dinh chi so Bang 9.1, giam sat troi dat MBMS, cap nhat Registry & ve bieu do."""
from datetime import datetime, timezone
import json
import pickle
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.data_contract import VigameDataContract
from src.data.vigame_data import load_parquet_or_table, read, write
from src.mbms.calibration import ProbabilityCalibrator
from src.mbms.drift_monitor import compute_drift_metrics, evaluate_model_health, monitor_feature_drift
from src.mbms.metrics import (
    evaluate_binary_classifier,
    evaluate_positive_regression,
    evaluate_uplift,
)
from src.mbms.registry import ModelRegistryManager
from src.models.bandits import ContextualBanditSimulator
from src.models.ctr_sto import SLOTS, TEMPLATES
from src.optimization.ev_engine import EVEngine
from src.optimization.quota_solver import benchmark_milp_vs_greedy


def _export_visual_dashboard(
    y_va: np.ndarray,
    p_m1: np.ndarray,
    uplift_dr: np.ndarray,
    w_u: np.ndarray,
    y_u: np.ndarray,
    milp_m: dict,
    health: dict,
):
    """Xuat bieu do tong hop 4 o (Gain, Calibration, Uplift Qini, MILP vs Greedy)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
    fig.suptitle(
        f"Vigame SMS DSS - Kiem dinh Mo hinh & MBMS ({health['overall_status']})",
        fontsize=14,
        fontweight="bold",
    )

    # 1. Cumulative Gain Curve (M1 Propensity)
    ax1 = axes[0, 0]
    order = np.argsort(-p_m1)
    y_sorted = y_va[order]
    pct_pop = np.linspace(0, 100, len(y_sorted))
    cum_gain = np.cumsum(y_sorted) / max(y_sorted.sum(), 1) * 100.0
    idx_sub = np.linspace(0, len(y_sorted) - 1, 200, dtype=int)
    ax1.plot(pct_pop[idx_sub], cum_gain[idx_sub], color="#1f77b4", lw=2.2, label="M1 LightGBM (OOF Calibrated)")
    ax1.plot([0, 100], [0, 100], "--", color="gray", lw=1.2, label="Ngau nhien (Baseline)")
    ax1.set_title("1. Duong cong Cumulative Gain (M1)")
    ax1.set_xlabel("% Tap thue bao muc tieu")
    ax1.set_ylabel("% Nguoi mua Garena bat duoc")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    # 2. Calibration Curve (10 Deciles)
    ax2 = axes[0, 1]
    agg = ProbabilityCalibrator.reliability_table(p_m1, y_va, n_bins=10)
    ax2.plot(agg["p_mean"], agg["y_mean"], "o-", color="#2ca02c", lw=2, label="Thuc nghiem (Isotonic)")
    max_v = max(agg["p_mean"].max(), agg["y_mean"].max()) * 1.05
    ax2.plot([0, max_v], [0, max_v], "--", color="gray", lw=1.2, label="Hieu chuan ly tuong")
    ax2.set_title(f"2. Do tin cay xac suat M1 (Score PSI = {health['score_psi']:.4f})")
    ax2.set_xlabel("Xac suat du bao trung binh")
    ax2.set_ylabel("Ty le mua thuc te")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    # 3. Incremental Uplift Curve (DR-Learner)
    ax3 = axes[1, 0]
    ord_u = np.argsort(-uplift_dr)
    ys, ws = y_u[ord_u], w_u[ord_u]
    nt = np.maximum(np.cumsum(ws == 1), 1)
    nc = np.maximum(np.cumsum(ws == 0), 1)
    yt = np.cumsum(ys * (ws == 1))
    yc = np.cumsum(ys * (ws == 0))
    qini = yt - yc * (nt / nc)
    idx_u = np.linspace(0, len(ys) - 1, 200, dtype=int)
    ax3.plot(np.linspace(0, 100, 200), qini[idx_u], color="#d62728", lw=2.2, label="DR-Learner Qini Curve")
    ax3.plot([0, 100], [0, qini[-1]], "--", color="gray", lw=1.2, label="Gui ngau nhien")
    ax3.set_title("3. Duong cong Qini - Tac dong gia tang (DR-Learner)")
    ax3.set_xlabel("% Dan so can thiep SMS")
    ax3.set_ylabel("Chuyen doi gia tang tich luy")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="lower right")

    # 4. MILP vs Greedy EIV Comparison
    ax4 = axes[1, 1]
    methods = ["Greedy (Co rang buoc)", "MILP Branch-and-Cut"]
    vals = [milp_m["z_greedy"] / 1000.0, milp_m["z_milp"] / 1000.0]
    bars = ax4.bar(methods, vals, color=["#7f7f7f", "#ff7f0e"], width=0.5)
    for bar, v in zip(bars, vals):
        ax4.text(bar.get_x() + bar.get_width() / 2, v * 1.01, f"{v:,.1f}k VND", ha="center", fontweight="bold")
    ax4.set_ylim(0, max(vals) * 1.18)
    ax4.set_title(f"4. Toi uu phan bo khi nghen khung gio (+{milp_m['uplift_lift_milp_pct']:.2f}%)")
    ax4.set_ylabel("Tong doanh thu ky vong EIV (nghin VND)")
    ax4.grid(True, axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_fig = Path("reports/figures/dss_model_overview.png")
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig)
    plt.close(fig)
    return True


def main(set_as_baseline: bool = False):
    cfg = json.loads(Path("config/campaign_params.json").read_text(encoding="utf-8"))
    mbms_cfg = cfg.get("mbms_thresholds", {})
    run_id = datetime.now(timezone.utc).astimezone().strftime("AUDIT_%Y%m%d_%H%M%S")

    with open("out/artifacts/trained_models.pkl", "rb") as f:
        bundle = pickle.load(f)

    feats = bundle["feats"]
    hurdle = bundle["hurdle"]
    ctr_sto = bundle["ctr_sto"]
    uplift = bundle["uplift"]
    dropoff = bundle["dropoff"]

    tr_raw = load_parquet_or_table(f"dac_trung_train_{cfg['t_train']}.parquet")
    va_raw = load_parquet_or_table(f"dac_trung_valid_{cfg['t_valid']}.parquet")
    sc_raw = load_parquet_or_table(f"dac_trung_score_{cfg['t_score']}.parquet")
    map_tb = load_parquet_or_table("ma_thue_bao.parquet", fallback_table="subscriber")

    tr, _ = VigameDataContract.align_subscriber_features(tr_raw, expected_feats=feats)
    va, _ = VigameDataContract.align_subscriber_features(va_raw, expected_feats=feats)
    sc, _ = VigameDataContract.align_subscriber_features(sc_raw, expected_feats=feats)

    feats_latest = pd.concat([va, tr], ignore_index=True).drop_duplicates("subscriber_key")
    funnel, _ = VigameDataContract.validate_funnel_events(read("funnel"))

    reg = ModelRegistryManager("config/model_registry.json")
    rows = []

    # 1. Two-Stage Hurdle (M1 + Gamma Value)
    y_va = va["label_buy_garena_30d"].values
    p_m1 = hurdle.predict_propensity(va[feats], calibrated=True)
    m1_cls = evaluate_binary_classifier(y_va, p_m1, threshold=0.22)
    paid_df = funnel[funnel["paid"] == 1].merge(feats_latest, on="subscriber_key", how="inner")
    sp_g = int(len(paid_df) * 0.8)
    m1_reg = evaluate_positive_regression(
        paid_df["amount_vnd"].values[sp_g:],
        hurdle.predict_expected_value(paid_df[feats].iloc[sp_g:]),
    )
    m1_all = {**m1_cls, **m1_reg}
    rows.append({
        "model_id": "M1_HURDLE",
        "model_group": "1. Two-Stage Hurdle (M1 + Gamma)",
        "summary": (
            f"AUC={m1_cls['auc_roc']:.4f} | PR-AUC={m1_cls['pr_auc']:.4f} | F1={m1_cls['f1']:.3f} | "
            f"ECE={m1_cls['ece']:.4f} | RMSE+={m1_reg['rmse_pos']:,.0f}d | MAPE+={m1_reg['mape_pos_pct']:.2f}%"
        ),
    })

    # 2. CTR Prediction & STO
    sent_df = funnel[funnel["is_control_group"] == 0].merge(feats_latest, on="subscriber_key", how="inner")
    sent_df = sent_df.sort_values("sent_ts").reset_index(drop=True)
    sp_c = int(len(sent_df) * 0.8)
    va_sent = sent_df.iloc[sp_c:].copy()
    p_ctr = ctr_sto.predict_ctr(va_sent, calibrated=True)
    ctr_m = evaluate_binary_classifier(va_sent["clicked"].values, p_ctr, threshold=0.05)
    sto_m = ctr_sto.evaluate_sto_ranking(va_sent[va_sent["clicked"] == 1].head(5000))
    m2_all = {**ctr_m, **sto_m}
    reg.update_model_metrics("M2_CTR_STO", m2_all, set_as_baseline=set_as_baseline)
    rows.append({
        "model_id": "M2_CTR_STO",
        "model_group": "2. CTR Prediction & STO",
        "summary": (
            f"AUC={ctr_m['auc_roc']:.4f} | LogLoss={ctr_m['log_loss']:.5f} | RIG={ctr_m['rig']:.4f} | "
            f"HitRate@1={sto_m['hit_rate_1']*100:.2f}% | MRR={sto_m['mrr']:.4f} | NDCG@3={sto_m['ndcg_3']:.4f}"
        ),
    })

    # 3. Causal Uplift Modeling (T-Learner, X-Learner, DR-Learner)
    up_df = funnel.merge(feats_latest, on="subscriber_key", how="inner")
    sp_u = int(len(up_df) * 0.8)
    va_up = up_df.iloc[sp_u:]
    y_u = va_up["paid"].values
    w_u = 1 - va_up["is_control_group"].values
    pred_t = uplift.predict_t_learner(va_up[feats])
    pred_x = uplift.predict_x_learner(va_up[feats])
    pred_dr = uplift.predict_dr_learner(va_up[feats])
    up_t = evaluate_uplift(y_u, w_u, pred_t)
    up_x = evaluate_uplift(y_u, w_u, pred_x)
    up_dr = evaluate_uplift(y_u, w_u, pred_dr)
    reg.update_model_metrics("M3_UPLIFT", up_dr, set_as_baseline=set_as_baseline)
    rows.append({
        "model_id": "M3_UPLIFT",
        "model_group": "3. Uplift (T / X / DR-Learner)",
        "summary": (
            f"T: Qini={up_t['qini_coeff']:.4f} | X: Qini={up_x['qini_coeff']:.4f} | "
            f"DR: AUUC={up_dr['auuc']:.5f}, Qini={up_dr['qini_coeff']:.4f}, SleepDog={up_dr['sleeping_dog_rate']*100:.1f}%"
        ),
    })

    # 4. Funnel Drop-off Prediction
    clickers = sent_df[sent_df["clicked"] == 1].copy()
    clickers["dropped"] = (1 - clickers["paid"]).astype(int)
    sp_f = int(len(clickers) * 0.8)
    y_dr = clickers["dropped"].values[sp_f:]
    p_dr = dropoff.predict_dropoff_prob(clickers[feats].iloc[sp_f:])
    dr_m = evaluate_binary_classifier(y_dr, p_dr, threshold=0.68)
    reg.update_model_metrics("M4_DROPOFF", dr_m, set_as_baseline=set_as_baseline)
    rows.append({
        "model_id": "M4_DROPOFF",
        "model_group": "4. Funnel Drop-off Prediction",
        "summary": (
            f"AUC={dr_m['auc_roc']:.4f} | Recall={dr_m['recall']:.3f} | Precision={dr_m['precision']:.3f} | "
            f"F1={dr_m['f1']:.3f} | ECE={dr_m['ece']:.4f}"
        ),
    })

    # 5. Contextual Bandits (LinUCB vs Thompson Sampling)
    l_steps = min(10_000, len(sent_df))
    templates = cfg.get("templates", TEMPLATES)
    sub_b = sent_df.iloc[:l_steps].copy()
    oracle = np.zeros((l_steps, len(templates)))
    for i, t_code in enumerate(templates):
        sub_b["template_code"] = t_code
        oracle[:, i] = ctr_sto.predict_ctr(sub_b, calibrated=True)
    arm_codes = pd.Categorical(sent_df["template_code"].iloc[:l_steps], categories=templates).codes
    linucb_m = ContextualBanditSimulator(len(templates), alpha_ucb=0.25).evaluate_policy(
        sent_df[feats].iloc[:l_steps].values,
        arm_codes,
        sent_df["clicked"].values[:l_steps].astype(float),
        oracle,
        mode="linucb",
    )
    ts_m = ContextualBanditSimulator(len(templates), v_ts=0.05).evaluate_policy(
        sent_df[feats].iloc[:l_steps].values,
        arm_codes,
        sent_df["clicked"].values[:l_steps].astype(float),
        oracle,
        mode="thompson",
    )
    reg.update_model_metrics("M5_CMAB", linucb_m, set_as_baseline=set_as_baseline)
    rows.append({
        "model_id": "M5_CMAB",
        "model_group": "5. Contextual Bandits (LinUCB / TS)",
        "summary": (
            f"LinUCB: Reward={linucb_m['avg_reward']*100:.3f}%, Regret={linucb_m['cum_regret']:.1f}, Exp={linucb_m['exploration_rate']*100:.1f}% | "
            f"TS: Reward={ts_m['avg_reward']*100:.3f}%, Regret={ts_m['cum_regret']:.1f}"
        ),
    })

    # 6. Decision Optimization (MILP Branch-and-Cut tren ma tran EVEngine thuc te)
    n_m = min(1500, len(sc))
    sub_m = sc.head(n_m).merge(map_tb[["subscriber_key", "msisdn_hash"]], on="subscriber_key", how="inner")
    _, eiv_mat = EVEngine(cfg).score_candidates(
        candidates_df=sub_m,
        feature_cols=feats,
        hurdle_model=hurdle,
        ctr_sto_model=ctr_sto,
        uplift_model=uplift,
        dropoff_model=dropoff,
    )
    milp_m = benchmark_milp_vs_greedy(eiv_mat, q_total=600, q_slot=130)
    reg.update_model_metrics("M6_MILP", milp_m, set_as_baseline=set_as_baseline)
    rows.append({
        "model_id": "M6_MILP",
        "model_group": "6. Decision Optimization (MILP)",
        "summary": (
            f"Gap%={milp_m['gap_pct']:.3f}% | EIV={milp_m['z_milp']:,.0f}d | "
            f"UpliftLift_MILP=+{milp_m['uplift_lift_milp_pct']:.2f}% vs Greedy | Time={milp_m['solve_time_sec']:.2f}s"
        ),
    })

    # 7. MBMS Multi-Dimensional Drift & Health Monitoring
    psi_warn = float(mbms_cfg.get("psi_warn", 0.10))
    psi_retrain = float(mbms_cfg.get("psi_retrain", 0.25))
    score_drift = compute_drift_metrics(
        hurdle.predict_propensity(tr[feats], calibrated=True),
        hurdle.predict_propensity(sc[feats], calibrated=True),
        psi_warn=psi_warn,
        psi_retrain=psi_retrain,
    )
    feat_drift_df = monitor_feature_drift(tr, sc, feats, psi_warn=psi_warn, psi_retrain=psi_retrain)
    m1_base_auc = reg.get_model_entry("M1_HURDLE").get("baseline_metrics", {}).get("auc_roc")
    health = evaluate_model_health(
        score_drift=score_drift,
        feature_drift_df=feat_drift_df,
        auc_baseline=m1_base_auc,
        auc_current=m1_cls["auc_roc"],
        auc_drop_retrain=float(mbms_cfg.get("auc_drop_retrain", 0.03)),
    )
    reg.update_model_metrics("M1_HURDLE", m1_all, drift_health=health, set_as_baseline=set_as_baseline)
    rows.append({
        "model_id": "MBMS_HEALTH",
        "model_group": "7. MBMS Drift & Health Governance",
        "summary": (
            f"Status={health['overall_status']} | ScorePSI={health['score_psi']:.4f} | "
            f"MaxFeatPSI={health['max_feature_psi']:.4f} ({health['top_drifted_feature']}) | "
            f"DriftedFeats={health['n_drifted_features']}"
        ),
    })

    # Luu bao cao CSV, JSON & ghi lich su vao DWH
    Path("reports").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv("reports/metrics_summary.csv", index=False, encoding="utf-8")
    feat_drift_df.to_csv("reports/feature_drift.csv", index=False, encoding="utf-8")

    reg.save("reports/mbms_audit.json")
    write(reg.to_log_dataframe(run_id), "model_log", mode="append")
    if len(feat_drift_df) > 0:
        drift_dwh = feat_drift_df.copy()
        drift_dwh.insert(0, "run_id", run_id)
        drift_dwh.insert(1, "score_date", cfg["t_score"])
        write(drift_dwh, "drift_log", mode="replace")

    print("\n" + "=" * 78)
    print("  BAO CAO CHI SO KIEM DINH & QUAN TRI MBMS (reports/metrics_summary.csv)")
    print("=" * 78)
    for r in rows:
        print(f"  * {r['model_group']}")
        print(f"      {r['summary']}")
    print("-" * 78)
    print(f"  Ket luan MBMS: [{health['overall_status']}] - {'; '.join(health['reasons'])}")
    print("=" * 78)

    if _export_visual_dashboard(y_va, p_m1, pred_dr, w_u, y_u, milp_m, health):
        print("  [OK] Da xuat bieu do truc quan tai: reports/figures/dss_model_overview.png")


if __name__ == "__main__":
    main()