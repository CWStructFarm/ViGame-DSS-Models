"""Buoc 4: Danh gia toan bo chi so Bang 9.1, in bao cao truc quan va ve bieu do."""
import pickle
import sys
import warnings
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mbms.calibration import ProbabilityCalibrator
from src.mbms.drift_monitor import compute_drift_metrics
from src.mbms.metrics import (
    evaluate_binary_classifier,
    evaluate_positive_regression,
    evaluate_uplift,
)
from src.models.bandits import ContextualBanditSimulator
from src.models.ctr_sto import SLOTS, TEMPLATES
from src.optimization.quota_solver import benchmark_milp_vs_greedy


def _find_parquet(name: str) -> Path:
    p1 = Path("data/processed") / name
    return p1 if p1.exists() else Path(name)


def _export_visual_dashboard(
    y_va: np.ndarray,
    p_m1: np.ndarray,
    uplift_t: np.ndarray,
    w_u: np.ndarray,
    y_u: np.ndarray,
    milp_m: dict,
    drift: dict,
):
    """Xuat bieu do tong hop 4 o (Gain, Calibration, Uplift Qini, MILP vs Greedy) neu co matplotlib."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
    fig.suptitle("Vigame SMS DSS - Bao cao Kiem dinh Mo hinh & Toi uu Hoa", fontsize=14, fontweight="bold")

    # 1. Cumulative Gain Curve (M1 Propensity)
    ax1 = axes[0, 0]
    order = np.argsort(-p_m1)
    y_sorted = y_va[order]
    pct_pop = np.linspace(0, 100, len(y_sorted))
    cum_gain = np.cumsum(y_sorted) / max(y_sorted.sum(), 1) * 100.0
    idx_sub = np.linspace(0, len(y_sorted) - 1, 200, dtype=int)
    ax1.plot(pct_pop[idx_sub], cum_gain[idx_sub], color="#1f77b4", lw=2.2, label="M1 LightGBM (Calibrated)")
    ax1.plot([0, 100], [0, 100], "--", color="gray", lw=1.2, label="Ngau nhien (Baseline)")
    ax1.set_title("1. Duong cong Cumulative Gain (M1)")
    ax1.set_xlabel("% Tap thue bao muc tieu")
    ax1.set_ylabel("% Nguoi mua Garena bat duoc")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    # 2. Calibration Curve (10 Deciles)
    ax2 = axes[0, 1]
    cal_df = pd.DataFrame({"p": p_m1, "y": y_va})
    cal_df["bin"] = pd.qcut(cal_df["p"].rank(method="first"), 10, labels=False)
    agg = cal_df.groupby("bin").agg(p_mean=("p", "mean"), y_mean=("y", "mean"))
    ax2.plot(agg["p_mean"], agg["y_mean"], "o-", color="#2ca02c", lw=2, label="Thuc nghiem (Isotonic)")
    max_v = max(agg["p_mean"].max(), agg["y_mean"].max()) * 1.05
    ax2.plot([0, max_v], [0, max_v], "--", color="gray", lw=1.2, label="Hieu chuan ly tuong")
    ax2.set_title(f"2. Do tin cay xac suat M1 (PSI = {drift['psi']:.4f})")
    ax2.set_xlabel("Xac suat du bao trung binh")
    ax2.set_ylabel("Ty le mua thuc te")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    # 3. Incremental Uplift Curve (T-Learner)
    ax3 = axes[1, 0]
    ord_u = np.argsort(-uplift_t)
    ys, ws = y_u[ord_u], w_u[ord_u]
    nt = np.maximum(np.cumsum(ws == 1), 1)
    nc = np.maximum(np.cumsum(ws == 0), 1)
    yt = np.cumsum(ys * (ws == 1))
    yc = np.cumsum(ys * (ws == 0))
    qini = yt - yc * (nt / nc)
    idx_u = np.linspace(0, len(ys) - 1, 200, dtype=int)
    ax3.plot(np.linspace(0, 100, 200), qini[idx_u], color="#d62728", lw=2.2, label="T-Learner Qini Curve")
    ax3.plot([0, 100], [0, qini[-1]], "--", color="gray", lw=1.2, label="Gui ngau nhien")
    ax3.set_title("3. Duong cong Qini - Tac dong gia tang (Uplift)")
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


def main():
    with open("out/artifacts/trained_models.pkl", "rb") as f:
        bundle = pickle.load(f)

    feats = bundle["feats"]
    hurdle = bundle["hurdle"]
    ctr_sto = bundle["ctr_sto"]
    uplift = bundle["uplift"]
    dropoff = bundle["dropoff"]

    tr = pd.read_parquet(_find_parquet("dac_trung_train_2026-07-12.parquet"))
    va = pd.read_parquet(_find_parquet("dac_trung_valid_2026-08-11.parquet"))
    sc = pd.read_parquet(_find_parquet("dac_trung_score_2026-09-10.parquet"))
    feats_latest = pd.concat([va, tr], ignore_index=True).drop_duplicates("subscriber_key")

    con = duckdb.connect("out/dwh.duckdb", read_only=True)
    funnel = con.execute("SELECT * FROM fact_campaign_funnel").df()
    con.close()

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
    rows.append({
        "model_group": "1. Two-Stage Hurdle (M1 + Gamma)",
        "summary": (
            f"AUC={m1_cls['auc_roc']:.4f} | PR-AUC={m1_cls['pr_auc']:.4f} | F1={m1_cls['f1']:.3f} | "
            f"Brier={m1_cls['brier']:.4f} | RMSE+={m1_reg['rmse_pos']:,.0f}d | MAPE+={m1_reg['mape_pos_pct']:.2f}%"
        ),
    })

    # 2 & 3. CTR Prediction & STO
    sent_df = funnel[funnel["is_control_group"] == 0].merge(feats_latest, on="subscriber_key", how="inner")
    sent_df = sent_df.sort_values("sent_ts").reset_index(drop=True)
    sp_c = int(len(sent_df) * 0.8)
    va_sent = sent_df.iloc[sp_c:].copy()
    p_ctr = ctr_sto.predict_ctr(va_sent)
    ctr_m = evaluate_binary_classifier(va_sent["clicked"].values, p_ctr, threshold=0.05)
    sto_m = ctr_sto.evaluate_sto_ranking(va_sent[va_sent["clicked"] == 1].head(5000))
    rows.append({
        "model_group": "2. CTR Prediction & STO",
        "summary": (
            f"AUC={ctr_m['auc_roc']:.4f} | PR-AUC={ctr_m['pr_auc']:.4f} | LogLoss={ctr_m['log_loss']:.5f} | "
            f"RIG={ctr_m['rig']:.4f} | HitRate@1={sto_m['hit_rate_1']*100:.2f}% | MRR={sto_m['mrr']:.4f}"
        ),
    })

    # 4. Uplift Modeling
    up_df = funnel.merge(feats_latest, on="subscriber_key", how="inner")
    sp_u = int(len(up_df) * 0.8)
    va_up = up_df.iloc[sp_u:]
    y_u = va_up["paid"].values
    w_u = 1 - va_up["is_control_group"].values
    pred_t = uplift.predict_t_learner(va_up[feats])
    pred_x = uplift.predict_x_learner(va_up[feats])
    up_t = evaluate_uplift(y_u, w_u, pred_t)
    up_x = evaluate_uplift(y_u, w_u, pred_x)
    rows.append({
        "model_group": "3. Uplift (T-Learner / X-Learner)",
        "summary": (
            f"T-Learner: AUUC={up_t['auuc']:.5f}, Qini={up_t['qini_coeff']:.4f} | "
            f"X-Learner: AUUC={up_x['auuc']:.5f}, Qini={up_x['qini_coeff']:.4f}"
        ),
    })

    # 5. Funnel Drop-off (nguong 0.68 can bang ty le roi bo trung binh ~67%)
    clickers = sent_df[sent_df["clicked"] == 1].copy()
    clickers["dropped"] = (1 - clickers["paid"]).astype(int)
    sp_f = int(len(clickers) * 0.8)
    y_dr = clickers["dropped"].values[sp_f:]
    p_dr = dropoff.predict_dropoff_prob(clickers[feats].iloc[sp_f:])
    dr_m = evaluate_binary_classifier(y_dr, p_dr, threshold=0.68)
    ece = ProbabilityCalibrator.expected_calibration_error(p_dr, y_dr)
    rows.append({
        "model_group": "4. Funnel Drop-off Prediction",
        "summary": (
            f"Recall={dr_m['recall']:.3f} | Precision={dr_m['precision']:.3f} | F1={dr_m['f1']:.3f} | "
            f"PR-AUC={dr_m['pr_auc']:.4f} | ECE={ece:.4f}"
        ),
    })

    # 6. Contextual Bandits (LinUCB)
    l_steps = 10_000
    sub_b = sent_df.iloc[:l_steps].copy()
    oracle = np.zeros((l_steps, len(TEMPLATES)))
    for i, t_code in enumerate(TEMPLATES):
        sub_b["template_code"] = t_code
        oracle[:, i] = ctr_sto.predict_ctr(sub_b)
    arm_codes = pd.Categorical(sent_df["template_code"].iloc[:l_steps], categories=TEMPLATES).codes
    bandit_m = ContextualBanditSimulator(len(TEMPLATES)).evaluate_policy(
        sent_df[feats].iloc[:l_steps].values,
        arm_codes,
        sent_df["clicked"].values[:l_steps].astype(float),
        oracle,
        mode="linucb",
    )
    rows.append({
        "model_group": "5. Contextual Bandits (LinUCB)",
        "summary": (
            f"AvgReward={bandit_m['avg_reward']*100:.3f}% | CumRegret={bandit_m['cum_regret']:.2f} | "
            f"ExpRate={bandit_m['exploration_rate']*100:.2f}%"
        ),
    })

    # 7. MILP Optimization (q_slot=130 mo phong nghen khung gio cao diem)
    n_m = 1500
    sub_m = sc.head(n_m).copy()
    v_hat = hurdle.predict_expected_value(sub_m[feats])
    eiv_mat = np.zeros((n_m, len(SLOTS)))
    for j, s_code in enumerate(SLOTS):
        g = sub_m[feats].copy()
        g["template_code"] = "T02"
        g["send_slot"] = s_code
        eiv_mat[:, j] = ctr_sto.predict_ctr(g) * 0.22 * v_hat
    milp_m = benchmark_milp_vs_greedy(eiv_mat, q_total=600, q_slot=130)
    rows.append({
        "model_group": "6. Decision Optimization (MILP)",
        "summary": (
            f"Gap%={milp_m['gap_pct']:.3f}% | EIV={milp_m['z_milp']:,.0f}d | "
            f"UpliftLift_MILP=+{milp_m['uplift_lift_milp_pct']:.2f}% vs Greedy | Time={milp_m['solve_time_sec']:.2f}s"
        ),
    })

    # 8. MBMS Drift Monitoring
    drift = compute_drift_metrics(
        hurdle.predict_propensity(tr[feats], calibrated=True),
        hurdle.predict_propensity(sc[feats], calibrated=True),
    )
    rows.append({
        "model_group": "7. MBMS Drift Monitoring",
        "summary": f"PSI={drift['psi']:.4f} ({drift['status']}) | KL_Divergence={drift['kl_divergence']:.4f}",
    })

    rep_df = pd.DataFrame(rows)
    Path("reports").mkdir(parents=True, exist_ok=True)
    rep_df.to_csv("reports/metrics_summary.csv", index=False, encoding="utf-8")

    # In dang the doc ro rang tren PowerShell (khong bao gio bi tran/cat cot)
    print("\n" + "=" * 78)
    print("  BAO CAO CHI SO KIEM DINH TOAN PHAN HE (reports/metrics_summary.csv)")
    print("=" * 78)
    for r in rows:
        print(f"  * {r['model_group']}")
        print(f"      {r['summary']}")
    print("=" * 78)

    if _export_visual_dashboard(y_va, p_m1, pred_t, w_u, y_u, milp_m, drift):
        print("  [OK] Da xuat bieu do truc quan tai: reports/figures/dss_model_overview.png")


if __name__ == "__main__":
    main()