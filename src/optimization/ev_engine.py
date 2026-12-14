"""Dong co Tich hop Mo hinh (Model Integration): Model Routing & Tinh EIV(i, m, t)."""
import numpy as np
import pandas as pd
from src.models.ctr_sto import SLOTS, TEMPLATES
from src.models.uplift import UpliftSuite


def apply_denomination_rules(sc_df: pd.DataFrame) -> np.ndarray:
    """Ap bo luat menh gia V0-V6 dua tren chi tieu Garena trung binh thang."""
    monthly_g_spend = sc_df["g_amt_90d"].fillna(0).values / 3.0
    ever_garena = sc_df["ever_garena"].fillna(0).values
    return np.select(
        [
            ever_garena == 0,
            monthly_g_spend <= 11_100,
            monthly_g_spend <= 22_200,
            monthly_g_spend <= 55_600,
            monthly_g_spend <= 111_100,
            monthly_g_spend <= 222_200,
        ],
        [20_000, 10_000, 20_000, 50_000, 100_000, 200_000],
        default=500_000,
    ).astype(float)


def classify_routing_branch(sc_df: pd.DataFrame) -> np.ndarray:
    """Quy tac dinh tuyen mo hinh (Model Routing) cho tap du lieu DCB vs 888."""
    ever_g = sc_df["ever_garena"].fillna(0).values > 0
    g_n = sc_df["g_n_90d"].fillna(0).values > 0
    has_888 = sc_df["has_888"].fillna(0).values > 0

    is_dcb = ever_g | g_n
    is_888_cold = (~is_dcb) & has_888
    return np.where(
        is_dcb,
        "DCB_ACTIVE",
        np.where(is_888_cold, "888_COLDSTART", "GENERAL_COLDSTART"),
    )


def compute_ev_m1_fallback(
    p_buy: np.ndarray,
    denom_vnd: np.ndarray,
    theta: float = 0.05,
    eps: float = 0.002,
    mult: float = 1.21,
) -> np.ndarray:
    return (theta * p_buy + eps * (1.0 - p_buy)) * denom_vnd * mult


class EVEngine:
    """
    Dong co Tich hop dau ra mo hinh (Model Integration Engine):
    EIV(i, m, t) = tau_hat_conv(x_i, m, t) * v_hat(x_i)
    """

    def __init__(self, campaign_cfg: dict):
        self.cfg = campaign_cfg
        self.kc = campaign_cfg.get("knowledge_constraints", {})
        self.rp = campaign_cfg.get("routing_policy", {})

    def score_candidates(
        self,
        candidates_df: pd.DataFrame,
        feature_cols: list[str],
        hurdle_model,
        ctr_sto_model,
        uplift_model=None,
        dropoff_model=None,
        bandit_model=None,
        r_pay_empirical: float = 0.25,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """
        Thuc hien Model Routing & Model Chaining de xuat ma tran EIV(i, m, t):
        Tra ve (bang diem chi tiet tung thue bao, ma tran EIV kich thuoc N x |Slots|).
        """
        X = candidates_df[feature_cols]
        n = len(candidates_df)

        # 1. Dinh tuyen theo nguon du lieu DCB vs 888 (Slide 7)
        routing_branch = classify_routing_branch(candidates_df)
        is_888_cold = routing_branch == "888_COLDSTART"

        # 2. Uoc luong xac suat mua M1 & Menh gia ky vong v_hat(x_i)
        p_buy = hurdle_model.predict_propensity(X, calibrated=True)
        v_gamma = hurdle_model.predict_expected_value(X)
        v_rule = apply_denomination_rules(candidates_df)
        alpha_v = float(self.cfg.get("value_blend_alpha", 0.5))
        v_expected = alpha_v * v_gamma + (1.0 - alpha_v) * v_rule

        # Voi nhanh 888_COLDSTART chua co lich su nap DCB, neo ve menh gia khoi diem V0
        v0_888 = float(self.rp.get("coldstart_888_v0_vnd", 20_000.0))
        v_expected = np.where(is_888_cold, 0.3 * v_expected + 0.7 * v0_888, v_expected)

        # 3. Du doan CTR & STO tim cap (mau tin m*, khung gio t*)
        templates = self.cfg.get("templates", TEMPLATES)
        slots = list(self.kc.get("valid_slots", {}).keys()) or SLOTS
        sto_df = ctr_sto_model.recommend_best_policy(candidates_df, templates=templates, slots=slots)

        # 4. Ca nhan hoa ty le hoan tat thanh toan sau click r_pay(i) tu Drop-off Model
        if dropoff_model is not None:
            r_pay_ind = dropoff_model.predict_payment_conversion(X)
            r_pay_est = 0.6 * r_pay_ind + 0.4 * float(r_pay_empirical)
        else:
            r_pay_est = np.full(n, float(r_pay_empirical), dtype=float)

        # 5. Uoc luong tac dong gia tang CATE tau_hat(x_i) va phan khuc Sleeping Dogs
        min_cate = float(self.kc.get("min_cate_threshold", -0.0005))
        q_persuade = float(self.kc.get("persuadable_quantile", 0.70))
        exclude_sd = bool(self.kc.get("exclude_sleeping_dogs", True))

        if uplift_model is not None:
            tau_cate = uplift_model.predict_consensus_cate(X)
            segments = UpliftSuite.segment_subscribers(
                tau_cate,
                min_cate_threshold=min_cate,
                persuadable_quantile=q_persuade,
            )
        else:
            tau_cate = np.maximum(p_buy * 0.15, 0.0)
            segments = np.full(n, "Unsegmented", dtype=object)

        # 6. Thuong kham pha Contextual Bandits (LinUCB) - uu tien manh cho nhanh 888_COLDSTART
        bd_cfg = self.cfg.get("bandit_policy", {})
        if bandit_model is not None and bd_cfg.get("enable_ucb_bonus", True):
            temp_to_idx = {t: i for i, t in enumerate(templates)}
            arm_idx = sto_df["best_template_code"].map(temp_to_idx).fillna(0).astype(int).values
            ucb_bonus = bandit_model.compute_ucb_bonus(X.values, arm_idx)
            explore_weight = np.where(is_888_cold, 0.12, 0.04)
            effective_ctr = np.clip(sto_df["p_ctr_best"].values + explore_weight * ucb_bonus, 1e-5, 1.0)
        else:
            effective_ctr = np.clip(sto_df["p_ctr_best"].values, 1e-5, 1.0)

        # 7. Tinh tac dong gia tang chuyen doi tau_hat_conv(x_i, m, t) & EIV(i, m, t) (Slide 9)
        prior_888 = float(self.rp.get("coldstart_888_prior_uplift", 0.012))
        base_incremental = np.where(
            is_888_cold,
            np.maximum(tau_cate, prior_888),
            np.maximum(tau_cate, 0.0),
        )
        # Ket hop tin hieu nhan qua (base_incremental) va hieu qua phan hoi pheu (effective_ctr * r_pay_est)
        funnel_conv = effective_ctr * r_pay_est
        tau_conv_best = 0.5 * base_incremental + 0.5 * funnel_conv

        if exclude_sd:
            tau_conv_best = np.where(segments == "Sleeping_Dog", 0.0, tau_conv_best)

        eiv_best = tau_conv_best * v_expected

        # Ma tran EIV theo tung khung gio S1..S5 phuc vu bo giai MILP
        eiv_slot_matrix = np.zeros((n, len(slots)), dtype=float)
        p_ctr_best_arr = np.maximum(sto_df["p_ctr_best"].values, 1e-5)
        for j, s_code in enumerate(slots):
            slot_ratio = sto_df[f"p_ctr_{s_code}"].values / p_ctr_best_arr
            tau_slot = tau_conv_best * slot_ratio
            eiv_slot_matrix[:, j] = tau_slot * v_expected

        temp_num = sto_df["best_template_code"].str.replace("T", "", regex=False).astype(int)
        best_temp_id = 1200 + temp_num

        scored = pd.DataFrame({
            "subscriber_key": candidates_df["subscriber_key"].values,
            "msisdn_hash": candidates_df["msisdn_hash"].values,
            "routing_branch": routing_branch,
            "p_buy_30d": p_buy,
            "v_expected_vnd": np.round(v_expected, 2),
            "p_ctr_best": sto_df["p_ctr_best"].values,
            "r_pay_est": r_pay_est,
            "uplift_cate": tau_cate,
            "uplift_segment": segments,
            "tau_conv_best": np.round(tau_conv_best, 6),
            "best_template_code": sto_df["best_template_code"].values,
            "best_temp_id": best_temp_id.values,
            "best_send_slot": sto_df["best_send_slot"].values,
            "eiv_best_vnd": np.round(eiv_best, 2),
        })
        return scored, eiv_slot_matrix