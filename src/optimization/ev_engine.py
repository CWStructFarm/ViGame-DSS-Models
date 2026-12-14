"""Dong co lien ket toan bo 5 nhom mo hinh va tinh doanh thu ky vong EV(i, t, s)."""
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


def compute_ev_m1_fallback(
    p_buy: np.ndarray,
    denom_vnd: np.ndarray,
    theta: float = 0.05,
    eps: float = 0.002,
    mult: float = 1.21,
) -> np.ndarray:
    """Cong thuc EV du phong khi chi co mo hinh M1."""
    return (theta * p_buy + eps * (1.0 - p_buy)) * denom_vnd * mult


def compute_ev_calibrated(p_click: np.ndarray, r_pay: np.ndarray | float, denom_vnd: np.ndarray) -> np.ndarray:
    """Cong thuc EV chuan hoa theo pheu: EV = p_click * r_pay * v(i)."""
    return p_click * r_pay * denom_vnd


class EVEngine:
    """Bo dieu phoi suy luan hop nhat 5 nhom mo hinh thanh ma tran EV kinh te."""

    def __init__(self, campaign_cfg: dict):
        self.cfg = campaign_cfg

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
        Cham diem toan dien tap ung vien:
        Tra ve (bang chi tiet tung thue bao, ma tran EV theo 5 khung gio S1..S5).
        """
        X = candidates_df[feature_cols]
        n = len(candidates_df)

        # 1. Xac suat mua M1 & Menh gia nap ky vong (ket hop Gamma + Luat nghiep vu)
        p_buy = hurdle_model.predict_propensity(X, calibrated=True)
        v_gamma = hurdle_model.predict_expected_value(X)
        v_rule = apply_denomination_rules(candidates_df)
        alpha_v = float(self.cfg.get("value_blend_alpha", 0.5))
        v_expected = alpha_v * v_gamma + (1.0 - alpha_v) * v_rule

        # 2. CTR & STO: Tim cap (template_code, send_slot) toi uu cho tung thue bao
        templates = self.cfg.get("templates", TEMPLATES)
        slots = list(self.cfg.get("valid_slots", {}).keys()) or SLOTS
        sto_df = ctr_sto_model.recommend_best_policy(candidates_df, templates=templates, slots=slots)

        # 3. Ca nhan hoa ty le hoan tat thanh toan sau click r_pay(i) tu mo hinh Drop-off
        if dropoff_model is not None:
            r_pay_ind = dropoff_model.predict_payment_conversion(X)
            r_pay_est = 0.6 * r_pay_ind + 0.4 * float(r_pay_empirical)
        else:
            r_pay_est = np.full(n, float(r_pay_empirical), dtype=float)

        # 4. Tac dong nhan qua Uplift: Chan Sleeping Dogs & uu tien Persuadables
        up_cfg = self.cfg.get("uplift_policy", {})
        if uplift_model is not None:
            tau_cate = uplift_model.predict_consensus_cate(X)
            segments = UpliftSuite.segment_subscribers(
                tau_cate,
                min_cate_threshold=float(up_cfg.get("min_cate_threshold", -0.0005)),
                persuadable_quantile=float(up_cfg.get("persuadable_quantile", 0.70)),
            )
            uplift_mult = np.where(
                segments == "Sleeping_Dog",
                0.0 if up_cfg.get("enable_sleeping_dog_filter", True) else 0.25,
                np.where(segments == "Persuadable", 1.15, 1.0),
            )
        else:
            tau_cate = np.zeros(n, dtype=float)
            segments = np.full(n, "Unsegmented", dtype=object)
            uplift_mult = np.ones(n, dtype=float)

        # 5. Thuong kham pha Contextual Bandits (LinUCB)
        bd_cfg = self.cfg.get("bandit_policy", {})
        if bandit_model is not None and bd_cfg.get("enable_ucb_bonus", True):
            temp_to_idx = {t: i for i, t in enumerate(templates)}
            arm_idx = sto_df["best_template_code"].map(temp_to_idx).fillna(0).astype(int).values
            ucb_bonus = bandit_model.compute_ucb_bonus(X.values, arm_idx)
            effective_ctr = np.clip(sto_df["p_ctr_best"].values + 0.05 * ucb_bonus, 0.0, 1.0)
        else:
            effective_ctr = sto_df["p_ctr_best"].values

        # Tinh EV tot nhat va ma tran EV theo tung khung gio
        ev_best = effective_ctr * r_pay_est * v_expected * uplift_mult
        ev_slot_matrix = np.zeros((n, len(slots)), dtype=float)
        for j, s_code in enumerate(slots):
            p_slot = sto_df[f"p_ctr_{s_code}"].values
            ev_slot_matrix[:, j] = p_slot * r_pay_est * v_expected * uplift_mult

        # Map template_code -> temp_id dai dien (1201..1209)
        temp_num = sto_df["best_template_code"].str.replace("T", "", regex=False).astype(int)
        best_temp_id = 1200 + temp_num

        scored = pd.DataFrame({
            "subscriber_key": candidates_df["subscriber_key"].values,
            "msisdn_hash": candidates_df["msisdn_hash"].values,
            "p_buy_30d": p_buy,
            "v_expected_vnd": np.round(v_expected, 2),
            "p_ctr_best": sto_df["p_ctr_best"].values,
            "r_pay_est": r_pay_est,
            "uplift_cate": tau_cate,
            "uplift_segment": segments,
            "best_template_code": sto_df["best_template_code"].values,
            "best_temp_id": best_temp_id.values,
            "best_send_slot": sto_df["best_send_slot"].values,
            "ev_best_vnd": np.round(ev_best, 2),
        })
        return scored, ev_slot_matrix