"""Mo hinh du doan ty le nhap (CTR) va toi uu thoi diem - mau tin gui (STO)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from src.mbms.calibration import ProbabilityCalibrator
from src.mbms.metrics import evaluate_ranking_slots

SLOT_HOURS = {"S1": 8.5, "S2": 10.5, "S3": 15.0, "S4": 18.0, "S5": 20.5}
SLOTS = ["S1", "S2", "S3", "S4", "S5"]
TEMPLATES = ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09"]


class CTRAndSTOModel:
    """Ket hop LightGBM CTR theo cap (thue bao, mau tin, khung gio) va dac trung thoi gian Fourier."""

    def __init__(
        self,
        feature_cols: list[str],
        calibration_method: str = "isotonic",
        random_state: int = 42,
    ):
        self.base_features = list(feature_cols)
        self.cat_cols = ["template_code", "send_slot"]
        self.fourier_cols = ["sin_2pi", "cos_2pi", "sin_4pi", "cos_4pi"]
        self.all_features = self.base_features + self.cat_cols + self.fourier_cols
        self.model = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_estimators=350,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.calibrator = ProbabilityCalibrator(method=calibration_method)
        self.cat_categories = {}

    def _prepare_features(self, df: pd.DataFrame, fit_cats: bool = False) -> pd.DataFrame:
        out = df[self.base_features + self.cat_cols].copy()
        hours = out["send_slot"].astype(str).map(SLOT_HOURS).fillna(19.0).values
        out["sin_2pi"] = np.sin(2.0 * np.pi * hours / 24.0)
        out["cos_2pi"] = np.cos(2.0 * np.pi * hours / 24.0)
        out["sin_4pi"] = np.sin(4.0 * np.pi * hours / 24.0)
        out["cos_4pi"] = np.cos(4.0 * np.pi * hours / 24.0)

        for col in self.cat_cols:
            if fit_cats:
                out[col] = out[col].astype("category")
                self.cat_categories[col] = out[col].cat.categories
            else:
                out[col] = pd.Categorical(out[col], categories=self.cat_categories[col])
        return out[self.all_features]

    def fit(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        df_va: pd.DataFrame = None,
        y_va: np.ndarray = None,
    ) -> "CTRAndSTOModel":
        X_tr = self._prepare_features(df_tr, fit_cats=True)
        if df_va is not None and y_va is not None:
            X_va = self._prepare_features(df_va, fit_cats=False)
            self.model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                categorical_feature=self.cat_cols,
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            p_va_raw = self.model.predict_proba(X_va)[:, 1]
            self.calibrator.fit(p_va_raw, y_va)
        else:
            self.model.fit(X_tr, y_tr, categorical_feature=self.cat_cols)
            p_tr_raw = self.model.predict_proba(X_tr)[:, 1]
            self.calibrator.fit(p_tr_raw, y_tr)
        return self

    def predict_ctr(self, df: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        X = self._prepare_features(df, fit_cats=False)
        p_raw = self.model.predict_proba(X)[:, 1]
        return self.calibrator.transform(p_raw) if calibrated else p_raw

    def predict_slot_matrix(
        self,
        df: pd.DataFrame,
        template_codes: np.ndarray | str = "T02",
        slots: list[str] = SLOTS,
    ) -> np.ndarray:
        """Tra ve ma tran xac suat CTR kich thuoc (N, len(slots)) cho cac khung gio."""
        n = len(df)
        mat = np.zeros((n, len(slots)), dtype=float)
        base = df[self.base_features].copy()
        base["template_code"] = template_codes
        for j, s_code in enumerate(slots):
            base["send_slot"] = s_code
            mat[:, j] = self.predict_ctr(base, calibrated=True)
        return mat

    def recommend_best_policy(
        self,
        df: pd.DataFrame,
        templates: list[str] = TEMPLATES,
        slots: list[str] = SLOTS,
        batch_size: int = 50_000,
    ) -> pd.DataFrame:
        """Tim cap (template_code, send_slot) toi uu nhat cho tung thue bao bang mo hinh CTR."""
        n = len(df)
        best_ctr = np.full(n, -1.0, dtype=float)
        best_temp = np.empty(n, dtype=object)
        best_slot = np.empty(n, dtype=object)
        slot_ctr_matrix = np.zeros((n, len(slots)), dtype=float)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            chunk = df.iloc[start:end][self.base_features].copy()
            m = end - start

            chunk_best_ctr = np.full(m, -1.0, dtype=float)
            chunk_best_temp = np.empty(m, dtype=object)
            chunk_best_slot = np.empty(m, dtype=object)
            chunk_slot_mat = np.zeros((m, len(slots)), dtype=float)

            for t_code in templates:
                chunk["template_code"] = t_code
                for j, s_code in enumerate(slots):
                    chunk["send_slot"] = s_code
                    p = self.predict_ctr(chunk, calibrated=True)
                    chunk_slot_mat[:, j] = np.maximum(chunk_slot_mat[:, j], p)

                    improved = p > chunk_best_ctr
                    if np.any(improved):
                        chunk_best_ctr[improved] = p[improved]
                        chunk_best_temp[improved] = t_code
                        chunk_best_slot[improved] = s_code

            best_ctr[start:end] = chunk_best_ctr
            best_temp[start:end] = chunk_best_temp
            best_slot[start:end] = chunk_best_slot
            slot_ctr_matrix[start:end] = chunk_slot_mat

        res = pd.DataFrame({
            "best_template_code": best_temp,
            "best_send_slot": best_slot,
            "p_ctr_best": best_ctr,
        })
        for j, s_code in enumerate(slots):
            res[f"p_ctr_{s_code}"] = slot_ctr_matrix[:, j]
        return res

    def evaluate_sto_ranking(self, click_events_df: pd.DataFrame) -> dict:
        """Tinh HitRate@1, HitRate@2, MRR va NDCG@3 tren cac su kien click thuc te."""
        n_ev = len(click_events_df)
        slot_probs = np.zeros((n_ev, len(SLOTS)))
        for idx, slot_code in enumerate(SLOTS):
            tmp = click_events_df.copy()
            tmp["send_slot"] = slot_code
            slot_probs[:, idx] = self.predict_ctr(tmp, calibrated=True)

        slot_to_idx = {s: i for i, s in enumerate(SLOTS)}
        true_idx = click_events_df["send_slot"].astype(str).map(slot_to_idx).values
        return evaluate_ranking_slots(slot_probs, true_idx)