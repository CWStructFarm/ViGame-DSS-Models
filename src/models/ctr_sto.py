"""Mo hinh du doan ty le nhap (CTR) va toi uu thoi diem gui tin (STO)."""
import lightgbm as lgb
import numpy as np
import pandas as pd

SLOT_HOURS = {"S1": 8.5, "S2": 10.5, "S3": 15.0, "S4": 18.0, "S5": 20.5}
SLOTS = ["S1", "S2", "S3", "S4", "S5"]
TEMPLATES = ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09"]


class CTRAndSTOModel:
    """Ket hop LightGBM CTR theo cap (thue bao, mau tin, khung gio) va dac trung thoi gian Fourier."""

    def __init__(self, feature_cols: list[str], random_state: int = 42):
        self.base_features = feature_cols
        self.cat_cols = ["template_code", "send_slot"]
        self.fourier_cols = ["sin_2pi", "cos_2pi", "sin_4pi", "cos_4pi"]
        self.all_features = self.base_features + self.cat_cols + self.fourier_cols
        self.model = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=100,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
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

    def fit(self, df_tr: pd.DataFrame, y_tr: np.ndarray, df_va: pd.DataFrame = None, y_va: np.ndarray = None) -> "CTRAndSTOModel":
        X_tr = self._prepare_features(df_tr, fit_cats=True)
        if df_va is not None and y_va is not None:
            X_va = self._prepare_features(df_va, fit_cats=False)
            self.model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                categorical_feature=self.cat_cols,
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
        else:
            self.model.fit(X_tr, y_tr, categorical_feature=self.cat_cols)
        return self

    def predict_ctr(self, df: pd.DataFrame) -> np.ndarray:
        X = self._prepare_features(df, fit_cats=False)
        return self.model.predict_proba(X)[:, 1]

    def evaluate_sto_ranking(self, click_events_df: pd.DataFrame) -> dict:
        """Tinh HitRate@1, HitRate@2 va MRR tren cac su kien click thuc te (Cong thuc 5.3)."""
        n_ev = len(click_events_df)
        slot_probs = np.zeros((n_ev, len(SLOTS)))
        for idx, slot_code in enumerate(SLOTS):
            tmp = click_events_df.copy()
            tmp["send_slot"] = slot_code
            slot_probs[:, idx] = self.predict_ctr(tmp)

        slot_to_idx = {s: i for i, s in enumerate(SLOTS)}
        true_idx = click_events_df["send_slot"].astype(str).map(slot_to_idx).values
        true_scores = slot_probs[np.arange(n_ev), true_idx][:, None]
        ranks = 1 + (slot_probs > true_scores).sum(axis=1)

        return {
            "hit_rate_1": float((ranks <= 1).mean()),
            "hit_rate_2": float((ranks <= 2).mean()),
            "mrr": float((1.0 / ranks).mean()),
        }
