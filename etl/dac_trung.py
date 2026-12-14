"""dac_trung.py – Bảng đặc trưng (vùng đệm giữa phân hệ dữ liệu và phân hệ mô hình).

    python etl/dac_trung.py --export     # xuất bảng đặc trưng 3 mốc T0 + từ điển đặc trưng để bàn giao cho Trung
    python etl/dac_trung.py --ablation   # so sánh M1 có / không có đặc trưng 888 (AUC, PR-AUC, Lift@5%)

Mọi biến chỉ dùng giao dịch TRƯỚC T0 (cửa sổ 90 ngày); nhãn = mua Garena trong 30 ngày SAU T0.
"""
import sys, json, time
import numpy as np, pandas as pd
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # chạy từ thư mục gốc kho
from src.data import vigame_data as vd

T_TRAIN, T_VALID, T_SCORE = "2026-07-12", "2026-08-11", "2026-09-10"
OBS, HORIZON = 90, 30

FEATURE_DICT = [  # (tên, nhóm, mô tả, xử lý khi thiếu)
    ("n_txn_90d", "RFM", "Số giao dịch DCB trong 90 ngày", "0"),
    ("amt_90d", "RFM", "Tổng chi DCB 90 ngày (VNĐ)", "0"),
    ("avg_amt_90d", "RFM", "Giá trị trung bình mỗi giao dịch 90 ngày", "—"),
    ("n_active_days_90d", "RFM", "Số ngày có giao dịch trong 90 ngày", "0"),
    ("n_apps_90d", "RFM", "Số ứng dụng khác nhau đã chi tiền", "0"),
    ("recency_d", "RFM", "Số ngày từ giao dịch gần nhất đến T0", "—"),
    ("n_txn_30d", "RFM", "Số giao dịch 30 ngày gần nhất", "0"),
    ("tenure_d", "RFM", "Thâm niên: số ngày từ giao dịch đầu tiên", "—"),
    ("trend_30_90", "RFM", "Xu hướng: n_txn_30d ÷ (n_txn_90d/3); >1 là đang tăng", "—"),
    ("night_share", "Thời gian", "Tỉ trọng giao dịch 22h–6h", "—"),
    ("weekend_share", "Thời gian", "Tỉ trọng giao dịch T7–CN", "—"),
    ("live_social_n_90d", "Danh mục", "Số giao dịch livestream/MXH", "0"),
    ("other_game_n_90d", "Danh mục", "Số giao dịch game ngoài Garena", "0"),
    ("digital_n_90d", "Danh mục", "Số giao dịch dịch vụ số", "0"),
    ("g_n_90d", "Garena", "Số lần mua Garena 90 ngày", "0"),
    ("g_amt_90d", "Garena", "Chi Garena 90 ngày", "0"),
    ("g_n_30d", "Garena", "Số lần mua Garena 30 ngày", "0"),
    ("g_amt_30d", "Garena", "Chi Garena 30 ngày", "0"),
    ("g_recency_d", "Garena", "Số ngày từ lần mua Garena gần nhất", "365"),
    ("g_n_all", "Garena", "Số lần mua Garena toàn lịch sử", "0"),
    ("g_months_active", "Garena", "Số tháng có mua Garena", "0"),
    ("g_gap_median", "Garena", "Chu kỳ mua lại trung vị (ngày)", "—"),
    ("g_days_since_vs_gap", "Garena", "g_recency_d ÷ g_gap_median; >1 là đã quá hạn mua lại", "—"),
    ("g_evening_share", "Garena", "Tỉ trọng mua Garena 17h–21h", "—"),
    ("g_share_amt_90d", "Garena", "Tỉ trọng chi Garena trong tổng chi 90 ngày", "—"),
    ("ever_garena", "Garena", "1 nếu từng mua Garena", "—"),
    ("ff_levelup_n", "Vật phẩm", "Số lần mua Level Up (Free Fire)", "0"),
    ("ff_diamond_n", "Vật phẩm", "Số lần mua kim cương", "0"),
    ("ff_member_n", "Vật phẩm", "Số lần mua thẻ thành viên", "0"),
    ("ff_airdrop_n", "Vật phẩm", "Số lần mua Airdrop", "0"),
    ("fc_mobile_n", "Vật phẩm", "Số lần mua FC Mobile", "0"),
]


def load_888():
    if not vd.exists("src888"):
        return None
    f = vd.read("src888").set_index("subscriber_key")
    return f[[c for c in f.columns if c.startswith("t888_")]]


def build(tx, T0, f888=None, with_label=True):
    T0 = pd.Timestamp(T0)
    tx_date = tx.ts.dt.normalize(); hour = tx.ts.dt.hour; dow = tx.ts.dt.dayofweek
    tx = tx.assign(date=tx_date, hour=hour, dow=dow)
    hist = tx[tx.ts < T0]; obs = hist[hist.ts >= T0 - pd.Timedelta(days=OBS)]
    o = obs.groupby("sk"); X = pd.DataFrame(index=o.size().index)
    X["n_txn_90d"] = o.size(); X["amt_90d"] = o.amt.sum(); X["avg_amt_90d"] = o.amt.mean()
    X["n_active_days_90d"] = o.date.nunique(); X["n_apps_90d"] = o.app_name.nunique()
    X["recency_d"] = (T0 - o.ts.max()).dt.days
    X["n_txn_30d"] = obs[obs.ts >= T0 - pd.Timedelta(days=30)].groupby("sk").size()
    X["tenure_d"] = (T0 - hist.groupby("sk").ts.min()).dt.days
    X["night_share"] = obs.assign(v=(obs.hour >= 22) | (obs.hour < 6)).groupby("sk").v.mean()
    X["weekend_share"] = obs.assign(v=obs.dow >= 5).groupby("sk").v.mean()
    for grp, col in [("Livestream/MXH", "live_social_n_90d"), ("Game khác", "other_game_n_90d"), ("Dịch vụ số", "digital_n_90d")]:
        X[col] = obs[obs.app_group == grp].groupby("sk").size()
    go = obs[obs.is_garena]; gh = hist[hist.is_garena]; gg = go.groupby("sk")
    X["g_n_90d"] = gg.size(); X["g_amt_90d"] = gg.amt.sum()
    X["g_n_30d"] = go[go.ts >= T0 - pd.Timedelta(days=30)].groupby("sk").size()
    X["g_amt_30d"] = go[go.ts >= T0 - pd.Timedelta(days=30)].groupby("sk").amt.sum()
    X["g_recency_d"] = (T0 - gh.groupby("sk").ts.max()).dt.days
    X["g_n_all"] = gh.groupby("sk").size()
    X["g_months_active"] = gh.assign(m=gh.ts.dt.to_period("M")).groupby("sk").m.nunique()
    gd = gh[["sk", "date"]].drop_duplicates().sort_values(["sk", "date"])
    gd["gap"] = gd.groupby("sk").date.diff().dt.days
    X["g_gap_median"] = gd.groupby("sk").gap.median()
    X["g_days_since_vs_gap"] = X.g_recency_d / X.g_gap_median
    for it, col in [("Level Up", "ff_levelup_n"), ("Kim cương", "ff_diamond_n"), ("Thẻ thành viên", "ff_member_n"), ("Airdrop", "ff_airdrop_n")]:
        X[col] = go[go.item_type == it].groupby("sk").size()
    X["fc_mobile_n"] = go[go.garena_game == "FC Mobile"].groupby("sk").size()
    X["g_evening_share"] = go.assign(v=go.hour.between(17, 21)).groupby("sk").v.mean()
    X = X.reindex(o.size().index)
    zero = [c for c in X.columns if c.endswith(("_n", "_90d", "_30d", "_all", "_active")) and c != "recency_d"]
    X[zero] = X[zero].fillna(0)
    X["g_recency_d"] = X.g_recency_d.fillna(365); X["ever_garena"] = (X.g_n_all > 0).astype(int)
    X["g_share_amt_90d"] = X.g_amt_90d / X.amt_90d
    X["trend_30_90"] = X.n_txn_30d / (X.n_txn_90d / 3)
    if f888 is not None:
        X = X.join(f888, how="left"); X["has_888"] = X.t888_n_txn.notna().astype(int)
    X = X.astype(float); X.index.name = "subscriber_key"
    if not with_label: return X, None
    lab = tx[(tx.ts >= T0) & (tx.ts < T0 + pd.Timedelta(days=HORIZON)) & tx.is_garena]
    return X, X.index.isin(lab.sk.unique()).astype(int)


def export():
    tx = vd.load_transactions(); f888 = load_888()
    for name, T0, lab in [("train", T_TRAIN, True), ("valid", T_VALID, True), ("score", T_SCORE, False)]:
        X, y = build(tx, T0, f888, lab)
        if lab: X["label_buy_garena_30d"] = y
        X.reset_index().to_parquet(f"data/processed/dac_trung_{name}_{T0}.parquet", index=False)
        print(f"{name}: {X.shape} -> dac_trung_{name}_{T0}.parquet")
    vd.subscriber_map().to_parquet("data/processed/ma_thue_bao.parquet", index=False)
    print("Bảng ánh xạ subscriber_key <-> msisdn_hash: ma_thue_bao.parquet")
    rows = FEATURE_DICT + ([(c, "888", "Đặc trưng hồ sơ 888 (2022–2024)", "NaN = không có lịch sử 888")
                             for c in f888.columns] + [("has_888", "888", "1 nếu có lịch sử 888", "—")] if f888 is not None else [])
    pd.DataFrame(rows, columns=["ten_bien", "nhom", "mo_ta", "khi_thieu"]).to_csv("tu_dien_dac_trung.csv", index=False, encoding="utf-8-sig")
    print("Từ điển: tu_dien_dac_trung.csv ·", len(rows), "biến")


def ablation():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, average_precision_score
    tx = vd.load_transactions(); f888 = load_888()
    if f888 is None: sys.exit("Chưa có bảng src_888 – chạy gom_888.py trước.")
    Xtr, ytr = build(tx, T_TRAIN, f888); Xva, yva = build(tx, T_VALID, f888)
    base = [c for c in Xtr.columns if not c.startswith("t888_") and c != "has_888"]
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, n_estimators=600, verbose=-1, random_state=42)
    idx = np.random.default_rng(0).random(len(Xtr)) < 0.9
    rows = []
    for name, cols in [("Chỉ DCB", base), ("DCB + 888", list(Xtr.columns))]:
        m = lgb.LGBMClassifier(**params).fit(Xtr.loc[idx, cols], ytr[idx], eval_set=[(Xtr.loc[~idx, cols], ytr[~idx])],
                                             eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
        s = m.predict_proba(Xva[cols])[:, 1]; top = np.argsort(-s)[:int(0.05 * len(s))]
        rows.append({"bo_dac_trung": name, "so_bien": len(cols), "AUC": roc_auc_score(yva, s),
                     "PR_AUC": average_precision_score(yva, s), "Lift@5%": yva[top].mean() / yva.mean()})
        for grp, msk in [("chưa từng mua Garena", Xva.ever_garena == 0)]:
            rows[-1][f"AUC ({grp})"] = roc_auc_score(yva[msk.values], s[msk.values])
    r = pd.DataFrame(rows).set_index("bo_dac_trung").round(4); print(r.to_string())
    print(f"\nTỉ lệ thuê bao kiểm định có lịch sử 888: {Xva.has_888.mean():.1%}")
    r.to_csv("so_sanh_888.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    t = time.time()
    {"--export": export, "--ablation": ablation}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
    print(f"({time.time()-t:.0f} s)")
