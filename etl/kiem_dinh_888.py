"""kiem_dinh_888.py – Kiểm định giá trị gia tăng của 17 biến 888 đối với M1 (mục 5.1 của báo cáo).

    python etl/kiem_dinh_888.py            # đọc bảng đặc trưng trong data/processed/, chạy khoảng 1–2 phút

Huấn luyện M1 có / không có 888 với 5 hạt giống, lấy trung bình điểm dự báo, rồi bootstrap ghép cặp (500 lần) trên
tập kiểm định để có khoảng tin cậy 95% của mức chênh AUC, theo từng nhóm thuê bao. Hạt giống 42 cho đúng kết quả
của "python etl/dac_trung.py --ablation". Chỉ đọc dữ liệu, không ghi vào kho.
"""
import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata
D = sys.argv[1] if len(sys.argv) > 1 else "data/processed"; Y = "label_buy_garena_30d"; t0 = time.time()
tr = pd.read_parquet(f"{D}/dac_trung_train_2026-07-12.parquet"); va = pd.read_parquet(f"{D}/dac_trung_valid_2026-08-11.parquet")
full = [c for c in tr.columns if c not in ("subscriber_key", Y)]
base = [c for c in full if not c.startswith("t888_") and c != "has_888"]
ytr, y = tr[Y].values.astype(int), va[Y].values.astype(int)
def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
P = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.8, n_estimators=600, verbose=-1, n_jobs=2)
nhom = {"toàn tập": np.ones(len(y), bool), "chưa mua Garena": (va.ever_garena == 0).values,
        "chưa mua Garena & có 888": ((va.ever_garena == 0) & (va.has_888 == 1)).values,
        "đã mua Garena": (va.ever_garena == 1).values}
S = {"base": [], "full": []}; rows = []
for seed in [42, 1, 2, 3, 4]:
    idx = np.random.default_rng(0 if seed == 42 else seed).random(len(tr)) < 0.9
    for k, cols in [("base", base), ("full", full)]:
        m = lgb.LGBMClassifier(**P, random_state=seed).fit(tr.loc[idx, cols], ytr[idx], eval_set=[(tr.loc[~idx, cols], ytr[~idx])],
              eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
        S[k].append(m.predict_proba(va[cols])[:, 1])
    for g, mk in nhom.items():
        rows.append((seed, g, auc(y[mk], S["base"][-1][mk]), auc(y[mk], S["full"][-1][mk])))
    print(f"seed {seed} xong ({time.time()-t0:.0f} s)", flush=True)
R = pd.DataFrame(rows, columns=["seed", "nhom", "DCB", "DCB+888"]); R["chenh"] = R["DCB+888"] - R["DCB"]
print(R.round(4).to_string(index=False))
b, f = np.mean(S["base"], 0), np.mean(S["full"], 0); rng = np.random.default_rng(7)
print("\nBootstrap ghép cặp (500 lần, điểm trung bình 5 hạt giống):")
for g, mk in nhom.items():
    yy, bb, ff = y[mk], b[mk], f[mk]; n = len(yy); d = []
    for _ in range(500):
        i = rng.integers(0, n, n); d.append(auc(yy[i], ff[i]) - auc(yy[i], bb[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{g:26s} n={n:7,} mua={yy.sum():6,} | DCB {auc(yy,bb):.4f} | +888 {auc(yy,ff):.4f} | chênh {auc(yy,ff)-auc(yy,bb):+.4f} [KTC 95%: {lo:+.4f}; {hi:+.4f}]", flush=True)
print(f"({time.time()-t0:.0f} s)")
