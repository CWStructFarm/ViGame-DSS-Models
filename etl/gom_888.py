"""gom_888.py – Gom dữ liệu 888 (lịch sử mua data tốc độ cao chơi game) thành đặc trưng 1 dòng/thuê bao.

Bước 1 – xem cấu trúc tệp (chưa biết tên cột):
    python etl/gom_888.py --peek GAME_BUNDLE_ALL_DETAIL_ALL.csv.gz
Bước 2 – sửa COLS bên dưới cho khớp tên cột thật, rồi chạy:
    python etl/gom_888.py GAME_BUNDLE_ALL_DETAIL_ALL.csv.gz
Đầu ra: bảng src_888 trong kho + tệp src_888.csv.gz + báo cáo độ phủ (bao nhiêu thuê bao DCB có trong 888).

Đọc theo từng khối (chunk) nên chạy được tệp vài GB trên máy cá nhân. Dữ liệu 888 thuộc 2022–2024, cũ hơn DCB,
nên đặc trưng mang tính HỒ SƠ DÀI HẠN (đã từng chơi, chi bao nhiêu, bao lâu) chứ không phải độ gần.
"""
import sys, time, argparse
import numpy as np, pandas as pd
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # chạy từ thư mục gốc kho
from src.data import vigame_data as vd

# ---- SỬA CHO KHỚP TÊN CỘT THẬT (xem bằng --peek) ----
COLS = {                         # đã đặt sẵn theo cấu trúc tệp GAME_BUNDLE_ALL_DETAIL_ALL.csv.gz
    "msisdn": "MSISDN",          # thuê bao (đã băm, cùng kiểu DCB_REG)
    "time": "CREATE_TIME",       # thời điểm giao dịch, dạng 01-03-2021 10:27:05 (ngày-tháng-năm)
    "amount": "PRICE",           # giá gói
    "package": "GAME_CODE",      # mã game (M37, ...) -> số game khác nhau đã mua gói
    "status": "IS_REJECT",       # 0 = trừ tiền thành công, 1 = thất bại (TIMEOUT, ...)
}
SUCCESS_VALUE = "0"
GARENA_GAMES = {"FF": "ff", "LQ": "lq"}   # mã game 888 thuộc Garena: Free Fire, Liên Quân              # giá trị cột status ứng với giao dịch thành công
SEP = ","                        # dấu phân cách cột: "," hoặc ";" hoặc "|" hoặc "\t"
TIME_FORMAT = "%d-%m-%Y %H:%M:%S"  # None = tự nhận dạng (dễ nhầm ngày/tháng)
CHUNK = 2_000_000


def peek(path):
    import gzip
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        print("Dòng đầu tiên (nguyên văn):", f.readline().strip()[:300])
    d = pd.read_csv(path, nrows=20, dtype=str, sep=SEP)
    if d.shape[1] == 1:
        print("CHÚ Ý: chỉ đọc được 1 cột -> tệp dùng dấu phân cách khác. Sửa SEP trong gom_888.py rồi chạy lại --peek.")
    print("Các cột:", list(d.columns)); print(d.head(5).to_string())
    print("\n-> Sửa COLS trong gom_888.py rồi chạy lại không có --peek.")


def run(path):
    t0 = time.time(); c = COLS
    use = [v for v in c.values() if v]
    parts, months, pkgs, att, n_rows = [], [], [], [], 0
    vc_price, vc_game = [], []
    for ch in pd.read_csv(path, usecols=use, dtype=str, chunksize=CHUNK, sep=SEP):
        n_rows += len(ch)
        ch["ts"] = pd.to_datetime(ch[c["time"]], format=TIME_FORMAT, errors="coerce")
        ch = ch.dropna(subset=["ts", c["msisdn"]])
        if c.get("status"):                       # lượt thử mua (kể cả thất bại) – tín hiệu có nhu cầu
            att.append(ch.groupby(c["msisdn"]).size())
            ch = ch[pd.to_numeric(ch[c["status"]], errors="coerce") == float(SUCCESS_VALUE)]
        ch["amt"] = pd.to_numeric(ch[c["amount"]], errors="coerce").fillna(0) if c["amount"] else 0.0
        h = ch.ts.dt.hour
        ch["ev"] = ((h >= 17) & (h <= 21)).astype(np.int32); ch["ni"] = ((h >= 22) | (h < 6)).astype(np.int32)
        ch["we"] = (ch.ts.dt.dayofweek >= 5).astype(np.int32)
        gcode = ch[c["package"]].astype(str).str.strip().str.upper() if c["package"] else pd.Series("", index=ch.index)
        for code, nm in GARENA_GAMES.items():
            ch["g_" + nm] = (gcode == code).astype(np.int32)
        g = ch.groupby(c["msisdn"])
        parts.append(pd.DataFrame({
            "n": g.size(), "amt": g.amt.sum(), "first": g.ts.min(), "last": g.ts.max(),
            "n_evening": g.ev.sum(), "n_night": g.ni.sum(), "n_weekend": g.we.sum(),
            **{"g_" + nm: g["g_" + nm].sum() for nm in GARENA_GAMES.values()}}))
        months.append(ch[[c["msisdn"]]].assign(m=ch.ts.dt.to_period("M")).drop_duplicates())
        if c["amount"]: vc_price.append(ch[c["amount"]].value_counts())
        if c["package"]: vc_game.append(ch[c["package"]].value_counts())
        if c["package"]: pkgs.append(ch[[c["msisdn"], c["package"]]].drop_duplicates())
        print(f"  đã đọc {n_rows:,} dòng ({time.time()-t0:.0f} s)", flush=True)

    # gộp các khối (tổng/đếm cộng dồn; min/max lấy cực trị)
    if not sum(len(p) for p in parts):
        sys.exit("Không có giao dịch thành công nào – kiểm tra COLS, TIME_FORMAT và SUCCESS_VALUE.")
    P = pd.concat(parts).groupby(level=0).agg(n=("n", "sum"), amt=("amt", "sum"), first=("first", "min"),
                                               last=("last", "max"), n_evening=("n_evening", "sum"),
                                               n_night=("n_night", "sum"), n_weekend=("n_weekend", "sum"),
                                               **{"g_" + nm: ("g_" + nm, "sum") for nm in GARENA_GAMES.values()})
    snap = P["last"].max().normalize()
    F = pd.DataFrame(index=P.index)
    F["t888_n_txn"] = P.n
    F["t888_amt_total"] = P.amt
    F["t888_avg_amt"] = P.amt / P.n
    F["t888_tenure_d"] = (P["last"] - P["first"]).dt.days
    F["t888_days_since_last"] = (snap - P["last"].dt.normalize()).dt.days
    F["t888_months_active"] = pd.concat(months).drop_duplicates().groupby(c["msisdn"]).size()
    F["t888_txn_per_month"] = F.t888_n_txn / F.t888_months_active
    F["t888_evening_share"] = P.n_evening / P.n
    F["t888_night_share"] = P.n_night / P.n
    F["t888_weekend_share"] = P.n_weekend / P.n
    for nm in GARENA_GAMES.values():                       # gói data chơi game Garena: tín hiệu gần nhất với nhu cầu nạp thẻ
        F[f"t888_{nm}_n"] = P["g_" + nm]
    F["t888_garena_share"] = sum(P["g_" + nm] for nm in GARENA_GAMES.values()) / P.n
    if att:
        A = pd.concat(att).groupby(level=0).sum()
        F = F.reindex(F.index.union(A.index))
        F["t888_n_attempts"] = A.reindex(F.index)
        F["t888_n_txn"] = F.t888_n_txn.fillna(0)
        F["t888_success_rate"] = F.t888_n_txn / F.t888_n_attempts
    if pkgs: F["t888_n_games"] = pd.concat(pkgs).drop_duplicates().groupby(c["msisdn"]).size()
    F.index.name = "msisdn_hash"; F = F.reset_index()

    # nối khoá thuê bao của kho; giữ cả thuê bao 888 không có trong DCB (tập mở rộng, khởi động lạnh)
    m = vd.subscriber_map()
    F = F.merge(m, on="msisdn_hash", how="left")
    F["in_dcb"] = F.subscriber_key.notna()
    F["snapshot_date"] = snap
    n_dcb = len(m); n_match = int(F.in_dcb.sum())
    n_ok = int(P.n.sum()); n_try = int(A.sum()) if att else n_ok
    print(f"\n888: {n_rows:,} dòng đọc được · {n_try:,} lượt thử mua · {n_ok:,} giao dịch thành công ({n_ok/max(n_try,1):.1%})")
    print(f"Thời gian: {P['first'].min():%d/%m/%Y} – {P['last'].max():%d/%m/%Y} · {len(F):,} thuê bao")
    if vc_price: print("Giá phổ biến (giá: số giao dịch):", pd.concat(vc_price).groupby(level=0).sum().nlargest(6).to_dict())
    if vc_game: print("Mã game phổ biến:", pd.concat(vc_game).groupby(level=0).sum().nlargest(8).to_dict())
    print(f"Độ phủ: {n_match:,}/{n_dcb:,} thuê bao DCB có lịch sử 888 ({n_match/n_dcb:.1%}); "
          f"{len(F)-n_match:,} thuê bao chỉ có trong 888 (tập khách mới tiềm năng)")
    if n_match == 0:
        print("CẢNH BÁO: không ghép được thuê bao nào – kiểm tra 888 có băm MSISDN cùng kiểu DCB_REG không.")
    F.to_csv("src_888.csv.gz", index=False, compression="gzip")
    K = F[F.in_dcb].drop(columns="in_dcb").astype({"subscriber_key": "int64"})
    print("Ghi kho src_888:", vd.write(K, "src888"), "dòng · tệp src_888.csv.gz")
    print(F.describe().T.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("path"); ap.add_argument("--peek", action="store_true")
    a = ap.parse_args()
    peek(a.path) if a.peek else run(a.path)
