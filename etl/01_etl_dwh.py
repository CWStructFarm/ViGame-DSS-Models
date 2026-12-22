"""
01_etl_dwh.py – ETL nạp bảng DCB_REG vào kho dữ liệu (Data Mart) dạng lược đồ hình sao (Kimball).

Extract  : đọc file DCB_REG (CSV nén gzip, trích từ MySQL)
Transform: làm sạch (loại test, trùng, chuẩn hoá nguồn), chuẩn hoá ứng dụng/sản phẩm, sinh khoá đại diện
Load     : ghi các bảng Dim_*, Fact_* vào DuckDB (dwh.duckdb) + tạo DDL cho các bảng nguồn chưa có dữ liệu
           (MT_QUEUE, USER_ACTIVITY_LOGS, CIC_TEMP) để thể hiện thiết kế đầy đủ.

Chạy (từ thư mục gốc kho): python etl/01_etl_dwh.py <đường_dẫn_DCB_REG.csv.gz> [out]
"""
import sys, re, time, json
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb

if len(sys.argv) < 2: sys.exit("Dùng: python etl/01_etl_dwh.py <DCB_REG...csv.gz> [out]")
SRC = sys.argv[1]
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "out"); OUT.mkdir(parents=True, exist_ok=True)
DB = OUT / "dwh.duckdb"
t0 = time.time()
log = {}

# ------------------------------------------------------------------ EXTRACT
raw = pd.read_csv(SRC, dtype=str)
log["extract_rows"] = len(raw)

# ------------------------------------------------------------------ TRANSFORM
df = raw; del raw
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
df["ts"] = pd.to_datetime(df["timestamp_str"].str[:14], format="%Y%m%d%H%M%S", errors="coerce")
# nguồn ghi nhận theo giá trị merchant gốc: 'Google' = hệ thống cũ, 'google' = hệ thống mới (từ 14/05/2026)
df["source_code"] = np.where(df["merchant"].eq("google"), "NEW", "LEGACY")
df["merchant"] = df["merchant"].str.lower()
is_test = (df["merchant"].eq("test_merchant")
           | df["product"].str.contains(r"^test-|^quang\s+test|do not block|com\.test\.app", case=False, na=False, regex=True)
           | df["amount"].le(1) | df["amount"].isna() | df["ts"].isna())
log["removed_test_or_invalid"] = int(is_test.sum())
df = df.loc[~is_test]
n0 = len(df); df = df.drop_duplicates(); log["removed_duplicates"] = n0 - len(df)
df["product"] = df["product"].fillna("<Không rõ>").str.strip()
# nguồn ghi nhận: hệ thống cũ (≤13/05/2026, merchant 'Google') / hệ thống mới
df = df.drop(columns=["type", "timestamp_str", "merchant"])

# --- Dim_Product / Dim_App: chuẩn hoá trên tập sản phẩm duy nhất
RULES = [
    (r"free fire max", "Free Fire MAX", "Garena", "Free Fire"),
    (r"free fire|^moco studios|^garena - ", "Free Fire", "Garena", "Free Fire"),
    (r"fc mobile", "FC Mobile VN", "Garena", "FC Mobile"),
    (r"fc online", "FC Online M", "Garena", "FC Online"),
    (r"delta f", "Delta Force", "Garena", "Delta Force"),
    (r"tiktok|bytedance", "TikTok", "Livestream/MXH", None),
    (r"bigo|poppo|sugo|tigo|starmaker|hago|meyo|dokichat|popup chat|timo chat|hapi group|heesay", "Livestream/Chat khác", "Livestream/MXH", None),
    (r"facebook|zalo|telegram|discord|viber|locket", "Mạng xã hội/Nhắn tin", "Livestream/MXH", None),
    (r"roblox", "Roblox", "Game khác", None),
    (r"candy crush|midasplayer", "Candy Crush", "Game khác", None),
    (r"zingplay|vnggames", "ZingPlay/VNG", "Game khác", None),
    (r"mobile legends|mobilealpha|mobile alpha", "Mobile Legends", "Game khác", None),
    (r"pubg", "PUBG Mobile", "Game khác", None),
    (r"google one", "Google One", "Dịch vụ số", None),
    (r"youtube|play pass|premium lite", "YouTube/Play Pass", "Dịch vụ số", None),
    (r"capcut|hypic|chatgpt|skywork|wps office|onedrive|spotify|zing mp3|warp|redfinger|ur browser|uc browser", "Ứng dụng tiện ích", "Dịch vụ số", None),
    (r"reelshort|dramawave", "Phim ngắn", "Dịch vụ số", None),
    (r"<không rõ>", "Không rõ", "Không rõ", None),
]
df["product"] = df["product"].astype("category")
prod = pd.DataFrame({"product_name_raw": df["product"].cat.categories})
prod["app_raw"] = prod.product_name_raw.str.split(" - ", n=1).str[0].str.strip()
prod["item_name"] = prod.product_name_raw.str.split(" - ", n=1).str[1].fillna("").str.strip()
prod["app_name"] = prod.app_raw; prod["app_group"] = "Khác"; prod["garena_game"] = None
low = prod.product_name_raw.str.lower(); done = pd.Series(False, index=prod.index)
for pat, app, grp, game in RULES:
    m = low.str.contains(pat, regex=True) & ~done
    prod.loc[m, ["app_name", "app_group", "garena_game"]] = [app, grp, game]; done |= m

def item_type(row):
    s = row.item_name.lower()
    if row.app_group != "Garena": return "N/A"
    if row.garena_game != "Free Fire": return "Vật phẩm game khác"
    if "level up" in s: return "Level Up"
    if any(k in s for k in ["membership", "weekly sub", "monthly", "evo access"]): return "Thẻ thành viên"
    if "airdrop" in s or s.startswith("special a"): return "Airdrop"
    if "diamond" in s: return "Kim cương"
    return "Khác"
prod["item_type"] = prod.apply(item_type, axis=1)
prod["is_garena"] = prod.app_group.eq("Garena")

dim_app = (prod[["app_name", "app_group", "garena_game", "is_garena"]].drop_duplicates("app_name")
           .sort_values(["app_group", "app_name"]).reset_index(drop=True))
dim_app.insert(0, "app_key", np.arange(1, len(dim_app) + 1))
prod = prod.merge(dim_app[["app_name", "app_key"]], on="app_name")
prod = prod.sort_values("product_name_raw").reset_index(drop=True)
prod.insert(0, "product_key", np.arange(1, len(prod) + 1))
dim_product = prod[["product_key", "product_name_raw", "item_name", "item_type", "app_key"]]

# map product -> key (theo thứ tự category)
pk = pd.Series(prod.product_key.values, index=prod.product_name_raw)
df["product_key"] = pk.reindex(df["product"].cat.categories).values[df["product"].cat.codes.values]
df["app_key"] = prod.set_index("product_key").app_key.reindex(df.product_key).values
df = df.drop(columns=["product"])

# --- Dim_Subscriber (SCD type 1 – thuộc tính tĩnh; thuộc tính biến động nằm ở Fact snapshot)
df["msisdn"] = df["msisdn"].astype("category")
subs = pd.DataFrame({"msisdn_hash": df["msisdn"].cat.categories})
subs.insert(0, "subscriber_key", np.arange(1, len(subs) + 1))
df["subscriber_key"] = df["msisdn"].cat.codes.values.astype(np.int32) + 1
g = df.groupby("subscriber_key")
subs["first_txn_ts"] = g.ts.min().values; subs["last_txn_ts"] = g.ts.max().values
subs["network"] = "VinaPhone"; subs["source_dataset"] = "DCB_REG"
df = df.drop(columns=["msisdn"])

# --- Dim_Date (lịch, gồm cờ ngày lễ VN 2026)
dates = pd.date_range("2026-01-01", "2026-12-31", freq="D")
HOL = {"2026-01-01": "Tết Dương lịch", "2026-04-26": "Giỗ Tổ Hùng Vương", "2026-04-30": "Giải phóng miền Nam",
       "2026-05-01": "Quốc tế Lao động", "2026-09-02": "Quốc khánh"}
for d in pd.date_range("2026-02-14", "2026-02-22"): HOL[str(d.date())] = "Tết Nguyên đán"
loaded_days = set(df.ts.dt.normalize().unique())
dim_date = pd.DataFrame({
    "date_key": dates.strftime("%Y%m%d").astype(int), "full_date": dates.date,
    "day_of_month": dates.day, "day_of_week": dates.dayofweek + 1,
    "day_name_vn": [["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật"][d] for d in dates.dayofweek],
    "is_weekend": dates.dayofweek >= 5, "week_of_year": dates.isocalendar().week.values.astype(int),
    "month": dates.month, "month_label": dates.strftime("%Y-%m"), "quarter": dates.quarter, "year": dates.year,
    "holiday_name": [HOL.get(str(d.date())) for d in dates],
})
dim_date["is_holiday"] = dim_date.holiday_name.notna()
dim_date["has_dcb_data"] = [d in loaded_days for d in dates]

# --- Dim_TimeSlot (giờ trong ngày + khung giờ được phép gửi SMS)
def slot(h, m=0):
    x = h * 60 + m
    if 8 * 60 <= x < 10 * 60: return "S1 08:00–09:59"
    if 10 * 60 <= x < 11 * 60 + 30: return "S2 10:00–11:29"
    if 13 * 60 + 30 <= x < 17 * 60: return "S3 13:30–16:59"
    if 17 * 60 <= x < 19 * 60 + 30: return "S4 17:00–19:29"
    if 19 * 60 + 30 <= x < 21 * 60 + 30: return "S5 19:30–21:29"
    return "Cấm gửi"
dim_time = pd.DataFrame([(h * 100 + m, h, m, slot(h, m)) for h in range(24) for m in (0, 30)],
                        columns=["time_key", "hour", "half_hour_start_min", "sms_slot"])
dim_time["is_sms_allowed"] = dim_time.sms_slot.ne("Cấm gửi")
dim_time["day_part"] = pd.cut(dim_time.hour, [-1, 5, 10, 13, 17, 21, 23],
                              labels=["Đêm", "Sáng", "Trưa", "Chiều", "Tối", "Khuya"]).astype(str)

# --- Dim_Source
dim_source = pd.DataFrame({"source_key": [1, 2], "source_code": ["LEGACY", "NEW"],
                           "description": ["Hệ thống ghi nhận cũ (merchant='Google', đến 13/05/2026)",
                                           "Hệ thống ghi nhận mới (merchant='google', từ 14/05/2026; product cắt 40 ký tự)"]})
df["source_key"] = np.where(df.source_code.eq("LEGACY"), 1, 2).astype(np.int8)

# --- Fact_DCB_Transaction (grain: 1 lần trừ tiền thuê bao)
df["date_key"] = (df.ts.dt.year * 10000 + df.ts.dt.month * 100 + df.ts.dt.day).astype(np.int32)
df["time_key"] = (df.ts.dt.hour * 100 + (df.ts.dt.minute >= 30) * 30).astype(np.int16)
df = df.sort_values("ts").reset_index(drop=True)
fact = pd.DataFrame({
    "txn_key": np.arange(1, len(df) + 1, dtype=np.int64), "date_key": df.date_key, "time_key": df.time_key,
    "subscriber_key": df.subscriber_key, "product_key": df.product_key.astype(np.int32),
    "app_key": df.app_key.astype(np.int16), "source_key": df.source_key,
    "txn_ts": df.ts, "amount_vnd": df.amount.round(1),
})
log["fact_rows"] = len(fact)

# ------------------------------------------------------------------ LOAD
if DB.exists(): DB.unlink()
con = duckdb.connect(str(DB))
for name, t in [("dim_date", dim_date), ("dim_time_slot", dim_time), ("dim_app", dim_app),
                ("dim_product", dim_product), ("dim_subscriber", subs), ("dim_source", dim_source),
                ("fact_dcb_transaction", fact)]:
    con.register("tmp", t); con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp"); con.unregister("tmp")

# Fact periodic snapshot theo tháng (aggregate fact)
con.execute("""
CREATE TABLE fact_subscriber_month AS
SELECT d.month_label, f.subscriber_key,
       COUNT(*)                                        AS n_txn,
       SUM(f.amount_vnd)                               AS amount_vnd,
       SUM(CASE WHEN a.is_garena THEN 1 ELSE 0 END)    AS garena_n_txn,
       SUM(CASE WHEN a.is_garena THEN f.amount_vnd ELSE 0 END) AS garena_amount_vnd,
       COUNT(DISTINCT f.date_key)                      AS n_active_days,
       COUNT(DISTINCT f.app_key)                       AS n_apps
FROM fact_dcb_transaction f
JOIN dim_date d USING (date_key)
JOIN dim_app  a USING (app_key)
GROUP BY 1, 2
""")

# DDL các bảng thuộc nguồn chưa có dữ liệu (thiết kế đích) – để đồng bộ bus matrix
con.execute("""
CREATE TABLE dim_campaign (            -- từ CIC_TEMP
  campaign_key INTEGER PRIMARY KEY, campaign_id VARCHAR, client_campaign_code VARCHAR, sms_code VARCHAR,
  lead_code VARCHAR, target_segment VARCHAR, content_template VARCHAR, denomination_vnd INTEGER,
  start_date DATE, end_date DATE, approved_by VARCHAR);
CREATE TABLE fact_sms_sent (           -- từ MT_QUEUE (grain: 1 SMS gửi thành công)
  sms_key BIGINT PRIMARY KEY, date_key INTEGER, time_key SMALLINT, subscriber_key INTEGER,
  campaign_key INTEGER, sms_code VARCHAR, charset SMALLINT, create_time TIMESTAMP);
CREATE TABLE fact_web_event (          -- từ USER_ACTIVITY_LOGS (grain: 1 sự kiện trên landing page)
  event_key BIGINT PRIMARY KEY, date_key INTEGER, time_key SMALLINT, subscriber_key INTEGER,
  campaign_key INTEGER, product_key INTEGER, session_id VARCHAR, transaction_id VARCHAR, event_sequence SMALLINT,
  event_type VARCHAR, event_name VARCHAR, event_time TIMESTAMP, received_at TIMESTAMP);
CREATE TABLE fact_campaign_funnel (    -- accumulating snapshot: SMS → click → chọn gói → thanh toán
  subscriber_key INTEGER, campaign_key INTEGER, date_key INTEGER, product_key INTEGER, sms_sent_ts TIMESTAMP, first_click_ts TIMESTAMP,
  product_select_ts TIMESTAMP, payment_success_ts TIMESTAMP, order_amount_vnd DOUBLE, is_control_group BOOLEAN);
""")

# Lược đồ hợp nhất cho bảng đầu ra (mô hình + tri thức) và view phễu cho phân hệ mô hình
from luoc_do import hop_nhat
log["luoc_do"] = hop_nhat(con)

summary = {k: con.execute(f"SELECT COUNT(*) FROM {k}").fetchone()[0] for k in
           ["dim_date", "dim_time_slot", "dim_app", "dim_product", "dim_subscriber", "dim_source",
            "fact_dcb_transaction", "fact_subscriber_month"]}
log["tables"] = summary; log["seconds"] = round(time.time() - t0, 1)
con.close()
json.dump(log, open(OUT / "etl_log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
print(json.dumps(log, ensure_ascii=False, indent=2, default=str))
