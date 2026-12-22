"""xuat_cho_giao_dien.py – Đóng gói dữ liệu cho phân hệ giao diện (dashboard + đề xuất tập bắn).

    python ui_export/xuat_cho_giao_dien.py [--version N]   # tạo thư mục out/GiaoDien/ (mặc định: phiên bản mới nhất) để gửi người làm giao diện

Chạy từ thư mục gốc kho, sau knowledge/ap_luat_tap_ban.py (cần out/nhat_ky_ap_luat.json).

Đầu ra (thư mục out/GiaoDien/):
    giao_dien.duckdb   – kho thu gọn: các bảng giao diện cần + view dựng sẵn cho từng màn hình
    tap_ban_xuat.csv   – đầu ra "API" tập bắn: thuê bao (đã băm) · ngày · giờ · mẫu tin · mệnh giá · lượt · luật
    tu_dien_luat.csv   – 30 luật + ý nghĩa, để hiển thị lời giải thích
Chạy lại script này mỗi khi tập bắn / dữ liệu chiến dịch thay đổi.
"""
import json, os
from pathlib import Path
import pandas as pd, duckdb
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # chạy từ thư mục gốc kho
from src.data import vigame_data as vd

OUT = Path("out/GiaoDien"); OUT.mkdir(parents=True, exist_ok=True)
DB = OUT / "giao_dien.duckdb"
KB = json.load(open(Path(__file__).resolve().parents[1] / "knowledge" / "knowledge_base.json", encoding="utf-8"))

# ---------- 1. Bảng lấy từ kho ----------
tables = {
    "dim_date": vd.read("date"), "dim_time_slot": vd.read("time"), "dim_campaign": vd.read("campaign"),
    "dim_version": vd.read("version"), "fact_sms_sent": vd.read("sms"), "fact_campaign_funnel": vd.read("funnel"),
    "fact_web_event": vd.read("web"), "fact_send_plan": vd.read("plan"), "fact_propensity_score": vd.read("score"),
    "thue_bao": vd.subscriber_map(),
}
for col, val in [("source", "mo_hinh"), ("ev", None), ("is_control_group", 0)]:   # bản cũ thiếu các cột này
    if col not in tables["fact_send_plan"]: tables["fact_send_plan"][col] = val

# Chỉ lấy phiên bản tập bắn mới nhất (--version để chọn khác); tách nhóm đối chứng (không gửi tin)
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument("--version", type=int, default=None)
_plan = tables["fact_send_plan"]
VER = _ap.parse_args().version or int(_plan.version_key.max())
_plan = _plan[_plan.version_key == VER]
_dc = _plan.is_control_group.fillna(0).astype(int).eq(1)
tables["doi_chung"] = _plan.loc[_dc, ["subscriber_key", "routing_branch"] if "routing_branch" in _plan else ["subscriber_key"]]
tables["fact_send_plan"] = _plan[~_dc]
# Điểm: cùng phiên bản nếu có, không thì phiên bản mới nhất có điểm; tính tầng nếu bước 3 chưa ghi
_sc = tables["fact_propensity_score"]
_v_sc = VER if (_sc.version_key == VER).any() else int(_sc.version_key.max())
_sc = _sc[_sc.version_key == _v_sc].copy()
if "tier" not in _sc or _sc.tier.isna().any():
    _tier = pd.cut(_sc.p_buy_30d, [-1, 0.08, 0.2, 0.4, 1.01], right=False, labels=["D", "C", "B", "A"]).astype(str)
    _sc["tier"] = _sc["tier"].fillna(_tier) if "tier" in _sc else _tier
tables["fact_propensity_score"] = _sc
print(f"Tập bắn version_key = {VER} ({len(tables['fact_send_plan']):,} tin, {int(_dc.sum()):,} đối chứng) · "
      f"điểm version_key = {_v_sc}")

# ---------- 2. Từ điển luật ----------
def cond(r):
    return " VÀ ".join(f"{a} {o} {b}" for a, o, b in r["if"]) or "(mặc định khi không luật nào khớp)"
rules = [{"ma_luat": r["id"], "nhom": r["group"], "ten_nhom": KB["groups"][r["group"]]["name"],
          "che_do_nhom": KB["groups"][r["group"]]["mode"], "uu_tien": r["priority"], "dieu_kien": cond(r),
          "ket_luan": ", ".join(f"{k} = {v}" for k, v in r["then"].items()), "nguon": r.get("source", "")}
         for r in KB["rules"]]
rules.append({"ma_luat": "MODEL", "nhom": "M", "ten_nhom": "Phân hệ mô hình", "che_do_nhom": "-", "uu_tien": 0,
              "dieu_kien": "Phương án có trong bảng xếp hạng của mô hình", "ket_luan": "được đề xuất gửi", "nguon": "M1/CTR"})
tables["tu_dien_luat"] = pd.DataFrame(rules)

# ---------- 3. Nhật ký áp luật (phẳng hoá thành khoá – giá trị) ----------
nk = []
if os.path.exists("out/nhat_ky_ap_luat.json"):
    for k, v in json.load(open("out/nhat_ky_ap_luat.json", encoding="utf-8")).items():
        if isinstance(v, dict): nk += [{"chi_so": f"{k}: {kk}", "gia_tri": vv} for kk, vv in v.items()]
        else: nk.append({"chi_so": k, "gia_tri": v})
tables["nhat_ky_ap_luat"] = pd.DataFrame(nk or [{"chi_so": "chưa chạy ap_luat_tap_ban.py", "gia_tri": None}])

# ---------- 4. Dữ liệu cho màn hình what-if (theo báo cáo, mục 5.2) ----------
tables["ahp_trong_so"] = pd.DataFrame([
    ("C1", "Doanh thu kỳ vọng (triệu đ)", "lợi ích", 0.408), ("C2", "Tỉ lệ trúng (%)", "lợi ích", 0.251),
    ("C3", "SMS tới người không mua (mức làm phiền)", "chi phí", 0.145), ("C4", "Độ phức tạp triển khai (1–5)", "chi phí", 0.064),
    ("C5", "Khả năng giải thích để phê duyệt (1–5)", "lợi ích", 0.132)], columns=["ma", "tieu_chi", "loai", "trong_so"])
tables["phuong_an_tieu_chi"] = pd.DataFrame([
    ("PA0 – Đại trà", 19.3, 19.3, 13.9, 51664, 1, 5), ("PA1 – Luật recency", 65.8, 65.8, 39.6, 36255, 2, 5),
    ("PA2 – Propensity", 70.3, 70.3, 41.3, 35247, 4, 3), ("PA3 – Đề xuất", 91.8, 75.8, 38.8, 36745, 5, 4)],
    columns=["phuong_an", "C1", "C1_khong_ca_nhan_hoa", "C2", "C3", "C4", "C5"])
tables["kich_ban_theta"] = pd.DataFrame([            # hệ số nhân EV hiện tại (θ = 5%, ngụ ý 1,44% người nhận mua)
    ("Chưa hiệu chỉnh (θ = 5%)", 1.44, 1.0), ("Thấp: CTR 0,25% × thanh toán 10%", 0.025, 0.025 / 1.44),
    ("Trung bình: CTR 0,9% × thanh toán 20%", 0.18, 0.18 / 1.44), ("Cao: CTR 1,25% × thanh toán 30%", 0.375, 0.375 / 1.44)],
    columns=["kich_ban", "ti_le_mua_moi_sms_pct", "he_so_nhan_ev"])

# ---------- 5. View cho từng màn hình ----------
GIO = "printf('%02d:%02d', p.time_key // 100, p.time_key % 100)"
VIEWS = {
"v_tong_quan_ngay": """
WITH s AS (SELECT CAST(create_time AS DATE) AS ngay, COUNT(*) AS so_sms FROM fact_sms_sent GROUP BY 1),
     c AS (SELECT CAST(first_click_ts AS DATE) AS ngay, COUNT(*) AS so_click FROM fact_campaign_funnel
           WHERE first_click_ts IS NOT NULL GROUP BY 1),
     p AS (SELECT CAST(payment_success_ts AS DATE) AS ngay, COUNT(*) AS so_don, SUM(order_amount_vnd) AS doanh_thu_vnd
           FROM fact_campaign_funnel WHERE payment_success_ts IS NOT NULL GROUP BY 1)
SELECT ngay, COALESCE(so_sms, 0) AS so_sms, COALESCE(so_click, 0) AS so_click, COALESCE(so_don, 0) AS so_don,
       COALESCE(doanh_thu_vnd, 0) AS doanh_thu_vnd,
       SUM(COALESCE(doanh_thu_vnd, 0)) OVER (PARTITION BY date_trunc('month', ngay) ORDER BY ngay) AS doanh_thu_luy_ke_thang
FROM s FULL JOIN c USING (ngay) FULL JOIN p USING (ngay) ORDER BY ngay""",
"v_pheu_chien_dich": """
SELECT c.campaign_key, c.campaign_id AS temp_id, c.start_date AS ngay_gui, c.content_template AS mau_tin,
       c.denomination_vnd AS menh_gia, c.target_segment AS nhom_dich,
       CASE WHEN f.is_control_group THEN 'Đối chứng' ELSE 'Nhận SMS' END AS nhom,
       COUNT(*) AS so_thue_bao, COUNT(f.sms_sent_ts) AS so_sms, COUNT(f.first_click_ts) AS so_click,
       COUNT(f.product_select_ts) AS so_chon_the, COUNT(f.payment_success_ts) AS so_thanh_toan,
       COALESCE(SUM(f.order_amount_vnd), 0) AS doanh_thu_vnd,
       ROUND(100.0 * COUNT(f.first_click_ts) / NULLIF(COUNT(f.sms_sent_ts), 0), 3) AS ctr_pct,
       ROUND(100.0 * COUNT(f.payment_success_ts) / NULLIF(COUNT(f.first_click_ts), 0), 1) AS click_to_pay_pct,
       ROUND(100.0 * COUNT(f.payment_success_ts) / COUNT(*), 3) AS ti_le_mua_pct,
       c.campaign_key BETWEEN 9001 AND 9099 AS la_mo_phong
FROM fact_campaign_funnel f JOIN dim_campaign c USING (campaign_key)
GROUP BY ALL ORDER BY ngay_gui, nhom""",
"v_pheu_su_kien": """
SELECT campaign_key, event_type, MIN(event_name) AS ten_buoc, COUNT(DISTINCT subscriber_key) AS so_thue_bao,
       CASE event_type WHEN 'MEDIA_LINK_ACCESS' THEN 1 WHEN 'LANDING_PAGE_LOADED' THEN 2 WHEN 'CARD_SELECTED' THEN 3
            WHEN 'QUANTITY_SELECTED' THEN 4 WHEN 'CTA_CLICKED' THEN 5 WHEN 'RECIPIENT_INFO_SUBMITTED' THEN 6
            WHEN 'PAYMENT_QR_DISPLAYED' THEN 7 WHEN 'PAYMENT_SUCCEEDED' THEN 8 ELSE 9 END AS buoc
FROM fact_web_event GROUP BY ALL ORDER BY campaign_key, buoc""",
"v_ke_hoach_lich": f"""
SELECT d.full_date AS ngay_gui, d.day_name_vn AS thu, {GIO} AS gio_gui, p.send_round AS luot, COUNT(*) AS so_tin
FROM fact_send_plan p JOIN dim_date d USING (date_key) GROUP BY ALL ORDER BY ngay_gui, gio_gui""",
"v_ke_hoach_mau_tin": """
SELECT template_code AS mau_tin, COUNT(*) AS so_tin, COUNT(DISTINCT subscriber_key) AS so_thue_bao
FROM fact_send_plan GROUP BY 1 ORDER BY so_tin DESC""",
"v_ke_hoach_menh_gia": """
SELECT CAST(denomination_vnd AS INTEGER) AS menh_gia, COUNT(*) AS so_tin, COUNT(DISTINCT subscriber_key) AS so_thue_bao
FROM fact_send_plan GROUP BY 1 ORDER BY menh_gia""",
"v_ke_hoach_tang": """
SELECT s.tier AS tang, COUNT(DISTINCT s.subscriber_key) AS so_thue_bao_cham_diem,
       COUNT(DISTINCT p.subscriber_key) AS so_thue_bao_duoc_gui, COUNT(p.subscriber_key) AS so_tin,
       ROUND(AVG(s.p_buy_30d), 3) AS p_trung_binh
FROM fact_propensity_score s LEFT JOIN fact_send_plan p USING (subscriber_key) GROUP BY 1 ORDER BY 1""",
"v_tap_ban_xuat": f"""
SELECT t.msisdn_hash, d.full_date AS ngay_gui, {GIO} AS gio_gui, p.send_round AS luot, p.template_code AS mau_tin,
       CAST(p.denomination_vnd AS INTEGER) AS menh_gia, p.fired_rules AS luat, p.version_key AS phien_ban
FROM fact_send_plan p JOIN thue_bao t USING (subscriber_key) JOIN dim_date d USING (date_key)
ORDER BY ngay_gui, gio_gui""",
"v_tra_cuu_thue_bao": f"""
SELECT t.msisdn_hash, s.subscriber_key, ROUND(s.p_buy_30d, 4) AS p_mua_30_ngay, s.tier AS tang,
       COUNT(p.send_round) AS so_luot,
       string_agg(strftime(d.full_date, '%d/%m') || ' ' || {GIO} || ' · ' || p.template_code || ' · '
                  || CAST(CAST(p.denomination_vnd AS INTEGER) AS VARCHAR) || 'đ', '  |  ' ORDER BY p.send_round) AS lich_gui,
       any_value(p.fired_rules) AS luat_kich_hoat
FROM fact_propensity_score s JOIN thue_bao t USING (subscriber_key)
LEFT JOIN fact_send_plan p USING (subscriber_key) LEFT JOIN dim_date d ON d.date_key = p.date_key
GROUP BY t.msisdn_hash, s.subscriber_key, s.p_buy_30d, s.tier""",
"v_tan_suat_luat": """
WITH r AS (SELECT unnest(string_split(fired_rules, ',')) AS ma_luat FROM fact_send_plan WHERE send_round = 1)
SELECT r.ma_luat, l.nhom, l.ten_nhom, l.dieu_kien, l.ket_luan, COUNT(*) AS so_thue_bao
FROM r LEFT JOIN tu_dien_luat l USING (ma_luat) GROUP BY ALL ORDER BY nhom, so_thue_bao DESC""",
"v_duong_quota": """
SELECT ROW_NUMBER() OVER (ORDER BY ev DESC) AS so_sms,
       SUM(ev) OVER (ORDER BY ev DESC ROWS UNBOUNDED PRECEDING) AS doanh_thu_ky_vong_chua_hieu_chinh_vnd
FROM fact_send_plan WHERE ev IS NOT NULL""",
}

if DB.exists(): DB.unlink()
with duckdb.connect(str(DB)) as c:
    for name, df in tables.items():
        c.register("_t", df); c.execute(f"CREATE TABLE {name} AS SELECT * FROM _t"); c.unregister("_t")
    for name, sql in VIEWS.items():
        c.execute(f"CREATE VIEW {name} AS {sql}")
    c.execute(f"COPY (SELECT * FROM v_tap_ban_xuat) TO '{OUT / 'tap_ban_xuat.csv'}' (HEADER)")
    tables["tu_dien_luat"].to_csv(OUT / "tu_dien_luat.csv", index=False, encoding="utf-8-sig")
    print("Đã tạo", DB, f"({DB.stat().st_size / 1e6:.1f} MB)")
    for name in list(tables) + list(VIEWS):
        print(f"  {name:24s} {c.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0]:>10,} dòng")
print("Kèm theo: out/GiaoDien/tap_ban_xuat.csv, out/GiaoDien/tu_dien_luat.csv")
