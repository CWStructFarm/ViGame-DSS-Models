"""luoc_do.py – Lược đồ hợp nhất cho các bảng đầu ra (mô hình + tri thức) và view phễu cho phân hệ mô hình.

    python etl/luoc_do.py            # nâng cấp kho hiện có (out/dwh.duckdb hoặc $VIGAME_DB), chạy lại bao nhiêu lần cũng được

01_etl_dwh.py gọi hop_nhat() ở cuối, nên kho dựng mới đã có sẵn lược đồ này.

Ai ghi bảng nào (mỗi bảng chỉ một phân hệ ghi):
    fact_propensity_score  – phân hệ mô hình (bước 3): điểm từng thuê bao, khoá (version_key, subscriber_key)
    fact_model_ranking     – phân hệ mô hình (bước 3): phương án xếp hạng + nhóm đối chứng (tỉ lệ control_group_ratio trong config)
    fact_send_plan         – phân hệ tri thức (bước 4a): tập bắn cuối, khoá (version_key, subscriber_key, send_round)
    dim_version            – bước 3 thêm một dòng mỗi lần chạy; bước 4a dùng lại đúng version_key đó
Ghi theo kiểu: DELETE ... WHERE version_key = ? rồi vd.write(df, ..., mode="append") (INSERT BY NAME).
Bảng chứa mọi cột hai phân hệ đang ghi, để INSERT BY NAME không lỗi thiếu cột.

View v_funnel_mo_hinh: fact_campaign_funnel (lược đồ kho) -> đúng 8 cột FUNNEL_REQUIRED_COLS của data_contract.py.
"""
import sys, pathlib
import duckdb

COT = {
    "dim_version": [
        ("version_key", "INTEGER"), ("model_name", "VARCHAR"), ("model_version", "VARCHAR"), ("kb_version", "VARCHAR"),
        ("train_T0", "DATE"), ("score_T", "DATE"), ("note", "VARCHAR"), ("run_id", "VARCHAR")],
    "fact_propensity_score": [
        ("version_key", "INTEGER"), ("date_key", "INTEGER"), ("subscriber_key", "INTEGER"), ("p_buy_30d", "DOUBLE"),
        ("tier", "VARCHAR"), ("routing_branch", "VARCHAR"), ("v_expected_vnd", "DOUBLE"), ("p_ctr_best", "DOUBLE"),
        ("r_pay_est", "DOUBLE"), ("uplift_cate", "DOUBLE"), ("uplift_segment", "VARCHAR"), ("tau_conv_best", "DOUBLE"),
        ("best_template_code", "VARCHAR"), ("best_temp_id", "VARCHAR"), ("best_send_slot", "VARCHAR"),
        ("eiv_best_vnd", "DOUBLE"), ("ev_first_sms", "DOUBLE"),
        # cột thừa nhưng bước 3 hiện đang ghi – giữ để INSERT BY NAME không lỗi
        ("run_id", "VARCHAR"), ("score_date", "DATE"), ("msisdn_hash", "VARCHAR")],
    "fact_model_ranking": [
        ("version_key", "INTEGER"), ("date_key", "INTEGER"), ("run_id", "VARCHAR"), ("campaign_name", "VARCHAR"),
        ("rank_order", "INTEGER"), ("subscriber_key", "INTEGER"), ("msisdn_hash", "VARCHAR"),
        ("routing_branch", "VARCHAR"), ("is_control_group", "INTEGER"), ("temp_id", "VARCHAR"),
        ("template_code", "VARCHAR"), ("khung_gio", "VARCHAR"), ("send_round", "INTEGER"), ("eiv", "DOUBLE")],
    "fact_send_plan": [
        ("version_key", "INTEGER"), ("subscriber_key", "INTEGER"), ("send_round", "INTEGER"), ("date_key", "INTEGER"),
        ("time_key", "INTEGER"), ("template_code", "VARCHAR"), ("denomination_vnd", "DOUBLE"),
        ("campaign_key", "INTEGER"), ("fired_rules", "VARCHAR"), ("source", "VARCHAR"), ("ev", "DOUBLE"),
        ("routing_branch", "VARCHAR"), ("is_control_group", "INTEGER")],
}

VIEW_PHEU = """
CREATE OR REPLACE VIEW v_funnel_mo_hinh AS
SELECT f.subscriber_key,
       f.campaign_key,
       left(c.content_template, 3)                       AS template_code,
       left(t.sms_slot, 2)                               AS send_slot,
       f.sms_sent_ts                                     AS sent_ts,
       CAST(f.is_control_group AS INTEGER)               AS is_control_group,
       CAST(f.first_click_ts IS NOT NULL AS INTEGER)     AS clicked,
       CAST(f.payment_success_ts IS NOT NULL AS INTEGER) AS paid,
       COALESCE(f.order_amount_vnd, 0)                   AS amount_vnd
FROM fact_campaign_funnel f
JOIN dim_campaign c USING (campaign_key)
LEFT JOIN dim_time_slot t
       ON t.time_key = hour(f.sms_sent_ts) * 100 + CASE WHEN minute(f.sms_sent_ts) >= 30 THEN 30 ELSE 0 END
"""

TIER_SQL = ("CASE WHEN p_buy_30d >= 0.40 THEN 'A' WHEN p_buy_30d >= 0.20 THEN 'B' "
            "WHEN p_buy_30d >= 0.08 THEN 'C' ELSE 'D' END")


def _cot(con, bang):
    return {r[0]: r[1] for r in con.execute(
        "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = ?", [bang]).fetchall()}


def _dam_bao(con, bang, nhat_ky):
    """Tạo bảng nếu chưa có; có rồi thì thêm cột còn thiếu và sửa cột kiểu NULL (giữ nguyên dữ liệu)."""
    co = _cot(con, bang)
    if not co:
        con.execute(f"CREATE TABLE {bang} ({', '.join(f'{c} {t}' for c, t in COT[bang])})")
        nhat_ky.append(f"tạo {bang}")
        return
    for c, t in COT[bang]:
        if c not in co:
            con.execute(f"ALTER TABLE {bang} ADD COLUMN {c} {t}")
            nhat_ky.append(f"{bang}: thêm {c}")
        elif co[c] == '"NULL"' or co[c] == "NULL":
            con.execute(f"ALTER TABLE {bang} ALTER {c} TYPE {t}")
            nhat_ky.append(f"{bang}: đổi kiểu {c} -> {t}")


def hop_nhat(con):
    nhat_ky = []
    _dam_bao(con, "dim_version", nhat_ky)
    _dam_bao(con, "fact_model_ranking", nhat_ky)

    # fact_send_plan do bước 3 (bản cũ) ghi đè bằng lược đồ xếp hạng -> chuyển dữ liệu sang fact_model_ranking
    co = _cot(con, "fact_send_plan")
    if co and "fired_rules" not in co:
        chung = [c for c, _ in COT["fact_model_ranking"] if c in co]
        con.execute(f"INSERT INTO fact_model_ranking ({', '.join(chung)}) SELECT {', '.join(chung)} FROM fact_send_plan")
        con.execute("DROP TABLE fact_send_plan")
        # dòng chuyển sang chưa có version_key -> cấp phiên bản mới và đăng ký trong dim_version
        v = con.execute("SELECT COALESCE(MAX(version_key), 0) + 1 FROM dim_version").fetchone()[0]
        con.execute("UPDATE fact_model_ranking SET version_key = ? WHERE version_key IS NULL", [v])
        con.execute("INSERT INTO dim_version (version_key, model_name, note) VALUES "
                    "(?, 'Phân hệ mô hình (bước 3)', 'Chuyển từ fact_send_plan do bước 3 bản cũ ghi đè')", [v])
        nhat_ky.append(f"fact_send_plan (lược đồ xếp hạng) -> fact_model_ranking, version_key = {v}")
    _dam_bao(con, "fact_send_plan", nhat_ky)
    con.execute("UPDATE fact_send_plan SET is_control_group = 0 WHERE is_control_group IS NULL")

    _dam_bao(con, "fact_propensity_score", nhat_ky)
    con.execute("UPDATE fact_propensity_score SET date_key = CAST(strftime(score_date, '%Y%m%d') AS INTEGER) "
                "WHERE date_key IS NULL AND score_date IS NOT NULL")
    con.execute(f"UPDATE fact_propensity_score SET tier = {TIER_SQL} WHERE tier IS NULL AND p_buy_30d IS NOT NULL")

    if all(_cot(con, b) for b in ["fact_campaign_funnel", "dim_campaign", "dim_time_slot"]):
        con.execute(VIEW_PHEU)
        nhat_ky.append("view v_funnel_mo_hinh")
    return nhat_ky


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from src.data import vigame_data as vd
    duong_dan = vd.CONFIG["duckdb_path"]
    with duckdb.connect(duong_dan) as con:
        for dong in hop_nhat(con):
            print(" -", dong)
        for b in ["dim_version", "fact_propensity_score", "fact_model_ranking", "fact_send_plan"]:
            print(f"{b:24s} {con.execute(f'SELECT COUNT(*) FROM {b}').fetchone()[0]:>10,} dòng")
    print("Đã hợp nhất lược đồ:", duong_dan)
