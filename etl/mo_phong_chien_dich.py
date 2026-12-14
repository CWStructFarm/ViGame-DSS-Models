"""mo_phong_chien_dich.py – Sinh dữ liệu chiến dịch SMS MÔ PHỎNG vào kho, trong lúc chờ dữ liệu thật/mô phỏng của Hoàng.

    python etl/mo_phong_chien_dich.py            # xoá dữ liệu mô phỏng cũ (nếu có) rồi sinh mới
    python etl/mo_phong_chien_dich.py --xoa      # chỉ xoá dữ liệu mô phỏng (khi đã có dữ liệu của Hoàng)

Ghi vào 4 bảng có sẵn trong kho, đúng lược đồ:
    dim_campaign (campaign_key 9001–9099), fact_sms_sent (MT_QUEUE), fact_web_event (USER_ACTIVITY_LOGS),
    fact_campaign_funnel (SMS -> click -> chọn gói -> thanh toán, có nhóm đối chứng 10%).

Nguyên tắc mô phỏng (để không "tự chứng minh" mô hình):
    - Hành vi click/thanh toán KHÔNG sinh từ điểm của mô hình, mà từ hành vi THẬT trong DCB:
      thuê bao có mua Garena (qua DCB) trong 7 ngày sau ngày gửi thì có xác suất click/mua cao hơn.
    - Tỷ lệ tổng thể đặt gần số thật đã biết: CTR ≈ 0,25% (đồ án 2 của Hoàng: ~4 triệu SMS, ~10 nghìn click).
    - Tỷ lệ click -> thanh toán là GIẢ ĐỊNH (chưa có số thật): tham số PAY_* bên dưới.
Mọi kết quả chạy trên dữ liệu này chỉ chứng minh quy trình chạy đúng, không phải kết quả thật.
"""
import sys, json
import numpy as np, pandas as pd
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # chạy từ thư mục gốc kho
from src.data import vigame_data as vd

SEED = 2026
SIM_KEYS = (9001, 9099)
# Chiến dịch mô phỏng trước ngày bắt đầu chiến dịch chính (11/09/2026)
CAMPAIGNS = [  # temp_id, ngày gửi, giờ gửi, mẫu tin, mệnh giá, nhóm đích, số thuê bao chọn
    (1201, "2026-08-15", "19:30", "T05_FF_CHUNG", 20000, "Đã mua Garena", 60000),
    (1215, "2026-08-22", "17:00", "T02_FF_KIMCUONG", 50000, "Đã mua Garena", 60000),
    (1250, "2026-08-29", "19:30", "T01_FF_LEVELUP", 20000, "Đã mua Garena", 80000),
    (1270, "2026-09-06", "10:00", "T05_FF_CHUNG", 20000, "Đã mua Garena", 15000),
    (1284, "2026-09-07", "13:30", "T09_KHACH_MOI", 20000, "Chưa mua Garena", 50000),
]
CONTROL_SHARE = 0.10
CLICK_BASE, CLICK_INTENT = 0.0012, 0.016          # P(click) = base + intent·y  -> tổng thể ≈ 0,25%
EVENING_BOOST = 1.2                                # gửi buổi tối click nhiều hơn 20%
PAY_BASE, PAY_INTENT = 0.15, 0.35                  # P(thanh toán | click) = base + intent·y  (GIẢ ĐỊNH)
ORGANIC = 0.0001                                   # nhóm đối chứng tự vào Vigame mua (không nhận SMS, rất hiếm)
FUNNEL = ["MEDIA_LINK_ACCESS", "LANDING_PAGE_LOADED", "CARD_SELECTED", "QUANTITY_SELECTED", "CTA_CLICKED",
          "RECIPIENT_INFO_SUBMITTED", "PAYMENT_QR_DISPLAYED", "PAYMENT_SUCCEEDED"]
NAMES = ["Truy cập link SMS", "Tải trang đích", "Chọn thẻ", "Chọn số lượng", "Bấm nút mua", "Nhập thông tin nhận thẻ",
         "Hiển thị mã QR", "Thanh toán thành công"]
STAY = [1, 0.95, 0.62, 0.92, 0.9, 0.9, 0.88]       # tỉ lệ đi tiếp từ bước k sang k+1 (người không mua)


def delete_sim():
    lo, hi = SIM_KEYS
    n = {}
    for t in ["sms", "web", "funnel", "campaign"]:
        if vd.exists(t):
            before = vd.count(t)
            vd.execute(f"DELETE FROM {{{t}}} WHERE campaign_key BETWEEN {lo} AND {hi}")
            n[t] = before - vd.count(t)
    return n


def tkey(ts):
    return (ts.dt.hour * 100 + (ts.dt.minute // 30) * 30).astype(int)


def main():
    rng = np.random.default_rng(SEED)
    removed = delete_sim()
    tx = vd.query("""SELECT f.subscriber_key AS sk, f.txn_ts AS ts, a.is_garena
                     FROM {txn} f JOIN {app} a USING (app_key)""")
    g = tx[tx.is_garena]
    camp_rows, sms, fun, web = [], [], [], []
    sms_key = vd.query("SELECT COALESCE(MAX(sms_key), 0) AS m FROM {sms}").m[0] if vd.count("sms") else 0
    ev_key = vd.query("SELECT COALESCE(MAX(event_key), 0) AS m FROM {web}").m[0] if vd.count("web") else 0
    for i, (temp, day, hhmm, tpl, denom, seg, n) in enumerate(CAMPAIGNS):
        ck = SIM_KEYS[0] + i; d = pd.Timestamp(day); send = pd.Timestamp(f"{day} {hhmm}")
        ever = g[g.ts < d].sk.unique()
        pool = ever if seg == "Đã mua Garena" else np.setdiff1d(tx[tx.ts < d].sk.unique(), ever)
        chosen = rng.choice(pool, size=min(n, len(pool)), replace=False)
        ctrl = rng.random(len(chosen)) < CONTROL_SHARE
        # "Ý định mua" thật: có mua Garena qua DCB trong 7 ngày sau ngày gửi
        y = np.isin(chosen, g[(g.ts >= d) & (g.ts < d + pd.Timedelta(days=7))].sk.unique()).astype(float)
        boost = EVENING_BOOST if send.hour >= 17 else 1.0
        click = (~ctrl) & (rng.random(len(chosen)) < (CLICK_BASE + CLICK_INTENT * y) * boost)
        pay = click & (rng.random(len(chosen)) < PAY_BASE + PAY_INTENT * y)
        organic = ctrl & (rng.random(len(chosen)) < ORGANIC + ORGANIC * 4 * y)
        sent_ts = send + pd.to_timedelta(rng.integers(0, 40, len(chosen)), unit="m")
        click_ts = sent_ts + pd.to_timedelta(rng.exponential(120, len(chosen)).clip(1, 2880), unit="m")
        # bước cuối cùng đi tới trong phễu (người mua: đi hết; người không mua: rơi dần theo STAY)
        stage = np.full(len(chosen), -1)
        stage[click] = 0
        for k in range(1, 7):
            go = (stage == k - 1) & (rng.random(len(chosen)) < STAY[k])
            stage[go] = k
        stage[pay] = 7
        select_ts = click_ts + pd.to_timedelta(rng.integers(1, 6, len(chosen)), unit="m")
        pay_ts = select_ts + pd.to_timedelta(rng.integers(1, 11, len(chosen)), unit="m")
        qty = np.where(rng.random(len(chosen)) < 0.1, 2, 1)
        camp_rows.append(dict(campaign_key=ck, campaign_id=str(temp), client_campaign_code="DCB_GAME",
                              sms_code=f"game_{temp}_{d:%d%m%Y}", lead_code="MO_PHONG", target_segment=seg,
                              content_template=tpl, denomination_vnd=denom, start_date=d.date(),
                              end_date=(d + pd.Timedelta(days=6)).date(), approved_by="MO PHONG"))
        s = ~ctrl
        sms.append(pd.DataFrame({"sms_key": sms_key + np.arange(1, s.sum() + 1), "date_key": int(f"{d:%Y%m%d}"),
                                 "time_key": tkey(pd.Series(sent_ts[s])).values, "subscriber_key": chosen[s],
                                 "campaign_key": ck, "sms_code": f"game_{temp}_{d:%d%m%Y}", "charset": 0,
                                 "create_time": sent_ts[s]}))
        sms_key += s.sum()
        paid = pay | organic
        fun.append(pd.DataFrame({
            "subscriber_key": chosen, "campaign_key": ck, "date_key": int(f"{d:%Y%m%d}"), "product_key": None,
            "sms_sent_ts": pd.Series(sent_ts).where(~ctrl), "first_click_ts": pd.Series(click_ts).where(click),
            "product_select_ts": pd.Series(select_ts).where(stage >= 2),
            "payment_success_ts": pd.Series(np.where(organic, sent_ts + pd.Timedelta(days=2), pay_ts)).where(paid),
            "order_amount_vnd": np.where(paid, denom * qty, np.nan), "is_control_group": ctrl}))
        # log web: mỗi người click sinh chuỗi sự kiện tới bước cuối đã đi tới
        idx = np.where(stage >= 0)[0]
        for j in idx:
            last = stage[j]
            steps = list(range(last + 1))
            ev_types = [FUNNEL[k] for k in steps]
            if last == 6: ev_types.append("PAYMENT_ABANDONED")
            sess = f"S{ck}{j:07d}"; tr = f"T{ck}{j:07d}" if last >= 6 else None
            for q, et in enumerate(ev_types):
                ts = click_ts[j] + pd.Timedelta(seconds=40 * q)
                ev_key += 1
                web.append((ev_key, int(f"{ts:%Y%m%d}"), ts.hour * 100 + (ts.minute // 30) * 30, int(chosen[j]), ck,
                            None, sess, tr if et.startswith("PAYMENT") else None, q + 1, et,
                            NAMES[FUNNEL.index(et)] if et in FUNNEL else "Bỏ dở thanh toán", ts, ts))
    W = pd.DataFrame(web, columns=["event_key", "date_key", "time_key", "subscriber_key", "campaign_key", "product_key",
                                   "session_id", "transaction_id", "event_sequence", "event_type", "event_name",
                                   "event_time", "received_at"])
    S, F, C = pd.concat(sms), pd.concat(fun), pd.DataFrame(camp_rows)
    vd.write(C, "campaign", mode="append"); vd.write(S, "sms", mode="append")
    vd.write(W, "web", mode="append"); vd.write(F, "funnel", mode="append")

    sent = F[~F.is_control_group]; ctl = F[F.is_control_group]
    rep = pd.DataFrame({
        "chien_dich": C.campaign_id + " · " + C.start_date.astype(str) + " · " + C.content_template,
        "so_sms": sent.groupby("campaign_key").size().values,
        "CTR_%": (sent.groupby("campaign_key").first_click_ts.count() / sent.groupby("campaign_key").size() * 100).round(3).values,
        "click_to_pay_%": (sent.groupby("campaign_key").payment_success_ts.count()
                            / sent.groupby("campaign_key").first_click_ts.count().clip(lower=1) * 100).round(1).values,
        "mua_nhom_gui_%": (sent.groupby("campaign_key").payment_success_ts.count() / sent.groupby("campaign_key").size() * 100).round(3).values,
        "mua_doi_chung_%": (ctl.groupby("campaign_key").payment_success_ts.count() / ctl.groupby("campaign_key").size() * 100).round(3).values,
        "doanh_thu_vnd": sent.groupby("campaign_key").order_amount_vnd.sum().values})
    print("Đã xoá dữ liệu mô phỏng cũ:", removed)
    print(f"Ghi kho: {len(C)} chiến dịch · {len(S):,} SMS · {len(W):,} sự kiện web · {len(F):,} dòng phễu "
          f"({int(F.is_control_group.sum()):,} đối chứng)\n")
    print(rep.to_string(index=False))
    tot_ctr = sent.first_click_ts.notna().mean() * 100
    print(f"\nTổng: CTR {tot_ctr:.3f}% · click→thanh toán "
          f"{sent.payment_success_ts.notna().sum() / max(sent.first_click_ts.notna().sum(), 1) * 100:.1f}% (giả định)")
    rep.to_csv("out/bao_cao_mo_phong.csv", index=False, encoding="utf-8-sig")
    print("Lưu ý: dữ liệu MÔ PHỎNG – chỉ dùng để chạy thử quy trình, không phải kết quả thật.")


if __name__ == "__main__":
    if "--xoa" in sys.argv:
        print("Đã xoá:", delete_sim())
    else:
        main()
