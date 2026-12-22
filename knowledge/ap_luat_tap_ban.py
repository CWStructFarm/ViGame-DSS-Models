"""ap_luat_tap_ban.py – Phân hệ tri thức áp lên kết quả xếp hạng của phân hệ mô hình, rồi ghi tập bắn vào kho.

    python knowledge/ap_luat_tap_ban.py [--version N]                       # đọc bảng fact_model_ranking (bước 3)
    python knowledge/ap_luat_tap_ban.py out/xep_hang_trung_calibrated.csv   # hoặc đọc file CSV
        [--quota 300000] [--start 2026-09-11] [--version N]

Đầu vào: mỗi dòng là một phương án gửi đã có điểm
    msisdn_hash HOẶC subscriber_key, temp_id, khung_gio (S1..S5), ev hoặc eiv [, send_round]
    [, routing_branch, is_control_group]
    - đọc từ bảng: lấy version_key lớn nhất (hoặc --version); dòng is_control_group = 1 là nhóm đối chứng,
      không áp luật, được chép sang fact_send_plan với send_round = 0, template_code = 'CONTROL';
    - đọc từ CSV: version_key = --version (mặc định 2);
    - có cột send_round: dùng đúng phân bổ quota của mô hình;
    - không có: mỗi thuê bao lấy tối đa 4 phương án tốt nhất với temp_id khác nhau, cắt toàn cục theo quota
      bằng EV × 0,6^(lượt−1).
    - chỉ có EV từ M1 (không có / để trống temp_id, khung_gio): luật C, T điền mẫu tin và khung giờ,
      mỗi thuê bao tối đa 4 lượt cùng mẫu, cách nhau 7 ngày.

Phối hợp mô hình – tri thức:
    1. Luật R (cứng) loại thuê bao/phương án vi phạm: chặn tin, đã nhận tin Vigame < 7 ngày, ≥ 3 tin/ngày,
       khung giờ ngoài 8h00–11h30, 13h30–21h30, lặp mẫu tin vừa gửi trong 72 giờ.
    2. Luật V luôn chọn mệnh giá; luật D chọn ngày gửi lượt 1, các lượt sau cách 7 ngày.
    3. Thuê bao không còn phương án hợp lệ từ mô hình -> dùng luật T (khung giờ) và C (mẫu tin) làm dự phòng
       (1 tin, tính vào quota; phần quota còn lại chia cho phương án của mô hình theo EV).
    4. Mỗi dòng tập bắn ghi nguồn (mo_hinh | luat_du_phong) và vết luật đã kích hoạt.
"""
import sys, json, time, argparse, operator
from pathlib import Path
import numpy as np, pandas as pd
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # chạy từ thư mục gốc kho
from src.data import vigame_data as vd

KB = json.load(open(Path(__file__).with_name("knowledge_base.json"), encoding="utf-8"))
OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
GR = {g: sorted([r for r in KB["rules"] if r["group"] == g], key=lambda r: r["priority"]) for g in KB["groups"]}
SLOTS = {"S1": 800, "S2": 1000, "S3": 1330, "S4": 1700, "S5": 1930}      # 5 khung trong giờ được phép gửi
KEYS = ["pref_hour", "ever_garena", "game", "fav_item", "monthly_g_spend", "expected_next_buy_in_week1", "opted_out",
        "days_since_last_vigame_sms", "promo_sms_today_all_services", "hours_since_same_template", "days_to_holiday"]


def infer(facts):
    facts = dict(facts); trace = []
    for g, spec in KB["groups"].items():
        for r in GR[g]:
            if all(c[0] in facts and facts[c[0]] is not None and OPS[c[1]](facts[c[0]], c[2]) for c in r["if"]):
                facts.update(r["then"]); trace.append(r["id"])
                if spec["mode"] == "first": break
        if facts.get("eligible") is False: break
    return facts, trace


def rule_facts(subs, T, start):
    """Sự kiện cho luật, lấy từ kho (giao dịch DCB 90 ngày trước T; lịch sử gửi tin nếu kho đã có)."""
    tx = vd.load_transactions(); tx = tx[(tx.ts < T) & (tx.ts >= T - pd.Timedelta(days=90))]
    tx = tx.assign(hour=tx.ts.dt.hour, dow=tx.ts.dt.dayofweek)
    g = tx[tx.is_garena]
    mode = lambda d, col: (d.groupby(["sk", col], observed=True).size().rename("n").reset_index()
                           .sort_values("n").groupby("sk").tail(1).set_index("sk")[col])
    F = pd.DataFrame(index=pd.Index(subs, name="sk"))
    F["pref_hour"] = mode(g, "hour").reindex(F.index).fillna(mode(tx, "hour").reindex(F.index)).fillna(19).astype(int)
    F["pref_dow"] = mode(g, "dow").reindex(F.index).fillna(4).astype(int)
    F["game"] = mode(g, "garena_game").reindex(F.index).astype(object).fillna("Free Fire")
    it = g[g.item_type.isin(["Level Up", "Kim cương", "Thẻ thành viên", "Airdrop"])]
    F["fav_item"] = mode(it, "item_type").reindex(F.index).astype(object).fillna("Chung")
    gall = vd.load_transactions().query("is_garena and ts < @T")
    F["ever_garena"] = F.index.isin(gall.sk.unique()).astype(int)
    F["monthly_g_spend"] = g.groupby("sk").amt.sum().reindex(F.index).fillna(0) / 3
    last = gall.groupby("sk").ts.max().reindex(F.index).dt.normalize()
    gd = gall.assign(d=gall.ts.dt.normalize())[["sk", "d"]].drop_duplicates().sort_values(["sk", "d"])
    gap = gd.assign(gap=gd.groupby("sk").d.diff().dt.days).groupby("sk").gap.median().reindex(F.index)
    F["exp_next_buy"] = last + pd.to_timedelta(gap.fillna(9).clip(1, 60) - 1, unit="D")
    F["expected_next_buy_in_week1"] = F.exp_next_buy.between(start, start + pd.Timedelta(days=6))
    # Lịch sử gửi tin (MT_QUEUE -> fact_sms_sent). Chưa có dữ liệu thì dùng giá trị mặc định.
    F["opted_out"] = False; F["promo_sms_today_all_services"] = 0; F["days_to_holiday"] = 99
    F["days_since_last_vigame_sms"] = 99; F["hours_since_same_template"] = 999; F["last_temp_id"] = None
    if vd.count("sms"):
        s = vd.query("SELECT subscriber_key AS sk, create_time, sms_code FROM {sms} WHERE create_time < ?", [start])
        s = s.sort_values("create_time").groupby("sk").tail(1).set_index("sk").reindex(F.index)
        F["days_since_last_vigame_sms"] = ((start - s.create_time).dt.days).fillna(99).astype(int)
        F["hours_since_same_template"] = ((start - s.create_time).dt.total_seconds() / 3600).fillna(999)
        F["last_temp_id"] = s.sms_code
    return F


def doc_xep_hang(a):
    """Trả về (bảng xếp hạng, version_key, nguồn)."""
    if a.ranking:
        return pd.read_csv(a.ranking), (a.version or 2), a.ranking
    if not vd.count("ranking"):
        sys.exit("Chưa có fact_model_ranking: chạy bước 3 (run_all.py --skip-dwh) hoặc truyền đường dẫn file CSV")
    v = a.version or vd.query("SELECT MAX(version_key) AS v FROM {ranking}").v[0]
    if pd.isna(v):
        sys.exit("fact_model_ranking chưa có version_key: bước 3 cần ghi version_key (xem etl/luoc_do.py)")
    v = int(v)
    return vd.query("SELECT * FROM {ranking} WHERE version_key = ?", [v]), v, f"fact_model_ranking (version {v})"


def main(a):
    t0 = time.time(); start = pd.Timestamp(a.start); T = start - pd.Timedelta(days=1)
    R, VER, nguon_vao = doc_xep_hang(a)
    if "ev" not in R and "eiv" in R: R["ev"] = R["eiv"]
    if "is_control_group" not in R: R["is_control_group"] = 0
    if "routing_branch" not in R: R["routing_branch"] = None
    if "subscriber_key" not in R:
        R = R.merge(vd.subscriber_map(), on="msisdn_hash", how="left")
        miss = R.subscriber_key.isna().mean()
        print(f"Ghép msisdn_hash -> subscriber_key: không ghép được {miss:.1%} dòng")
        R = R.dropna(subset=["subscriber_key"])
    R["subscriber_key"] = R.subscriber_key.astype(int)
    # Nhóm đối chứng (bước 3 tách theo control_group_ratio): không gửi, không áp luật, chỉ ghi lại để bước 5 đo uplift
    ctrl = R.is_control_group.fillna(0).astype(int).eq(1)
    DC = R[ctrl].drop_duplicates("subscriber_key"); R = R[~ctrl & ~R.subscriber_key.isin(DC.subscriber_key)]
    nhanh = R.drop_duplicates("subscriber_key").set_index("subscriber_key").routing_branch
    R = R.replace({"temp_id": {"": np.nan}, "khung_gio": {"": np.nan}})
    if "temp_id" in R:   # step3 của phân hệ mô hình xuất temp_id 1201..1209 hoặc T01..T09 -> mã mẫu đầy đủ của KB
        full = {r["then"]["template"][:3]: r["then"]["template"] for r in KB["rules"] if "template" in r["then"]}
        t = R.temp_id.astype(str).str.replace(r"^120(\d)(\.0)?$", r"T0\1", regex=True)
        R["temp_id"] = t.map(full).fillna(R.temp_id)
    for col in ["temp_id", "khung_gio"]:
        if col not in R: R[col] = np.nan
    if "send_round" in R and R.send_round.isna().all():   # mô hình để trống lượt -> bước 4a tự chia lượt sau khi lọc
        R = R.drop(columns="send_round")
    n_in = len(R); subs = R.subscriber_key.unique()
    print(f"Xếp hạng của mô hình ({nguon_vao}): {n_in:,} phương án · {len(subs):,} thuê bao · "
          f"{len(DC):,} thuê bao đối chứng · version_key = {VER}")

    F = rule_facts(subs, T, start)
    out = [infer(f) for f in F[KEYS].to_dict("records")]
    K = pd.DataFrame([o[0] for o in out], index=F.index); K["trace"] = [",".join(o[1]) for o in out]
    blocked = K.eligible.eq(False) if "eligible" in K else pd.Series(False, index=K.index)
    log = {"nguon": nguon_vao, "version_key": VER, "thue_bao_doi_chung": len(DC), "phuong_an_dau_vao": n_in, "thue_bao_dau_vao": len(subs), "thue_bao_bi_chan_R": int(blocked.sum())}
    if blocked.any(): log["ly_do_chan"] = K.loc[blocked, "block_reason"].value_counts().to_dict()

    # Phương án chỉ có EV từ M1 (chưa có mẫu tin / khung giờ từ mô hình CTR) -> luật C, T điền vào
    R["tu_luat"] = R.temp_id.isna() | R.khung_gio.isna()
    for col, src in [("temp_id", "template"), ("khung_gio", "send_slot")]:
        R[col] = R[col].astype(object)
        m = R[col].isna()
        R.loc[m, col] = K[src].reindex(R.loc[m, "subscriber_key"]).values
    log["phuong_an_luat_dien_mau_gio"] = int(R.tu_luat.sum())
    R["temp_id"] = R.temp_id.astype(str)

    # Luật R trên từng phương án: khung giờ hợp lệ, không lặp mẫu tin vừa gửi
    R = R[~R.subscriber_key.isin(K.index[blocked])]
    bad_slot = ~R.khung_gio.astype(str).str[:2].isin(SLOTS)
    # lặp đúng mẫu tin vừa gửi trong vòng 72 giờ trước ngày bắt đầu
    rep = ((R.temp_id.values == F.last_temp_id.reindex(R.subscriber_key).astype(str).values)
           & (F.hours_since_same_template.reindex(R.subscriber_key).values < 72))
    log["phuong_an_loai_khung_gio"] = int(bad_slot.sum()); log["phuong_an_loai_lap_mau_72h"] = int((rep & ~bad_slot).sum())
    R = R[~bad_slot & ~rep]

    # Dự phòng: thuê bao hợp lệ nhưng không còn phương án hợp lệ nào từ mô hình -> luật T, C (tính trước khi cắt quota)
    fb = K.index[~blocked].difference(R.subscriber_key.unique())
    quota_model = max(a.quota - len(fb), 0) if a.quota else None

    # Chọn lượt gửi
    if "send_round" in R:
        P = R.copy()
    else:
        M = (R[~R.tu_luat].sort_values("ev", ascending=False).drop_duplicates(["subscriber_key", "temp_id"])
               .assign(send_round=lambda d: d.groupby("subscriber_key").cumcount() + 1).query("send_round <= 4"))
        L = R[R.tu_luat].sort_values("ev", ascending=False).drop_duplicates("subscriber_key")   # cùng mẫu, cách 7 ngày
        L = pd.concat([L.assign(send_round=k) for k in range(1, 5)], ignore_index=True)
        P = pd.concat([M, L], ignore_index=True)
        P["ev_adj"] = P.ev * 0.6 ** (P.send_round - 1)
        P = P.nlargest(quota_model, "ev_adj") if quota_model is not None else P
        # đảm bảo lượt liên tục (có lượt k thì có lượt k-1)
        P = P.sort_values(["subscriber_key", "send_round"])
        P["send_round"] = P.groupby("subscriber_key").cumcount() + 1
    P["nguon"] = np.where(P.tu_luat, "mo_hinh_M1_luat_TC", "mo_hinh")

    if len(fb):
        P = pd.concat([P, pd.DataFrame({"subscriber_key": fb, "temp_id": K.loc[fb, "template"].values,
                                         "khung_gio": K.loc[fb, "send_slot"].values, "ev": np.nan,
                                         "send_round": 1, "nguon": "luat_du_phong", "tu_luat": True})], ignore_index=True)
    log["thue_bao_dung_luat_du_phong"] = int(len(fb))

    # Luật V (mệnh giá), D (ngày gửi lượt 1), vết luật
    sk = P.subscriber_key
    by_dow = start + pd.to_timedelta((F.pref_dow - start.dayofweek) % 7, unit="D")
    d1 = pd.Series(np.where(K.date_rule == "Theo chu kỳ mua lại", F.exp_next_buy, by_dow), index=K.index)
    P["send_date"] = pd.to_datetime(d1.reindex(sk).values) + pd.to_timedelta(7 * (P.send_round - 1), unit="D")
    P["denomination_vnd"] = K.denom.reindex(sk).values
    P["fired_rules"] = K.trace.reindex(sk).values + np.where(P.nguon == "luat_du_phong", "", ",MODEL")

    plan = pd.DataFrame({"subscriber_key": sk.values, "send_round": P.send_round.values,
                         "date_key": P.send_date.dt.strftime("%Y%m%d").astype(int).values,
                         "time_key": P.khung_gio.astype(str).str[:2].map(SLOTS).values,
                         "template_code": P.temp_id.values, "denomination_vnd": P.denomination_vnd.values,
                         "campaign_key": None, "version_key": VER, "fired_rules": P.fired_rules.values,
                         "source": P.nguon.values, "ev": P.ev.values,
                         "routing_branch": nhanh.reindex(sk).values, "is_control_group": 0})
    log["tap_ban_so_tin"] = len(plan); log["tap_ban_so_thue_bao"] = int(plan.subscriber_key.nunique())
    log["so_tin_theo_luot"] = plan.send_round.value_counts().sort_index().to_dict()
    gui = plan.copy()
    if len(DC):   # dòng đối chứng: send_round 0, không mẫu tin, không giờ gửi
        plan = pd.concat([plan, pd.DataFrame({
            "subscriber_key": DC.subscriber_key.values, "send_round": 0, "date_key": int(start.strftime("%Y%m%d")),
            "time_key": None, "template_code": "CONTROL", "denomination_vnd": np.nan, "campaign_key": None,
            "version_key": VER, "fired_rules": "CONTROL", "source": "doi_chung", "ev": np.nan,
            "routing_branch": DC.routing_branch.values, "is_control_group": 1})], ignore_index=True)
    # Ghi theo phiên bản: xoá dòng cùng version_key rồi nối (giữ các phiên bản khác để so sánh)
    if vd.exists("plan"):
        vd.execute("DELETE FROM {plan} WHERE version_key = ?", [VER])
    vd.write(plan, "plan", mode="append")
    if vd.exists("version") and not len(vd.query("SELECT 1 FROM {version} WHERE version_key = ?", [VER])):
        vd.write(pd.DataFrame([{"version_key": VER, "model_name": "Mô hình (bước 3) + luật", "model_version": None,
                                "kb_version": KB["meta"]["version"], "train_T0": None, "score_T": T.date(),
                                "note": f"Tập bắn sau phân hệ tri thức, nguồn: {nguon_vao}"}]), "version", mode="append")
    gui.to_csv("out/tap_ban_cuoi.csv.gz", index=False, compression="gzip")
    json.dump(log, open("out/nhat_ky_ap_luat.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(log, ensure_ascii=False, indent=1, default=int)); print(f"({time.time()-t0:.0f} s)")
    print(f"Đã ghi fact_send_plan (version_key = {VER}, {len(DC):,} dòng đối chứng) · tap_ban_cuoi.csv.gz · nhat_ky_ap_luat.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ranking", nargs="?")
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--quota", type=int, default=300_000); ap.add_argument("--start", default="2026-09-11")
    main(ap.parse_args())
