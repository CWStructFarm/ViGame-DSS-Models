# Vigame SMS DSS — Phân hệ Quản trị Mô hình & Tối ưu Quyết định (MBMS v2.1)

Phân hệ học máy, suy luận nhân quả, tối ưu phân bổ ngân sách và quản trị vòng đời mô hình (**Model Base Management System — MBMS**) phục vụ chiến dịch tiếp thị SMS Garena trên hạ tầng dữ liệu viễn thông Vigame (Nhóm 3 — Đại học Bách khoa Hà Nội).

---

## 1. Kiến trúc 4 mô-đun & Điểm nổi bật v2.1

Hệ thống được thiết kế bám sát kiến trúc **4 mô-đun chức năng** của Phân hệ Quản trị Mô hình, kết hợp lớp hợp đồng lược đồ (`VigameDataContract`) giúp phân hệ mô hình vận hành độc lập với hạ tầng lưu trữ vật lý và dễ dàng tích hợp vào luồng ETL thật:

### Mô-đun 1: Kho Mô hình (`src/models/`, `src/optimization/quota_solver.py`)
Tập hợp các mô hình toán học được chia thành **3 nhóm vai trò**:
* **Nhóm Mô hình Nhân quả & Dự đoán (`Causal & Predictive Models`):**
  * **`M1_HURDLE` (`hurdle_m1.py`):** Mô hình Two-Stage Hurdle dự đoán xác suất thanh toán 30 ngày (`LightGBM` + hiệu chuẩn Out-of-Fold Isotonic/Platt) và ước lượng mệnh giá nạp kỳ vọng $\hat{v}(x_i)$ (`Gamma GLM / LightGBM Gamma`).
  * **`M2_CTR_STO` (`ctr_sto.py`):** Dự đoán xác suất nhấp $\hat{p}_{\text{ctr}}(x_i, m, t)$ kết hợp đặc trưng thời gian tuần hoàn Fourier (chu kỳ 24h/12h) và tìm tổ hợp `(mẫu tin T01–T09, khung giờ S1–S5)` tối ưu.
  * **`M3_UPLIFT` (`uplift.py`):** Ước lượng tác động gia tăng trung bình có điều kiện $\hat{\tau}(x_i)$ bằng 3 bộ ước lượng (`T-Learner`, `X-Learner`, `DR-Learner` Cross-Fitting), tự động phân khúc `Persuadable`, `Neutral` và loại bỏ nhóm phản ứng ngược (`Sleeping_Dog`).
  * **`M4_DROPOFF` (`funnel_dropoff.py`):** Dự đoán xác suất rời bỏ phễu sau khi nhấp liên kết để cá nhân hóa tỷ lệ hoàn tất thanh toán $\hat{r}_{\text{pay}}(i) = 1 - P(\text{dropoff} \mid \text{click}, x_i)$.
* **Nhóm Mô hình Học thích ứng (`Adaptive Learning Models`):**
  * **`M5_CMAB` (`bandits.py`):** Thuật toán `Disjoint LinUCB` và `Contextual Thompson Sampling` cân bằng tự động giữa khai thác mẫu tin chuyển đổi cao và khám phá mẫu tin mới nhằm tối thiểu hóa hối tiếc tích lũy.
* **Nhóm Mô hình Tối ưu hóa Quyết định (`Optimization Models`):**
  * **`M6_MILP` (`quota_solver.py`):** Bộ giải Quy hoạch Tuyến tính Nguyên hỗn hợp (`Block-MILP Branch-and-Cut` qua HiGHS/SciPy và `Constrained Decay-Greedy`) chọn bộ ba `(Thuê bao i, Mẫu tin m, Khung giờ t)` tối đa hóa tổng doanh thu gia tăng kỳ vọng.

### Mô-đun 2: Danh mục Mô hình (`config/model_registry.json`, `src/data/data_contract.py`)
* Lưu trữ siêu dữ liệu định danh toàn bộ mô hình: cấu trúc biến đầu vào $(X)$, biến đầu ra $(\hat{\tau}, \hat{p}_{\text{ctr}}, \hat{v})$, phiên bản mô hình (`Model Versioning`) và lớp hợp đồng lược đồ `VigameDataContract` tự động chuẩn hóa kiểu `float32`, điền giá trị mặc định cho cột thiếu.
* **Quy tắc định tuyến mô hình (`Model Routing`):** Tự động phân luồng thuê bao theo nguồn dữ liệu:
  * `ROUTE_DCB_ACTIVE` (`ever_garena == 1` hoặc `g_n_90d > 0`): Chạy chuỗi đầy đủ `M1 Hurdle + Uplift CATE + CTR/STO + Drop-off`.
  * `ROUTE_888_COLDSTART` (`ever_garena == 0` và `has_888 == 1`): Định tuyến qua khám phá `Contextual Bandits (LinUCB/TS)` kết hợp mệnh giá khởi điểm `V0 = 20,000đ`.
  * `ROUTE_GENERAL_COLDSTART`: Thuê bao mới chưa có lịch sử giao dịch, ưu tiên nhóm `Persuadable` theo đặc trưng viễn thông.

### Mô-đun 3: Hệ Quản trị Kho Mô hình (`src/mbms/`)
* **Huấn luyện & Hiệu chuẩn (`Training & Calibration`):** Tự động huấn luyện trên dữ liệu lịch sử, hiệu chuẩn xác suất đầu ra không rò rỉ (`OOF Isotonic/Platt`) và tách ngẫu nhiên có phân tầng **12% nhóm đối chứng (`is_control_group = 1`)** khi lập lịch gửi để đảm bảo tính khách quan khi đo lường Uplift.
* **Giám sát & Tái huấn luyện (`Monitoring & Retraining`):** Đo lường toàn bộ chỉ số Bảng 9.1 (`AUC-ROC`, `PR-AUC`, `RIG`, `Lift@5%`, `ECE`, `AUUC`, `Qini`, `MRR`, `NDCG@3`), giám sát trôi dạt đa chiều (`Score PSI/KL`, `Feature Drift`, `AUC Decay`) và tự động kích hoạt quy trình tái huấn luyện khi vượt ngưỡng Drift hoặc khi Garena phát hành phiên bản mới (`garena_ob_version`, ví dụ `OB46 -> OB47`).

### Mô-đun 4: Bộ Thực thi, Tích hợp & Điều phối (`src/optimization/ev_engine.py`, `pipelines/`, `run_all.py`)
* **Tích hợp đầu ra mô hình (`Model Integration`):** Kết hợp tác động gia tăng chuyển đổi $\hat{\tau}_{\text{conv}}(x_i, m, t)$ với mệnh giá kỳ vọng $\hat{v}(x_i)$ thành điểm ưu tiên kinh tế thống nhất:
  $$\text{EIV}(i, m, t) = \hat{\tau}_{\text{conv}}(x_i, m, t) \times \hat{v}(x_i)$$
* **Điều phối thực thi & Giao tiếp biên (`Command & Execution`):** Áp đặt các điều kiện ràng buộc từ **Phân hệ Tri thức** (`knowledge_constraints`: hạn mức `300,000` SMS, tối đa `4` lượt/thuê bao với suy giảm $\delta = 0.6$, trần công suất 5 khung giờ `S1–S5`, loại trừ *Sleeping Dogs*) vào bài toán tối ưu; xuất lịch gửi và tiếp nhận tín hiệu phản hồi thực tế (**Ground Truth**) qua `step5_feedback_loop.py` để cập nhật `LinUCB` và phản hồi ngược về **MBMS**.

---

## 2. Cấu trúc thư mục dự án

```text
vigame-dss-models/
├── config/                     # Tham số chiến dịch, ràng buộc Tri thức (campaign_params.json) & Model Directory (model_registry.json)
├── data/
│   ├── raw/                    # Dữ liệu thô viễn thông / Garena (không đẩy lên Git)
│   └── processed/              # Các tệp Parquet đặc trưng (train/valid/score) & bảng ánh xạ ma_thue_bao.parquet
├── out/                        # Kho dữ liệu cục bộ (dwh.duckdb), trọng số (artifacts/) & kết quả xếp hạng CSV
├── src/
│   ├── data/                   # Hợp đồng lược đồ (data_contract.py), kết nối DWH (vigame_data.py) & bộ sinh phễu
│   ├── models/                 # Kho Mô hình: hurdle_m1, ctr_sto, uplift, funnel_dropoff, bandits
│   ├── optimization/           # Động cơ Model Routing & EIV(i,m,t) (ev_engine.py) + Bộ giải tối ưu (quota_solver.py)
│   └── mbms/                   # Hiệu chuẩn OOF, đo lường Bảng 9.1, giám sát Drift & quản trị Registry/OB Update
├── pipelines/                  # Kịch bản thực thi tuần tự từ Bước 0 đến Bước 5
├── reports/                    # Báo cáo chỉ số (metrics_summary.csv), drift, độ quan trọng đặc trưng & biểu đồ 4 ô
└── run_all.py                  # Trình điều phối tổng hợp toàn bộ quy trình
```

---

## 3. Cài đặt môi trường

Yêu cầu **Python 3.11+** (khuyến nghị Python 3.12–3.14). Mở PowerShell tại thư mục gốc `vigame-dss-models/` và thực hiện:

```powershell
# 1. Tạo môi trường ảo chuẩn Windows bằng Python Launcher (tránh xung đột MSYS2)
py -m venv .venv

# 2. Nâng cấp pip và cài đặt toàn bộ thư viện phụ thuộc vào .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Trên Linux/macOS, dùng `python3 -m venv .venv` và `./.venv/bin/python -m pip install -r requirements.txt`).*

---

## 4. Hướng dẫn vận hành nhanh (Quickstart)

### Chạy toàn bộ quy trình, thiết lập Baseline MBMS & đồng bộ Ground Truth
Dùng cho lần chạy đầu tiên để khởi tạo kho `out/dwh.duckdb`, huấn luyện 5 nhóm mô hình, chấm điểm tối ưu `300,000` SMS (kèm tách `12%` Control Group), ghi nhận chuẩn vào `config/model_registry.json` và chạy vòng phản hồi Ground Truth:

```powershell
.\.venv\Scripts\python.exe run_all.py --set-baseline --run-feedback
```

### Các chế độ vận hành định kỳ
* **Khi đã có sẵn kho dữ liệu DWH (từ ETL thật hoặc đã chạy Bước 0 trước đó):**
  ```powershell
  .\.venv\Scripts\python.exe run_all.py --skip-dwh
  ```
* **Chỉ chấm điểm lại tập thuê bao mới & kiểm định sức khỏe mô hình (tự động tái huấn luyện nếu phát hiện Drift hoặc `garena_ob_version` mới):**
  ```powershell
  .\.venv\Scripts\python.exe run_all.py --skip-dwh --skip-train
  ```

### Chạy độc lập từng bước trong `pipelines/`

| Bước | Lệnh thực thi | Chức năng chính |
| :--- | :--- | :--- |
| **Bước 0** | `.\.venv\Scripts\python.exe pipelines/step0_build_dwh.py` | Khởi tạo `out/dwh.duckdb` và nạp dữ liệu phễu mô phỏng theo quy luật nhân quả (bỏ qua khi dùng ETL thật). |
| **Bước 1** | `.\.venv\Scripts\python.exe pipelines/step1_etl_real_funnel.py` | Khung kết nối ETL kéo log phễu thật từ MySQL `vam` (`TEMP_ID <= 1284`) vào DWH. |
| **Bước 2** | `.\.venv\Scripts\python.exe pipelines/step2_train_models.py` | Huấn luyện đồng bộ 5 nhóm mô hình, ghi nhận phiên bản `OB` vào MBMS và xuất `reports/feature_importance.csv`. |
| **Bước 3** | `.\.venv\Scripts\python.exe pipelines/step3_score_and_rank.py` | Chạy `Model Routing`, tính $\text{EIV}(i,m,t)$, tách `12%` Control Holdout, tối ưu phân bổ 300k SMS & ghi DWH. |
| **Bước 4** | `.\.venv\Scripts\python.exe pipelines/step4_evaluate_suite.py` | Kiểm định chỉ số Bảng 9.1, giám sát Drift đa chiều, cập nhật MBMS Registry và vẽ biểu đồ 4 ô. |
| **Bước 5** | `.\.venv\Scripts\python.exe pipelines/step5_feedback_loop.py` | Tiếp nhận phản hồi thực tế (`Ground Truth`), đo Uplift thực tế, cập nhật `LinUCB` và đồng bộ về MBMS. |

---

## 5. Điểm tích hợp ETL, DWH & Vòng lặp Ground Truth

Khi triển khai hệ thống ETL và kho dữ liệu vật lý thật, chỉ cần cấu hình biến môi trường mà **không cần chỉnh sửa mã nguồn mô hình**:

### Cấu hình kết nối kho dữ liệu
* **Mặc định (DuckDB cục bộ):**
  ```powershell
  $env:VIGAME_BACKEND = "duckdb"
  $env:VIGAME_DB = "out/dwh.duckdb"
  $env:VIGAME_PROCESSED_DIR = "data/processed"
  ```
* **Kết nối trực tiếp MySQL DWH:**
  ```powershell
  $env:VIGAME_BACKEND = "mysql"
  $env:VIGAME_MYSQL_URL = "mysql+pymysql://user:password@host:3306/vigame_dwh"
  ```

### Giao ước bảng đầu vào & đầu ra DWH

1. **Dữ liệu đầu vào từ ETL:**
   * Bảng ánh xạ định danh `dim_subscriber` (hoặc `data/processed/ma_thue_bao.parquet`) gồm `subscriber_key`, `msisdn_hash`.
   * Bảng lịch sử chiến dịch `fact_campaign_funnel` gồm các cột bắt buộc: `subscriber_key`, `template_code`, `send_slot`, `sent_ts`, `is_control_group`, `clicked`, `paid`, `amount_vnd`.
   * Bảng phản hồi chiến dịch mới `fact_campaign_feedback` (tùy chọn, dùng cho Bước 5 Ground Truth) gồm `subscriber_key`, `clicked`, `paid`, `amount_vnd`.
   * Các bảng/Parquet đặc trưng theo mốc thời gian (`dac_trung_train_<t_train>.parquet`, `dac_trung_valid_<t_valid>.parquet`, `dac_trung_score_<t_score>.parquet`) chứa `subscriber_key` và các biến hành vi số.

2. **Dữ liệu đầu ra tự động ghi vào DWH & thư mục `out/`, `reports/`:**
   * **Bảng DWH `fact_propensity_score`:** Nhánh định tuyến `routing_branch` (`DCB_ACTIVE` / `888_COLDSTART` / `GENERAL_COLDSTART`), xác suất mua M1, mệnh giá nạp kỳ vọng $\hat{v}(x_i)$, CTR tối ưu, tỷ lệ thanh toán cá nhân hóa $\hat{r}_{\text{pay}}(i)$, phân khúc Uplift CATE, tác động gia tăng chuyển đổi `tau_conv_best` và điểm ưu tiên kinh tế `eiv_best_vnd`.
   * **Bảng DWH `fact_send_plan` & Tệp `out/xep_hang_trung_calibrated.csv`:** Danh sách `300,000` lượt gửi tối ưu (`is_control_group = 0`) kèm `msisdn_hash`, `temp_id`, `khung_gio` (`S1–S5`), `ev` và lượt gửi `send_round` (`1–4`), cùng danh sách `12%` thuê bao đối chứng (`is_control_group = 1`) lưu trong DWH để đối soát Uplift thực tế.
   * **Tệp `out/xep_hang_trung.csv`:** Phương án xếp hạng dự phòng chỉ sử dụng mô hình M1 Propensity.
   * **Bảng DWH `fact_model_registry_log` & `fact_drift_report`:** Nhật ký kiểm toán chỉ số Bảng 9.1 theo từng phiên bản `OB`, biến động PSI từng đặc trưng (`reports/feature_drift.csv`) và biểu đồ kiểm định (`reports/figures/dss_model_overview.png`).

---

## 6. Phân hệ dữ liệu & phân hệ tri thức

Các thư mục dưới đây dùng chung `src/data/vigame_data.py`, **chạy từ thư mục gốc kho** và đọc/ghi cùng kho `out/dwh.duckdb` (đổi bằng biến `VIGAME_DB`).

| Thư mục | Tệp | Chức năng |
| :--- | :--- | :--- |
| `etl/` | `01_etl_dwh.py` | ETL DCB_REG → kho Kimball (7 fact × 8 dim) `out/dwh.duckdb`, cuối cùng gọi `luoc_do.hop_nhat()` |
| | `luoc_do.py` | Lược đồ hợp nhất cho bảng đầu ra + view `v_funnel_mo_hinh`; chạy riêng để nâng cấp kho cũ (chạy lại bao nhiêu lần cũng được) |
| | `gom_888.py` | Nạp giao dịch nguồn 888 (FF, LQ) vào `src_888` |
| | `dac_trung.py` | Bảng đặc trưng 3 mốc T0 (48 biến) → `data/processed/` (`--export`); so sánh có/không 888 (`--ablation`) |
| | `kiem_dinh_888.py` | Kiểm định giá trị gia tăng của 17 biến 888 với M1: 5 hạt giống, bootstrap ghép cặp theo nhóm thuê bao (chỉ đọc `data/processed/`) |
| | `mo_phong_chien_dich.py` | Sinh 5 chiến dịch **mô phỏng** (`campaign_key` 9001–9099) để chạy thử; `--xoa` để gỡ khi có dữ liệu thật |
| `knowledge/` | `knowledge_base.json` | Cơ sở tri thức 30 luật IF–THEN (nhóm R, T, D, C, V, E) |
| | `ap_luat_tap_ban.py` | **Bước 4a – áp luật:** đọc `fact_model_ranking` (hoặc file CSV), lọc và hoàn thiện → `fact_send_plan` cùng `version_key`, giữ dòng đối chứng; `out/tap_ban_cuoi.csv.gz`, `out/nhat_ky_ap_luat.json` |
| `ui_export/` | `xuat_cho_giao_dien.py` | **Bước 4b – xuất giao diện:** phiên bản tập bắn mới nhất (`--version N` để chọn) → `out/GiaoDien/` |
| `notebooks/` | `ChayMoHinh_DeXuat_TapBan.ipynb` | Notebook M1 + luật (phiên bản 1, để đối chiếu) |

### Bảng đầu ra – mỗi bảng chỉ một phân hệ ghi

| Bảng (tên logic) | Ai ghi | Một dòng là | Cách ghi |
| :--- | :--- | :--- | :--- |
| `dim_version` (`version`) | Bước 3 (một dòng mỗi lần chạy) | một lần chạy, kèm `run_id` | append |
| `fact_propensity_score` (`score`) | Bước 3 | thuê bao × lần chạy; có `version_key`, `date_key`, `tier` | xoá theo `version_key` rồi append |
| `fact_model_ranking` (`ranking`) | Bước 3 | phương án thuê bao × mẫu tin × khung giờ, kèm nhóm đối chứng (tỉ lệ `control_group_ratio` trong `config/campaign_params.json`) (`is_control_group = 1`); `send_round` nên để trống | xoá theo `version_key` rồi append |
| `fact_send_plan` (`plan`) | Bước 4a | một tin sẽ gửi (thuê bao × lượt); đối chứng: `send_round = 0`, `template_code = 'CONTROL'` | xoá theo `version_key` rồi append |
| `v_funnel_mo_hinh` (`funnel_mh`) | View của kho | `fact_campaign_funnel` đổi sang đúng `FUNNEL_REQUIRED_COLS` | — |

```python
vd.execute("DELETE FROM {score} WHERE version_key = ?", [vk])   # bỏ qua nếu bảng chưa có
vd.write(score_df, "score", mode="append")                        # INSERT BY NAME
```

Thứ tự chạy một vòng chiến dịch (dữ liệu thô đặt ở `data/raw/`, không đẩy lên Git):

```bash
python etl/01_etl_dwh.py data/raw/<tệp DCB_REG>.csv.gz       # kho cũ: chỉ cần python etl/luoc_do.py
python etl/gom_888.py data/raw/<tệp GAME_BUNDLE>.csv.gz
python etl/dac_trung.py --export
python run_all.py --skip-dwh                                  # Bước 2–4 (KHÔNG chạy Bước 0 trên kho thật)
python knowledge/ap_luat_tap_ban.py                           # Bước 4a: đọc fact_model_ranking, version mới nhất
python ui_export/xuat_cho_giao_dien.py                        # Bước 4b
# ... gửi tin, ETL nạp kết quả vào fact_campaign_funnel ...
python run_all.py --skip-dwh --skip-train --run-feedback      # Bước 5: phản hồi Ground Truth
```

`ap_luat_tap_ban.py` vẫn nhận file CSV (`python knowledge/ap_luat_tap_ban.py out/xep_hang_trung_calibrated.csv --version 2`). `temp_id` dạng 1201–1209, `T01`–`T09` hay mã đầy đủ (`T01_FF_LEVELUP`) đều được; để trống thì luật C, T tự điền mẫu tin và khung giờ. Có `send_round` thì giữ cách chia lượt của mô hình; để trống thì bước 4a chia lượt sau khi lọc (không phí quota).

**Phân hệ mô hình cần đổi để khớp lược đồ trên:**

* Bước 2–5 đọc phễu qua `read("funnel_mh")` / `{funnel_mh}` thay cho `funnel` (đã kiểm tra: `validate_funnel_events` trả `is_valid=True`).
* Bước 3 thêm `version_key`, `date_key` (và `tier` nếu muốn) vào bảng điểm; ghi xếp hạng vào `ranking` thay cho `plan`; thêm một dòng `dim_version`.
* Bước 5 lọc `plan` theo `version_key` của chiến dịch và lấy `template_code.str[:3]` trước khi ghép với T01–T09.
* Ràng buộc gửi tin (quota, số lượt, δ, khung giờ) đang khai báo ở cả `config/campaign_params.json` (`knowledge_constraints`) và `knowledge/knowledge_base.json`.
