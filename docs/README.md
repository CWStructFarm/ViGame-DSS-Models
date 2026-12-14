# Vigame SMS DSS — Phân hệ Quản trị Mô hình & Tối ưu Quyết định (MBMS v2.0)

Phân hệ học máy, suy luận nhân quả, tối ưu phân bổ ngân sách và quản trị vòng đời mô hình (**Model Base Management System — MBMS**) phục vụ chiến dịch tiếp thị SMS Garena trên hạ tầng dữ liệu viễn thông Vigame (Nhóm 3 — Đại học Bách khoa Hà Nội).

---

## 1. Kiến trúc tổng thể & Điểm nổi bật v2.0

Hệ thống được thiết kế theo kiến trúc **5 tầng tách biệt**, sử dụng lớp hợp đồng lược đồ (`VigameDataContract`) làm vùng đệm trung gian giúp phân hệ mô hình vận hành độc lập với hạ tầng lưu trữ vật lý và dễ dàng tích hợp vào luồng ETL thật:

1. **Tầng Cấu hình & Hợp đồng Dữ liệu (`config/`, `src/data/`):**
   * Quản lý tập trung toàn bộ tham số chiến dịch (`quota = 300,000` SMS, tối đa `4` lượt/thuê bao, hệ số suy giảm $\delta = 0.6$, trần công suất 5 khung giờ `S1–S5`) tại `config/campaign_params.json`.
   * Tự động chuẩn hóa cột, ép kiểu `float32` an toàn và điền giá trị mặc định cho các đặc trưng hành vi chưa có từ ETL thông qua `src/data/data_contract.py`.
   * Hỗ trợ chuyển đổi liền mạch giữa tệp `Parquet`, kho cục bộ `DuckDB` và `MySQL` qua biến môi trường.

2. **Tầng Kho Mô hình (`src/models/` — 5 nhóm thuật toán):**
   * **`M1_HURDLE` (`hurdle_m1.py`):** Mô hình Two-Stage Hurdle dự đoán xác suất nạp Garena 30 ngày (`LightGBM` + hiệu chuẩn Out-of-Fold Isotonic/Platt) và ước lượng mệnh giá nạp kỳ vọng (`Gamma GLM / LightGBM Gamma`).
   * **`M2_CTR_STO` (`ctr_sto.py`):** Dự đoán tỷ lệ nhấp $\hat{p}_{\text{click}}(i, t, s)$ kết hợp đặc trưng thời gian tuần hoàn Fourier (chu kỳ 24h/12h) và tìm kiếm tổ hợp `(mẫu tin T01–T09, khung giờ S1–S5)` tối ưu cho từng thuê bao.
   * **`M3_UPLIFT` (`uplift.py`):** Ước lượng tác động nhân quả thuần $\text{CATE}(x)$ bằng 3 bộ ước lượng (`T-Learner`, `X-Learner`, `DR-Learner` Cross-Fitting), tự động phân khúc `Persuadable`, `Neutral` và loại bỏ nhóm phản tác dụng (`Sleeping_Dog`).
   * **`M4_DROPOFF` (`funnel_dropoff.py`):** Dự đoán xác suất rời bỏ sau khi nhấp liên kết để cá nhân hóa tỷ lệ hoàn tất thanh toán $\hat{r}_{\text{pay}}(i) = 1 - P(\text{dropoff} \mid \text{click}, x_i)$.
   * **`M5_CMAB` (`bandits.py`):** Học thích ứng đa tay bối cảnh (`Disjoint LinUCB` & `Contextual Thompson Sampling`) tính toán biên độ khám phá UCB có kiểm soát cho các mẫu tin.

3. **Tầng Suy luận Hợp nhất & Tối ưu Quyết định (`src/optimization/`):**
   * **`EVEngine` (`ev_engine.py`):** Kết nối đầu ra của cả 5 nhóm mô hình thành hàm giá trị kinh tế thống nhất:
     $$\text{EV}(i, t, s) = \hat{p}_{\text{click, eff}}(i, t, s) \times \hat{r}_{\text{pay}}(i) \times \hat{v}(i) \times m_{\text{uplift}}(i)$$
   * **`QuotaSolver` (`quota_solver.py`):** Giải bài toán phân bổ đa lượt có ràng buộc trần công suất khung giờ (`Constrained Decay-Greedy`) và kiểm định độ tối ưu toàn cục bằng quy hoạch nguyên hỗn hợp `MILP Branch-and-Cut` (HiGHS/SciPy).

4. **Tầng Quản trị Vòng đời Mô hình (`src/mbms/`):**
   * Đo lường toàn bộ chỉ số Bảng 9.1 (`AUC-ROC`, `PR-AUC`, `RIG`, `Lift@5%`, `ECE`, `Max Decile Error`, `AUUC`, `Qini`, `HitRate@k`, `MRR`, `NDCG@3`).
   * Giám sát trôi dạt đa chiều (`Score PSI/KL`, `Feature Drift` trên từng biến đầu vào, `AUC Decay`) và tự động cập nhật trạng thái (`HEALTHY`, `WARNING_DRIFT`, `RETRAIN_REQUIRED`) vào `config/model_registry.json` cùng báo cáo kiểm toán `reports/mbms_audit.json`.

---

## 2. Cấu trúc thư mục dự án

```text
vigame-dss-models/
├── config/                     # Tham số chiến dịch (campaign_params.json) & sổ đăng ký mô hình (model_registry.json)
├── data/
│   ├── raw/                    # Dữ liệu thô viễn thông / Garena (không đẩy lên Git)
│   └── processed/              # Các tệp Parquet đặc trưng (train/valid/score) & bảng ánh xạ ma_thue_bao.parquet
├── out/                        # Kho dữ liệu cục bộ (dwh.duckdb), trọng số (artifacts/) & kết quả xếp hạng CSV
├── src/
│   ├── data/                   # Hợp đồng lược đồ (data_contract.py), kết nối DWH (vigame_data.py) & bộ sinh phễu
│   ├── models/                 # 5 nhóm mô hình (hurdle_m1, ctr_sto, uplift, funnel_dropoff, bandits)
│   ├── optimization/           # Động cơ định giá EVEngine & bộ giải tối ưu QuotaSolver
│   └── mbms/                   # Hiệu chuẩn xác suất, đo lường Bảng 9.1, giám sát Drift & quản trị Registry
├── pipelines/                  # Kịch bản thực thi tuần tự từ Bước 0 đến Bước 4
├── reports/                    # Báo cáo chỉ số (metrics_summary.csv), drift, độ quan trọng đặc trưng & biểu đồ
└── run_all.py                  # Trình điều phối tổng hợp toàn bộ quy trình
```

---

## 3. Cài đặt môi trường

Yêu cầu **Python 3.11+** (khuyến nghị Python 3.12–3.14 trên Windows/Linux). Mở terminal tại thư mục gốc `vigame-dss-models/` và thực hiện:

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv

# Trên Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Trên Linux / macOS / MSYS2:
# source .venv/bin/activate

# 2. Cài đặt các thư viện phụ thuộc
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Hướng dẫn vận hành nhanh (Quickstart)

### Chạy toàn bộ quy trình & thiết lập chuẩn Baseline MBMS
Dùng cho lần chạy đầu tiên để khởi tạo kho `out/dwh.duckdb`, huấn luyện 5 nhóm mô hình, chấm điểm tối ưu `300,000` SMS và ghi nhận chỉ số chuẩn vào `config/model_registry.json`:

```bash
python run_all.py --set-baseline
```

### Các chế độ vận hành định kỳ
* **Khi đã có sẵn kho dữ liệu DWH (từ ETL thật hoặc đã chạy Bước 0 trước đó):**
  ```bash
  python run_all.py --skip-dwh
  ```
* **Chỉ chấm điểm lại tập thuê bao mới & kiểm định sức khỏe mô hình (không huấn luyện lại):**
  ```bash
  python run_all.py --skip-dwh --skip-train
  ```

### Chạy độc lập từng bước trong `pipelines/`

| Bước | Lệnh thực thi | Chức năng chính |
| :--- | :--- | :--- |
| **Bước 0** | `python pipelines/step0_build_dwh.py` | Khởi tạo `out/dwh.duckdb` và nạp dữ liệu phễu mô phỏng theo quy luật nhân quả (bỏ qua khi dùng ETL thật). |
| **Bước 1** | `python pipelines/step1_etl_real_funnel.py` | Khung kết nối ETL kéo log phễu thật từ MySQL `vam` (`TEMP_ID <= 1284`) vào DWH. |
| **Bước 2** | `python pipelines/step2_train_models.py` | Huấn luyện đồng bộ 5 nhóm mô hình, lưu `out/artifacts/trained_models.pkl` và xuất `reports/feature_importance.csv`. |
| **Bước 3** | `python pipelines/step3_score_and_rank.py` | Chấm điểm qua `EVEngine`, tối ưu phân bổ 300k SMS, xuất CSV và ghi bảng kết quả vào DWH. |
| **Bước 4** | `python pipelines/step4_evaluate_suite.py` | Kiểm định chỉ số Bảng 9.1, giám sát Drift đa chiều, cập nhật MBMS Registry và vẽ biểu đồ 4 ô. |

---

## 5. Điểm tích hợp ETL & Lưu trữ vật lý (Plug-and-Play)

Khi triển khai hệ thống ETL và kho dữ liệu vật lý thật, chỉ cần cấu hình biến môi trường mà **không cần chỉnh sửa mã nguồn mô hình**:

### Cấu hình kết nối kho dữ liệu
* **Mặc định (DuckDB cục bộ):**
  ```bash
  set VIGAME_BACKEND=duckdb
  set VIGAME_DB=out/dwh.duckdb
  set VIGAME_PROCESSED_DIR=data/processed
  ```
* **Kết nối trực tiếp MySQL DWH:**
  ```bash
  set VIGAME_BACKEND=mysql
  set VIGAME_MYSQL_URL=mysql+pymysql://user:password@host:3306/vigame_dwh
  ```

### Giao ước bảng đầu vào & đầu ra DWH

1. **Dữ liệu đầu vào từ ETL:**
   * Bảng ánh xạ định danh `dim_subscriber` (hoặc `data/processed/ma_thue_bao.parquet`) gồm `subscriber_key`, `msisdn_hash`.
   * Bảng lịch sử chiến dịch `fact_campaign_funnel` gồm các cột bắt buộc: `subscriber_key`, `template_code`, `send_slot`, `sent_ts`, `is_control_group`, `clicked`, `paid`, `amount_vnd`.
   * Các bảng/Parquet đặc trưng theo mốc thời gian (`dac_trung_train_<t_train>.parquet`, `dac_trung_valid_<t_valid>.parquet`, `dac_trung_score_<t_score>.parquet`) chứa `subscriber_key` và các biến hành vi số.

2. **Dữ liệu đầu ra tự động ghi vào DWH & thư mục `out/`, `reports/`:**
   * **Bảng DWH `fact_propensity_score`:** Điểm xác suất mua M1, mệnh giá nạp kỳ vọng, CTR tối ưu, tỷ lệ thanh toán cá nhân hóa $r_{\text{pay}}(i)$, phân khúc Uplift CATE và điểm kinh tế `ev_best_vnd` của từng thuê bao.
   * **Bảng DWH `fact_send_plan` & Tệp `out/xep_hang_trung_calibrated.csv`:** Danh sách `300,000` lượt gửi tối ưu kèm `msisdn_hash`, `temp_id`, `khung_gio` (`S1–S5`), `ev` và lượt gửi `send_round` (`1–4`).
   * **Tệp `out/xep_hang_trung.csv`:** Phương án xếp hạng dự phòng chỉ sử dụng mô hình M1 Propensity.
   * **Bảng DWH `fact_model_registry_log` & `fact_drift_report`:** Nhật ký kiểm toán chỉ số Bảng 9.1, biến động PSI từng đặc trưng (`reports/feature_drift.csv`) và biểu đồ kiểm định (`reports/figures/dss_model_overview.png`).
````[cite: 80, 81, 92, 94, 95, 96, 97, 98, 99, 100]
---

## 6. Phân hệ dữ liệu & phân hệ tri thức (Trọng)

Các thư mục dưới đây dùng chung `src/data/vigame_data.py` và **chạy từ thư mục gốc kho**, cùng kho `out/dwh.duckdb`.

| Thư mục | Tệp | Chức năng |
| :--- | :--- | :--- |
| `etl/` | `01_etl_dwh.py` | ETL DCB_REG → kho Kimball (7 fact × 8 dim) `out/dwh.duckdb` |
| | `gom_888.py` | Nạp giao dịch nguồn 888 (FF, LQ) vào `src_888` |
| | `dac_trung.py` | Bảng đặc trưng 3 mốc T0 (48 biến) → `data/processed/` (`--export`), so sánh có/không 888 (`--ablation`) |
| | `mo_phong_chien_dich.py` | Sinh 5 chiến dịch **mô phỏng** (`campaign_key` 9001–9099) để chạy thử; `--xoa` để gỡ khi có dữ liệu thật |
| `knowledge/` | `knowledge_base.json` | Cơ sở tri thức 30 luật IF–THEN (nhóm R, T, D, C, V, E) |
| | `ap_luat_tap_ban.py` | **Bước 5:** áp luật lên xếp hạng của phân hệ mô hình → `fact_send_plan` (version 2), `out/tap_ban_cuoi.csv.gz`, `out/nhat_ky_ap_luat.json` |
| `ui_export/` | `xuat_cho_giao_dien.py` | **Bước 6:** đóng gói kho thu gọn + view cho phân hệ giao diện → `out/GiaoDien/` |
| `notebooks/` | `ChayMoHinh_DeXuat_TapBan.ipynb` | Notebook M1 + luật (phiên bản 1, đối chiếu) |

Thứ tự chạy đầy đủ (dữ liệu thô đặt ở `data/raw/`, không đẩy lên Git):

```bash
python etl/01_etl_dwh.py data/raw/<tệp DCB_REG>.csv.gz
python etl/gom_888.py data/raw/<tệp GAME_BUNDLE>.csv.gz
python etl/dac_trung.py --export
python run_all.py --skip-dwh                         # Bước 2–4 của phân hệ mô hình (KHÔNG chạy Bước 0 trên kho thật)
python knowledge/ap_luat_tap_ban.py out/xep_hang_trung_calibrated.csv
python ui_export/xuat_cho_giao_dien.py
```

> **Chưa khớp:** Bước 2–4 đang đọc `fact_campaign_funnel` theo lược đồ của `synthetic_dwh.py` (`clicked`, `paid`, `template_code`, `send_slot`, `sent_ts`, `amount_vnd`), còn kho thật dùng lược đồ thiết kế (`sms_sent_ts`, `first_click_ts`, `payment_success_ts`, `order_amount_vnd`). Cần thống nhất một lược đồ (hoặc thêm bước chuyển đổi trong `data_contract.py`) trước khi chạy `run_all.py` trên kho thật.

`ap_luat_tap_ban.py` nhận `temp_id` dạng 1201–1209, `T01`–`T09` hoặc mã đầy đủ (`T01_FF_LEVELUP`); để trống thì luật C, T tự điền mẫu tin và khung giờ.
