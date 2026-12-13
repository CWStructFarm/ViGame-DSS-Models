# Phân hệ Quản lý Mô hình – Vigame SMS DSS (Nhóm 3)

## 1. Cấu trúc thư mục
- `config/`: Tham số chiến dịch (`campaign_params.json`) và danh mục mô hình (`model_registry.json`).
- `data/processed/`: Đặt 4 tệp Parquet (`dac_trung_train_*.parquet`, `dac_trung_valid_*.parquet`, `dac_trung_score_*.parquet`, `ma_thue_bao.parquet`).
- `src/`: Mã nguồn lõi chia theo 4 mô-đun (`data`, `models`, `optimization`, `mbms`).
- `pipelines/`: Các kịch bản chạy tuần tự từ khởi tạo kho đến xuất bảng xếp hạng và báo cáo chỉ số.

## 2. Thứ tự chạy lệnh từ thư mục gốc dự án
```bash
pip install -r requirements.txt
py pipelines/step0_build_dwh.py
py pipelines/step2_train_models.py
py pipelines/step3_score_and_rank.py
py pipelines/step4_evaluate_suite.py
```
*(Khi nhận được dữ liệu thật từ Hoàng trên MySQL `vam`, điền chuỗi kết nối vào `pipelines/step1_etl_real_funnel.py` và chạy trước `step2`.)*
