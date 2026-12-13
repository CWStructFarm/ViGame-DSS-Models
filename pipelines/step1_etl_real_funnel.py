"""
[KHUNG CHO DU LIEU THAT TU HOANG - CHUA CHAY DUOC NGAY]
Buoc 1: Keo du lieu CTR & pheu that tu MySQL vam (cac bang HOANG_* hoac log VAS),
tinh CTR & r_pay tren TEMP_ID <= 1284 va cap nhat vao out/dwh.duckdb.
"""
import numpy as np
import pandas as pd

# Dien thong tin ket noi MySQL database 'vam' khi Hoang cap quyen
MYSQL_URL = "mysql+pymysql://USER:PASSWORD@HOST:3306/vam"
WHALE_G0_HASHES = set()  # Bo sung danh sach ~10 thue bao ca voi G0 khi co tu Hoang


def run_real_funnel_etl():
    raise NotImplementedError(
        "Chua co du lieu log that (HOANG_TRAINING_DATA / MT_QUEUE / USER_ACTIVITY_LOGS) tu Hoang. "
        "Vui long dung step0_build_dwh.py de chay tren kho du lieu mo phong truoc."
    )


if __name__ == "__main__":
    run_real_funnel_etl()
