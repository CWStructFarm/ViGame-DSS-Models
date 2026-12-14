"""Module truy cap kho du lieu thong nhat (DuckDB / MySQL) va tai du lieu cho mo hinh."""
import os
from pathlib import Path
import pandas as pd

CONFIG = {
    "backend": os.environ.get("VIGAME_BACKEND", "duckdb"),
    "duckdb_path": os.environ.get("VIGAME_DB", "out/dwh.duckdb"),
    "mysql_url": os.environ.get("VIGAME_MYSQL_URL", ""),
    "processed_dir": os.environ.get("VIGAME_PROCESSED_DIR", "data/processed"),
}

TABLES = {
    "txn": "fact_dcb_transaction",
    "sub_month": "fact_subscriber_month",
    "app": "dim_app",
    "product": "dim_product",
    "subscriber": "dim_subscriber",
    "date": "dim_date",
    "time": "dim_time_slot",
    "campaign": "dim_campaign",
    "version": "dim_version",
    "sms": "fact_sms_sent",
    "web": "fact_web_event",
    "funnel": "fact_campaign_funnel",
    "score": "fact_propensity_score",
    "plan": "fact_send_plan",
    "model_log": "fact_model_registry_log",
    "drift_log": "fact_drift_report",
    "src888": "src_888",
}


def _sql(sql_text: str) -> str:
    return sql_text.format(**TABLES)


def _conn(read_only: bool = True):
    if CONFIG["backend"] == "duckdb":
        import duckdb
        db_file = Path(CONFIG["duckdb_path"])
        if not read_only:
            db_file.parent.mkdir(parents=True, exist_ok=True)
        return duckdb.connect(str(db_file), read_only=read_only)
    from sqlalchemy import create_engine
    return create_engine(CONFIG["mysql_url"])


def table_exists(logical_name: str) -> bool:
    """Kiem tra bang vat ly da ton tai trong kho du lieu hay chua."""
    table_name = TABLES.get(logical_name, logical_name)
    if CONFIG["backend"] == "duckdb":
        db_file = Path(CONFIG["duckdb_path"])
        if not db_file.exists():
            return False
        import duckdb
        with duckdb.connect(str(db_file), read_only=True) as conn:
            res = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
                [table_name],
            ).fetchone()
            return bool(res and res[0] > 0)
    from sqlalchemy import inspect
    insp = inspect(_conn(read_only=True))
    return insp.has_table(table_name)


def query(sql_text: str, params=None) -> pd.DataFrame:
    """Thuc thi truy van SELECT va tra ve DataFrame."""
    conn = _conn(read_only=True)
    try:
        if CONFIG["backend"] == "duckdb":
            return conn.execute(_sql(sql_text), params or []).df()
        return pd.read_sql(_sql(sql_text), conn, params=params)
    finally:
        if CONFIG["backend"] == "duckdb":
            conn.close()


def read(logical_name: str, columns: str = "*", where: str = "") -> pd.DataFrame:
    """Doc du lieu theo ten bang logic."""
    clause = f" WHERE {where}" if where else ""
    return query(f"SELECT {columns} FROM {{{logical_name}}}{clause}")


def write(df: pd.DataFrame, logical_name: str, mode: str = "replace") -> None:
    """Ghi DataFrame vao kho du lieu (replace hoac append)."""
    table_name = TABLES.get(logical_name, logical_name)
    if CONFIG["backend"] == "duckdb":
        import duckdb
        db_file = Path(CONFIG["duckdb_path"])
        db_file.parent.mkdir(parents=True, exist_ok=True)
        da_co_bang = table_exists(logical_name)  # kiểm tra trước khi mở kết nối ghi (DuckDB không cho mở song song 2 cấu hình)
        with duckdb.connect(str(db_file), read_only=False) as conn:
            conn.register("_df", df)
            if mode == "replace" or not da_co_bang:
                conn.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM _df")
            else:
                conn.execute(f"INSERT INTO {table_name} BY NAME SELECT * FROM _df")
    else:
        if_exists = "replace" if mode == "replace" else "append"
        df.to_sql(table_name, _conn(read_only=False), if_exists=if_exists, index=False, chunksize=50_000)


def load_parquet_or_table(parquet_name: str, fallback_table: str | None = None, where: str = "") -> pd.DataFrame:
    """Uu tien doc tep Parquet snapshot; neu khong co thi tu dong truy van tu kho DWH."""
    p1 = Path(CONFIG["processed_dir"]) / parquet_name
    p2 = Path(parquet_name)
    if p1.exists():
        return pd.read_parquet(p1)
    if p2.exists():
        return pd.read_parquet(p2)
    if fallback_table and table_exists(fallback_table):
        return read(fallback_table, where=where)
    raise FileNotFoundError(
        f"Khong tim thay nguon du lieu '{parquet_name}' (tai {p1}) cung nhu bang DWH '{fallback_table}'."
    )

# ---------------------------------------------------------------------------
# Bổ sung cho phân hệ dữ liệu / tri thức (etl/, knowledge/, ui_export/) – chỉ thêm, không đổi hàm cũ
# ---------------------------------------------------------------------------
TABLES.setdefault("src888", "src_888")


def exists(logical_name: str) -> bool:
    return table_exists(logical_name)


def count(logical_name: str) -> int:
    return int(query(f"SELECT COUNT(*) AS n FROM {{{logical_name}}}").n[0]) if table_exists(logical_name) else 0


def execute(sql_text: str, params=None) -> None:
    """Chạy DELETE/UPDATE mà không tạo lại bảng (giữ nguyên lược đồ)."""
    if CONFIG["backend"] == "duckdb":
        import duckdb
        with duckdb.connect(CONFIG["duckdb_path"]) as conn:
            conn.execute(_sql(sql_text), params or [])
    else:
        from sqlalchemy import text
        with _conn(read_only=False).begin() as conn:
            conn.execute(text(_sql(sql_text)), params or {})


def load_transactions() -> pd.DataFrame:
    """Giao dịch DCB sạch, kèm thuộc tính ứng dụng và sản phẩm (đầu vào bảng đặc trưng)."""
    tx = query("""
        SELECT f.subscriber_key AS sk, f.txn_ts AS ts, f.amount_vnd AS amt,
               a.app_group, a.is_garena, a.garena_game, a.app_name, p.item_type
        FROM {txn} f JOIN {app} a USING (app_key) JOIN {product} p USING (product_key)""")
    for c in ["app_group", "garena_game", "item_type", "app_name"]:
        tx[c] = tx[c].astype("category")
    return tx


def subscriber_map() -> pd.DataFrame:
    """msisdn_hash <-> subscriber_key."""
    return read("subscriber", "subscriber_key, msisdn_hash")


def inventory() -> pd.DataFrame:
    """Danh sách bảng và số dòng – kiểm tra nhanh kho."""
    return pd.DataFrame([(k, v, count(k)) for k, v in TABLES.items()], columns=["ten_logic", "bang", "so_dong"])
