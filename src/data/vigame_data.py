"""Module truy cap kho du lieu dung chung cho nhom (DuckDB / MySQL)."""
import os
import pandas as pd

CONFIG = {
    "backend": os.environ.get("VIGAME_BACKEND", "duckdb"),
    "duckdb_path": os.environ.get("VIGAME_DB", "out/dwh.duckdb"),
    "mysql_url": os.environ.get("VIGAME_MYSQL_URL", ""),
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
    "src888": "src_888",
}


def _sql(sql_text: str) -> str:
    return sql_text.format(**TABLES)


def _conn(read_only: bool = True):
    if CONFIG["backend"] == "duckdb":
        import duckdb
        return duckdb.connect(CONFIG["duckdb_path"], read_only=read_only)
    from sqlalchemy import create_engine
    return create_engine(CONFIG["mysql_url"])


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


def read(logical_name: str, columns: str = "*") -> pd.DataFrame:
    """Doc toan bo bang theo ten logic."""
    return query(f"SELECT {columns} FROM {{{logical_name}}}")


def write(df: pd.DataFrame, logical_name: str, mode: str = "replace") -> None:
    """Ghi DataFrame vao kho du lieu."""
    table_name = TABLES.get(logical_name, logical_name)
    if CONFIG["backend"] == "duckdb":
        import duckdb
        with duckdb.connect(CONFIG["duckdb_path"]) as conn:
            conn.register("_df", df)
            if mode == "replace":
                conn.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM _df")
            else:
                conn.execute(f"INSERT INTO {table_name} BY NAME SELECT * FROM _df")
    else:
        df.to_sql(table_name, _conn(read_only=False), if_exists=mode, index=False, chunksize=50_000)
