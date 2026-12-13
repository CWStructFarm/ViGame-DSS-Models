"""Buoc 0: Khoi tao kho du lieu out/dwh.duckdb va nap du lieu pheu mo phong."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.synthetic_dwh import SyntheticDWHBuilder


def main():
    print("1. Dang khoi tao kho du lieu DuckDB (out/dwh.duckdb)...")
    builder = SyntheticDWHBuilder(processed_dir="data/processed", db_path="out/dwh.duckdb")
    stats = builder.build(n_samples=500_000, control_ratio=0.12)
    print(f"Hoan tat nap kho: {stats['total_rows']:,} ban ghi | SMS can thiep: {stats['sent_sms']:,}")
    print(f"Chi so pheu DWH: CTR = {stats['ctr_rate']*100:.3f}% | r_pay = {stats['r_pay']*100:.2f}%")


if __name__ == "__main__":
    main()
