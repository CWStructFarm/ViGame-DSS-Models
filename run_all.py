"""Kich ban dieu phoi chay dong loat toan bo pipeline Vigame DSS (Buoc 0 -> Buoc 4)."""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

# Tat cac canh bao phien ban cua LightGBM/sklearn de console sach va de doc
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["PYTHONWARNINGS"] = "ignore"

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from pipelines import step0_build_dwh, step2_train_models, step3_score_and_rank, step4_evaluate_suite


def print_banner(title: str):
    line = "=" * 78
    print(f"\n{line}")
    print(f"  {title}")
    print(f"{line}")


def run_step(step_idx: int, total_steps: int, label: str, func):
    print(f"\n[{step_idx}/{total_steps}] {label}")
    print("-" * 78)
    t0 = time.perf_counter()
    func()
    dt = time.perf_counter() - t0
    print(f"-> Hoan thanh buoc {step_idx}/{total_steps} trong {dt:.2f}s")
    return dt


def main():
    parser = argparse.ArgumentParser(description="Chay dong loat pipeline mo hinh Vigame DSS")
    parser.add_argument(
        "--skip-dwh",
        action="store_true",
        help="Bo qua Buoc 0 neu da co san kho out/dwh.duckdb",
    )
    args = parser.parse_args()

    print_banner("HE THONG QUAN LY MO HINH - VIGAME SMS DSS (NHOM 3)")
    t_start = time.perf_counter()

    steps = []
    if not args.skip_dwh:
        steps.append(("KHOI TAO KHO DU LIEU DUCKDB (out/dwh.duckdb)", step0_build_dwh.main))
    steps.extend([
        ("HUAN LUYEN & HIEU CHUAN 5 NHOM MO HINH", step2_train_models.main),
        ("CHAM DIEM TAP SCORE & TOI UU PHAN BO 300,000 SMS", step3_score_and_rank.main),
        ("KIEM DINH TOAN BO CHI SO BANG 9.1 & XUAT BAO CAO", step4_evaluate_suite.main),
    ])

    for idx, (label, fn) in enumerate(steps, start=1):
        run_step(idx, len(steps), label, fn)

    total_time = time.perf_counter() - t_start
    print_banner(f"HOAN TAT TOAN BO PIPELINE TRONG {total_time:.2f} GIAY")
    print("  Cac tep dau ra da san sang:")
    print("   1. Kho du lieu DWH        : out/dwh.duckdb")
    print("   2. Trong so mo hinh       : out/artifacts/trained_models.pkl")
    print("   3. Bang xep hang M1       : out/xep_hang_trung.csv")
    print("   4. Bang xep hang CTR+STO  : out/xep_hang_trung_calibrated.csv")
    print("   5. Bang chi so tong hop   : reports/metrics_summary.csv")
    if Path("reports/figures/dss_model_overview.png").exists():
        print("   6. Bieu do truc quan      : reports/figures/dss_model_overview.png")
    print("=" * 78)


if __name__ == "__main__":
    main()