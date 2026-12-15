"""Kich ban dieu phoi chay dong loat toan bo pipeline Vigame DSS (Buoc 0 -> Buoc 5)."""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["PYTHONWARNINGS"] = "ignore"

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from pipelines import (
    step0_build_dwh,
    step2_train_models,
    step3_score_and_rank,
    step4_evaluate_suite,
    step5_feedback_loop,
)
from src.mbms.registry import ModelRegistryManager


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
    parser.add_argument("--skip-dwh", action="store_true", help="Bo qua Buoc 0 neu da co san kho DWH")
    parser.add_argument("--skip-train", action="store_true", help="Bo qua Buoc 2 neu khong can huan luyen lai")
    parser.add_argument("--set-baseline", action="store_true", help="Luu chi so lan nay lam baseline MBMS")
    parser.add_argument("--run-feedback", action="store_true", help="Chay them Buoc 5 dong bo Ground Truth")
    args = parser.parse_args()

    cfg = json.loads(Path("config/campaign_params.json").read_text(encoding="utf-8"))
    reg = ModelRegistryManager("config/model_registry.json")
    must_retrain, retrain_reasons = reg.check_retrain_trigger(cfg)

    print_banner("HE THONG QUAN TRI MO HINH (MBMS) - VIGAME SMS DSS (NHOM 3)")
    if must_retrain and args.skip_train:
        print(f"  [CANH BAO MBMS] Tu dong bat che do tai huan luyen vi: {'; '.join(retrain_reasons)}")

    t_start = time.perf_counter()
    steps = []
    if not args.skip_dwh:
        steps.append(("KHOI TAO KHO DU LIEU DUCKDB (out/dwh.duckdb)", step0_build_dwh.main))
    if (not args.skip_train) or must_retrain:
        steps.append(("HUAN LUYEN & HIEU CHUAN 5 NHOM MO HINH", step2_train_models.main))
    steps.extend([
        ("MODEL ROUTING, CHAM DIEM EIV & TOI UU PHAN BO 300,000 SMS", step3_score_and_rank.main),
        (
            "KIEM DINH BANG 9.1, GIAM SAT DRIFT & CAP NHAT MBMS REGISTRY",
            lambda: step4_evaluate_suite.main(set_as_baseline=args.set_baseline),
        ),
    ])
    if args.run_feedback:
        steps.append(("TIEP NHAN GROUND TRUTH & DONG BO PHAN HOI VE MBMS", step5_feedback_loop.main))

    for idx, (label, fn) in enumerate(steps, start=1):
        run_step(idx, len(steps), label, fn)

    total_time = time.perf_counter() - t_start
    health_status = json.loads(Path("reports/mbms_audit.json").read_text(encoding="utf-8")).get("global_health_status", "UNKNOWN")
    print_banner(f"HOAN TAT TOAN BO PIPELINE TRONG {total_time:.2f} GIAY | MBMS: {health_status}")


if __name__ == "__main__":
    main()