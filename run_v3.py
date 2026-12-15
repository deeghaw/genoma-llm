#!/usr/bin/env python3
"""v3 CPPN: py run_v3.py --preset leve|metade [--device auto|cpu|cuda]"""

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["leve", "metade"], default="leve")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0,
                        help="threads de CPU (0 = metade das disponiveis)")
    args = parser.parse_args()

    total_threads = os.cpu_count() or 4
    threads = args.threads if args.threads > 0 else max(1, total_threads // 2)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads)
    os.environ["GENOMA_THREADS"] = f"{threads} de {total_threads}"

    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from genoma_llm.experiment_v3 import run_v3

    run_v3(preset_name=args.preset, device=args.device, seed=args.seed)


if __name__ == "__main__":
    main()
