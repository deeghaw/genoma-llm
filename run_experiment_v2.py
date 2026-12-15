#!/usr/bin/env python3
"""Roda o teste v2: python3 run_experiment_v2.py [--quick]  (requer numpy)"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genoma_llm.experiment_v2 import run_experiment_v2, write_results_v2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="versao curta (corpus menor, 2 orcamentos)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results = run_experiment_v2(quick=args.quick, seed=args.seed)
    json_path, md_path = write_results_v2(results)
    print(f"\nresultados salvos em {json_path.name} e {md_path.name}")


if __name__ == "__main__":
    main()
