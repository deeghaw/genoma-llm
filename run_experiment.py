#!/usr/bin/env python3
"""Roda o teste de viabilidade: python3 run_experiment.py [--quick]"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genoma_llm.experiment import run_experiment, write_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="versao curta (2 orcamentos, evolucao menor)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results = run_experiment(quick=args.quick, seed=args.seed)
    json_path, md_path = write_results(results)
    print(f"\nresultados salvos em {json_path.name} e {md_path.name}")


if __name__ == "__main__":
    main()
