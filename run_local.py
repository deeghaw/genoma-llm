#!/usr/bin/env python3
"""Roda o Genoma-LLM na sua maquina.

  py run_local.py --preset leve     # teste de fumaca (CPU, poucos minutos)
  py run_local.py --preset metade   # 50% da maquina (padrao)

'metade' usa metade das threads da CPU e, se houver GPU NVIDIA com
PyTorch/CUDA instalado, metade da VRAM. Sem GPU, cai para CPU/numpy.
"""

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["leve", "metade"], default="metade")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=1,
                        help="padrao 1: a semente que quebrou na v2")
    parser.add_argument("--threads", type=int, default=0,
                        help="threads de CPU (0 = metade das disponiveis)")
    args = parser.parse_args()

    # Limitar threads ANTES de importar numpy/torch: e assim que o
    # '50%% da maquina' vale para a CPU.
    total_threads = os.cpu_count() or 4
    threads = args.threads if args.threads > 0 else max(1, total_threads // 2)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads)
    os.environ["GENOMA_THREADS"] = f"{threads} de {total_threads}"

    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from genoma_llm.experiment_local import run_local

    run_local(preset_name=args.preset, device=args.device, seed=args.seed)


if __name__ == "__main__":
    main()
