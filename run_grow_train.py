"""Ciclo de crescimento contínuo: expande o corpo e já retoma o treino.

Encadeia run_grow.py (moeify + grow_spec + inherit_weights) e
run_v5.py --resume no checkpoint filho, numa única tarefa — é o
botão "crescer e treinar" da interface. O checkpoint de origem nunca
é sobrescrito; o filho recebe um nome novo em data/.

Uso:
    py run_grow_train.py --checkpoint data/checkpoint-v5.pt \
        --moe-experts 16 --steps 800
"""
import argparse
import subprocess
import sys
from pathlib import Path


def _free_out(stem: str) -> str:
    """Primeiro nome livre no padrão <stem>, <stem>-2, <stem>-3..."""
    candidate = stem
    n = 2
    while Path(f"data/{candidate}.pt").exists():
        candidate = f"{stem}-{n}"
        n += 1
    return candidate


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--moe-experts", type=int, default=0)
    parser.add_argument("--moe-topk", type=int, default=1)
    parser.add_argument("--add-layers", type=int, default=0)
    parser.add_argument("--add-experts", type=int, default=0)
    parser.add_argument("--add-context", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="",
                        help="checkpoint filho (padrão: <origem>-ciclo)")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--budget-mib", type=float, default=128.0)
    parser.add_argument("--token-budget", type=int, default=16384)
    parser.add_argument("--vram-frac", type=float, default=0.9)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--grad-checkpoint", action="store_true")
    args = parser.parse_args()

    stem = Path(args.checkpoint).stem
    out_name = args.out or _free_out(f"{stem}-ciclo")
    if not out_name.endswith(".pt"):
        out_name += ".pt"
    out_path = Path("data") / out_name

    grow_cmd = [
        sys.executable, "run_grow.py",
        "--checkpoint", args.checkpoint,
        "--add-layers", str(args.add_layers),
        "--add-experts", str(args.add_experts),
        "--add-context", str(args.add_context),
        "--seed", str(args.seed),
        "--out", str(out_path),
    ]
    if args.moe_experts:
        grow_cmd += ["--moe-experts", str(args.moe_experts),
                     "--moe-topk", str(args.moe_topk)]
    print("== crescimento ==")
    print(" ".join(grow_cmd))
    grown = subprocess.run(grow_cmd)
    if grown.returncode != 0:
        print("run_grow falhou; treino não iniciado.")
        return

    train_cmd = [
        sys.executable, "run_v5.py",
        "--budget-mib", str(args.budget_mib),
        "--steps", str(args.steps),
        "--token-budget", str(args.token_budget),
        "--accum", str(args.accum),
        "--vram-frac", str(args.vram_frac),
        "--checkpoint", str(out_path),
        "--resume",
    ]
    if args.grad_checkpoint:
        train_cmd.append("--grad-checkpoint")
    print("\n== treino do descendente ==")
    print(" ".join(train_cmd))
    trained = subprocess.run(train_cmd)
    if trained.returncode == 0:
        print(f"\nciclo concluído: {out_path} está treinado e pronto "
              "para o próximo crescimento.")


if __name__ == "__main__":
    main()
