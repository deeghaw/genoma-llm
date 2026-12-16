"""Gera o currículo de raciocínio da Maria em data/curriculo.txt.

O run_v4.py mistura esse texto ao acervo no treino (a prova continua
intocada). Uso: py run_curriculum.py [--exercicios 20000]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.curriculum import make_exercises


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercicios", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()
    text = make_exercises(seed=args.seed, count=args.exercicios)
    path = Path("data/curriculo.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"currículo salvo em {path}: {args.exercicios} exercícios, "
          f"{len(text)} caracteres")


if __name__ == "__main__":
    main()
