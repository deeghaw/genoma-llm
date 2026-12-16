"""Gera o currículo de raciocínio e o caderno de diálogos da Maria.

Saídas (fora do git, em data/):
- data/curriculo.txt: exercícios de raciocínio com passo a passo;
- data/dialogo.txt: conversas sintéticas para o treino de diálogo.

O run_v4.py mistura os dois ao acervo no treino; a validação continua
Wikipedia pura e a prova de raciocínio continua intocada.

Uso: py run_curriculum.py [--exercicios 20000] [--dialogos 4000]
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.curriculum import make_exercises
from genoma_llm.dialogue import dialogue_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercicios", type=int, default=20000)
    parser.add_argument("--dialogos", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--saida", default="data/curriculo.txt")
    parser.add_argument("--saida-dialogo", default="data/dialogo.txt")
    parser.add_argument("--sem-dialogo", action="store_true",
                        help="gera apenas o currículo de raciocínio")
    args = parser.parse_args()

    text = make_exercises(seed=args.seed, count=args.exercicios)
    path = Path(args.saida)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"currículo salvo em {path}: {args.exercicios} exercícios, "
          f"{len(text)} caracteres")

    if not args.sem_dialogo:
        dialogo = dialogue_text(random.Random(args.seed + 1), count=args.dialogos)
        dpath = Path(args.saida_dialogo)
        dpath.parent.mkdir(parents=True, exist_ok=True)
        dpath.write_text(dialogo, encoding="utf-8")
        print(f"diálogos salvos em {dpath}: {args.dialogos} conversas, "
              f"{len(dialogo)} caracteres")


if __name__ == "__main__":
    main()
