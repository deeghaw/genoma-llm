"""Manda a criatura forragear na Wikipedia (somente leitura).

Exemplos:
    py run_forage.py --busca fotossintese --limite 5
    py run_forage.py --categoria Biologia --limite 20

Os artigos vão para data/wiki/ (fora do git), com manifest.jsonl
registrando fonte, data e licença de cada leitura.
"""
import argparse
import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.wiki_forager import WikiForager

CURRICULO = [
    "Biologia", "Genética", "Evolução", "Ecologia", "Química",
    "Física", "Matemática", "Astronomia", "Geografia", "História",
    "Filosofia", "Computação",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--busca", help="termo de busca na Wikipedia PT")
    parser.add_argument("--categoria", help="categoria da Wikipedia PT (sem o prefixo)")
    parser.add_argument("--limite", type=int, default=10, help="artigos novos por rodada")
    parser.add_argument("--cache", default="data/wiki", help="pasta do cache local")
    parser.add_argument("--min-caracteres", type=int, default=1500,
                        help="ignora artigos menores que isso (cotoquinhos)")
    parser.add_argument("--curriculo", action="store_true",
                        help="forrageia um currículo de categorias de ciência")
    args = parser.parse_args()

    if not args.busca and not args.categoria and not args.curriculo:
        parser.error("informe --busca, --categoria ou --curriculo")

    forager = WikiForager(cache_dir=args.cache)
    print(f"já lidos antes: {forager.read_count} artigos")
    try:
        if args.curriculo:
            articles = []
            for categoria in CURRICULO:
                print(f"categoria: {categoria}")
                lidos = forager.forage_category(
                    categoria, limit=args.limite, min_chars=args.min_caracteres)
                for article in lidos:
                    print(f"  leu: {article.title} ({article.chars} caracteres)")
                articles.extend(lidos)
        elif args.busca:
            articles = forager.forage_search(
                args.busca, limit=args.limite, min_chars=args.min_caracteres)
        else:
            articles = forager.forage_category(
                args.categoria, limit=args.limite, min_chars=args.min_caracteres)
    except urllib.error.HTTPError as error:
        if error.code == 429:
            print("A Wikipedia limitou o ritmo de leitura (HTTP 429). "
                  "O que já foi lido está salvo no cache; espera alguns "
                  "minutos e roda de novo que ela continua de onde parou.")
            return
        raise
    if not args.curriculo:
        for article in articles:
            print(f"  leu: {article.title} ({article.chars} caracteres)")
    total = len(forager.corpus_text())
    print(f"rodada: {len(articles)} artigos novos | acervo local: "
          f"{forager.read_count} artigos, {total} caracteres em {args.cache}/")


if __name__ == "__main__":
    main()
