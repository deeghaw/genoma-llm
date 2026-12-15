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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--busca", help="termo de busca na Wikipedia PT")
    parser.add_argument("--categoria", help="categoria da Wikipedia PT (sem o prefixo)")
    parser.add_argument("--limite", type=int, default=10, help="artigos novos por rodada")
    parser.add_argument("--cache", default="data/wiki", help="pasta do cache local")
    args = parser.parse_args()

    if not args.busca and not args.categoria:
        parser.error("informe --busca ou --categoria")

    forager = WikiForager(cache_dir=args.cache)
    print(f"já lidos antes: {forager.read_count} artigos")
    try:
        if args.busca:
            articles = forager.forage_search(args.busca, limit=args.limite)
        else:
            articles = forager.forage_category(args.categoria, limit=args.limite)
    except urllib.error.HTTPError as error:
        if error.code == 429:
            print("A Wikipedia limitou o ritmo de leitura (HTTP 429). "
                  "O que já foi lido está salvo no cache; espera alguns "
                  "minutos e roda de novo que ela continua de onde parou.")
            return
        raise
    for article in articles:
        print(f"  leu: {article.title} ({article.chars} caracteres)")
    total = len(forager.corpus_text())
    print(f"rodada: {len(articles)} artigos novos | acervo local: "
          f"{forager.read_count} artigos, {total} caracteres em {args.cache}/")


if __name__ == "__main__":
    main()
