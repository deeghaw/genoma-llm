"""Manda a criatura forragear fontes confiáveis (somente leitura).

Exemplos:
    py run_forage.py --busca fotossintese --limite 5
    py run_forage.py --categoria Biologia --limite 20
    py run_forage.py --curriculo --limite 5
    py run_forage.py --curadoria --limite 40
    py run_forage.py --gutenberg --limite 5
    py run_forage.py --arquivo livro.txt --titulo "Meu livro" --licenca "CC BY 4.0"

Tudo vai para data/wiki/ (fora do git), com manifest.jsonl registrando
fonte, data e licença de cada leitura.
"""
import argparse
import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.catalog import (WIKIPEDIA_CATEGORIA_DESTAQUES,
                                WIKIPEDIA_CATEGORIAS, WIKIPEDIA_TITULOS)
from genoma_llm.sources import forage_gutenberg, forage_local_file
from genoma_llm.wiki_forager import WikiForager

CURRICULO = WIKIPEDIA_CATEGORIAS


def _show(articles) -> None:
    for article in articles:
        print(f"  leu: {article.title} ({article.chars} caracteres)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--busca", help="termo de busca na fonte Wikimedia")
    parser.add_argument("--categoria", help="categoria Wikimedia (sem o prefixo)")
    parser.add_argument("--titulos", help="lista de títulos separados por ';'")
    parser.add_argument("--curriculo", action="store_true",
                        help="forrageia as categorias de ciência e cultura")
    parser.add_argument("--curadoria", action="store_true",
                        help="artigos destacados + títulos fundamentais da Wikipedia")
    parser.add_argument("--gutenberg", action="store_true",
                        help="livros de domínio público do Project Gutenberg")
    parser.add_argument("--arquivo", help="arquivo de texto local confiável")
    parser.add_argument("--titulo", help="título do arquivo local")
    parser.add_argument("--licenca", help="licença do arquivo local")
    parser.add_argument("--autor", default="", help="autor do arquivo local")
    parser.add_argument("--fonte", choices=("wikipedia", "wikisource", "wikibooks"),
                        default="wikipedia", help="projeto Wikimedia")
    parser.add_argument("--limite", type=int, default=10,
                        help="textos novos por rodada")
    parser.add_argument("--cache", default="data/wiki", help="pasta do cache local")
    parser.add_argument("--pausa", type=float, default=1.0,
                        help="pausa educada entre requisições (segundos)")
    parser.add_argument("--min-caracteres", type=int, default=1500,
                        help="ignora textos menores que isso (cotoquinhos)")
    args = parser.parse_args()

    if not any((args.busca, args.categoria, args.titulos, args.curriculo,
                args.curadoria, args.gutenberg, args.arquivo)):
        parser.error("informe --busca, --categoria, --titulos, --curriculo, "
                     "--curadoria, --gutenberg ou --arquivo")
    if args.arquivo and (not args.titulo or not args.licenca):
        parser.error("--arquivo exige --titulo e --licenca")

    forager = WikiForager(cache_dir=args.cache, pause_s=args.pausa)
    print(f"já lidos antes: {forager.read_count} textos, "
          f"{forager.total_chars} caracteres")
    try:
        if args.arquivo:
            article = forage_local_file(
                forager, args.arquivo, args.titulo, args.licenca,
                author=args.autor, min_chars=args.min_caracteres)
            if article is None:
                print("  não importado (já existia ou é curto demais)")
            else:
                _show([article])
        elif args.gutenberg:
            added = forage_gutenberg(
                forager, limit=args.limite,
                min_chars=args.min_caracteres, pause_s=args.pausa)
            print(f"  {len(added)} livro(s) do Project Gutenberg")
        elif args.curadoria:
            articles = []
            dest = forager.forage_category(
                WIKIPEDIA_CATEGORIA_DESTAQUES, limit=args.limite,
                min_chars=args.min_caracteres, project=args.fonte)
            _show(dest)
            articles.extend(dest)
            faltam = max(0, args.limite - len(articles))
            if faltam:
                seed = forager.forage_titles(
                    WIKIPEDIA_TITULOS, limit=faltam,
                    min_chars=args.min_caracteres, project=args.fonte)
                _show(seed)
                articles.extend(seed)
            print(f"  curadoria: {len(articles)} textos novos")
        elif args.titulos:
            titles = [t.strip() for t in args.titulos.split(";") if t.strip()]
            articles = forager.forage_titles(
                titles, limit=args.limite, min_chars=args.min_caracteres,
                project=args.fonte)
            _show(articles)
        elif args.curriculo:
            articles = []
            for categoria in CURRICULO:
                print(f"categoria: {categoria}")
                lidos = forager.forage_category(
                    categoria, limit=args.limite,
                    min_chars=args.min_caracteres, project=args.fonte)
                _show(lidos)
                articles.extend(lidos)
            print(f"  currículo: {len(articles)} textos novos")
        elif args.busca:
            articles = forager.forage_search(
                args.busca, limit=args.limite,
                min_chars=args.min_caracteres, project=args.fonte)
            _show(articles)
        else:
            articles = forager.forage_category(
                args.categoria, limit=args.limite,
                min_chars=args.min_caracteres, project=args.fonte)
            _show(articles)
    except urllib.error.HTTPError as error:
        if error.code == 429:
            print("A Wikimedia limitou o ritmo de leitura (HTTP 429). "
                  "O que já foi lido está salvo no cache; espera alguns "
                  "minutos e roda de novo que ela continua de onde parou.")
            return
        raise
    print(f"acervo local: {forager.read_count} textos, "
          f"{forager.total_chars} caracteres em {args.cache}/")


if __name__ == "__main__":
    main()
