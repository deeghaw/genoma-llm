"""Baixa o dump da Wikipedia PT uma vez e alimenta o acervo da Maria.

Uso:
    py run_dump.py                          (50 milhões de caracteres)
    py run_dump.py --limite-caracteres 200000000

O dump (~2,6 GiB) fica em data/ fora do git; os artigos importados
entram no mesmo cache/manifest do forrageador, sem reler o que ela
já leu pela API.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.dump_importer import DUMP_URL, import_dump
from genoma_llm.wiki_forager import WikiForager


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limite-caracteres", type=int, default=50_000_000)
    parser.add_argument("--min-caracteres", type=int, default=1500)
    parser.add_argument("--amostrar-a-cada", type=int, default=3,
                        help="importa 1 a cada N artigos (diversidade)")
    parser.add_argument("--cache", default="data/wiki")
    args = parser.parse_args()

    dump_path = Path("data/ptwiki-latest-pages-articles.xml.bz2")
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    if not dump_path.exists() or dump_path.stat().st_size < 1_000_000_000:
        print(f"baixando o dump da Wikipedia PT (~2,6 GiB) de {DUMP_URL}")
        print("isso demora conforme a conexão; o curl retoma se cair (-C -)")
        subprocess.run(
            ["curl", "-L", "-C", "-", "-o", str(dump_path), DUMP_URL],
            check=True,
        )
    print(f"dump pronto: {dump_path.stat().st_size / 1e9:.2f} GB")

    forager = WikiForager(cache_dir=args.cache)
    print(f"acervo antes: {forager.read_count} artigos")
    imported, chars = import_dump(
        dump_path, forager,
        max_chars=args.limite_caracteres,
        min_chars=args.min_caracteres,
        sample_every=args.amostrar_a_cada,
    )
    total = forager.total_chars + 2 * max(0, forager.read_count - 1)
    print(f"importados {imported} artigos novos ({chars} caracteres)")
    print(f"acervo agora: {forager.read_count} artigos, {total} caracteres")


if __name__ == "__main__":
    main()
