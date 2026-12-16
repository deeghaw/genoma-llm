"""Importa artigos do dump oficial da Wikipedia PT, sem passar pela API.

O dump (pages-articles.xml.bz2, ~2,6 GiB) é baixado uma vez e lido em
streaming; os artigos limpos entram no mesmo cache/manifest do
forrageador. A Maria ganha biblioteca sem engasgar no rate limit.
"""
from __future__ import annotations

import bz2
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

from .wiki_forager import Article, WikiForager, clean_text

DUMP_URL = (
    "https://dumps.wikimedia.org/ptwiki/latest/"
    "ptwiki-latest-pages-articles.xml.bz2"
)


def clean_wikitext(raw: str) -> str:
    """Limpeza básica de wikitext para texto de treino."""
    text = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    # Predefinições {{...}} aninhadas: remove de dentro para fora.
    for _ in range(6):
        new = re.sub(r"\{\{[^{}]*\}\}", "", text)
        if new == text:
            break
        text = new
    text = re.sub(r"\[\[(?:Categoria|Ficheiro|Arquivo|Imagem|File|Image):[^\]]*\]\]",
                  "", text, flags=re.I)
    text = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", text)   # [[a|b]] -> b
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)            # [[a]] -> a
    text = re.sub(r"\[https?://\S+(?:\s+([^\]]*))?\]", r"\1", text)
    text = re.sub(r"'{2,3}", "", text)                          # negrito/itálico
    text = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", text, flags=re.M)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"^\{\|.*?^\|\}", "", text, flags=re.S | re.M)  # tabelas
    return clean_text(text)


def iter_dump_articles(path: str | Path) -> Iterator[tuple[int, str, str]]:
    """Gera (pageid, título, texto limpo) dos artigos (namespace 0)."""
    with bz2.open(path, "rb") as handle:
        for _event, elem in ET.iterparse(handle, events=("end",)):
            if not elem.tag.endswith("}page"):
                continue
            ns = elem.findtext("./{*}ns", "0")
            title = elem.findtext("./{*}title", "")
            pageid = int(elem.findtext("./{*}id", "0"))
            redirect = elem.find("./{*}redirect")
            raw = elem.findtext("./{*}revision/{*}text", "") or ""
            elem.clear()
            if ns != "0" or redirect is not None or not raw:
                continue
            yield pageid, title, clean_wikitext(raw)


def import_dump(
    dump_path: str | Path,
    forager: WikiForager,
    max_chars: int = 50_000_000,
    min_chars: int = 1500,
    sample_every: int = 1,
) -> tuple[int, int]:
    """Importa até max_chars de artigos novos; devolve (artigos, caracteres)."""
    from datetime import datetime, timezone
    import urllib.parse

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    imported = chars = seen = 0
    for pageid, title, text in iter_dump_articles(dump_path):
        if chars >= max_chars:
            break
        seen += 1
        if sample_every > 1 and seen % sample_every != 0:
            continue
        if pageid in forager._seen or len(text) < min_chars:
            continue
        forager._store(Article(
            pageid=pageid,
            title=title,
            text=text,
            url="https://pt.wikipedia.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_")),
            retrieved_at=now,
        ))
        imported += 1
        chars += len(text)
        if imported % 1000 == 0:
            print(f"  {imported} artigos importados ({chars} caracteres)...")
    return imported, chars
