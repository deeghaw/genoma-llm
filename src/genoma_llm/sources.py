"""Importação de textos prontos de fontes confiáveis para o acervo.

Além da Wikipedia via API, o acervo aceita:
- Project Gutenberg em português (domínio público), com catálogo curado;
- arquivos de texto locais fornecidos pelo operador, desde que a licença
  seja declarada e fique registrada no manifest.

Todo texto entra pelo mesmo `WikiForager.import_local_text`, então fonte,
título, autor, URL, data e licença aparecem no `data/wiki/manifest.jsonl`.
"""
from __future__ import annotations

import subprocess
import time
import urllib.request
from pathlib import Path

from .catalog import GUTENBERG_LIVROS
from .wiki_forager import USER_AGENT, WikiForager

GUTENBERG_LICENSE = "Domínio público (Project Gutenberg)"
GUTENBERG_SOURCE = "gutenberg.org"


def gutenberg_url(book_id: int) -> str:
    return f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"


def _download(url: str, timeout: int = 60) -> bytes:
    """Baixa por urllib; se o certificado local do Python recusar, usa curl."""
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except Exception as first_error:
        try:
            result = subprocess.run(
                ["curl", "-L", "--fail", "--silent", "--show-error",
                 "--max-time", str(timeout), url],
                capture_output=True,
                check=True,
            )
            return result.stdout
        except Exception:
            raise first_error


def decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove cabeçalho e rodapé legal do Project Gutenberg."""
    import re

    start = re.search(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text, flags=re.IGNORECASE | re.DOTALL)
    if start:
        newline = text.find("\n", start.end())
        if newline != -1:
            text = text[newline + 1:]
    end = re.search(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*",
        text, flags=re.IGNORECASE | re.DOTALL)
    if end:
        text = text[:end.start()]
    return text.strip()


def fetch_gutenberg_book(book_id: int, timeout: int = 60) -> str:
    raw = _download(gutenberg_url(book_id), timeout=timeout)
    return strip_gutenberg_boilerplate(decode_text(raw))


def forage_gutenberg(
    forager: WikiForager,
    books: list[dict] | None = None,
    limit: int | None = None,
    min_chars: int = 2000,
    pause_s: float = 0.5,
    log=print,
) -> list:
    """Baixa e importa livros de domínio público do Project Gutenberg."""
    added = []
    catalog = books if books is not None else GUTENBERG_LIVROS
    for book in catalog:
        if limit is not None and len(added) >= limit:
            break
        title = book["titulo"]
        if forager.has_title(title, source=GUTENBERG_SOURCE):
            continue
        try:
            text = fetch_gutenberg_book(int(book["id"]))
        except Exception as error:  # rede instável não derruba a rodada
            log(f"  falhou {title} (#{book['id']}): {error}")
            continue
        article = forager.import_local_text(
            title=title,
            text=text,
            license_note=GUTENBERG_LICENSE,
            source=GUTENBERG_SOURCE,
            author=book.get("autor", ""),
            url=f"https://www.gutenberg.org/ebooks/{book['id']}",
            pageid=int(book["id"]),
            min_chars=min_chars,
        )
        if article is not None:
            added.append(article)
            log(f"  importou: {title} — {book.get('autor', '')} "
                f"({article.chars} caracteres)")
        if pause_s:
            time.sleep(pause_s)
    return added


def forage_local_file(
    forager: WikiForager,
    path: str | Path,
    title: str,
    license_note: str,
    author: str = "",
    url: str = "",
    min_chars: int = 0,
):
    """Importa um arquivo de texto local com licença declarada."""
    path = Path(path)
    text = decode_text(path.read_bytes())
    return forager.import_local_text(
        title=title,
        text=text,
        license_note=license_note,
        source="local",
        author=author,
        url=url,
        min_chars=min_chars,
    )
