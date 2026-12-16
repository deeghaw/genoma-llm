"""Forrageador de fontes confiáveis: a criatura lê, mas só dentro da cerca.

Acesso somente leitura e direcionado a projetos Wikimedia em português
(Wikipedia, Wikisource e Wikilivros), com ritmo educado, cache local fora
do git e diário de bordo (fonte, data e licença) de cada texto lido.
Textos locais confiáveis (por exemplo, livros de domínio público do
Project Gutenberg) entram pelo mesmo caminho e manifest.

O repositório guarda o genoma e o forrageador — o conhecimento fica na
fonte e o cache de leitura fica na máquina de quem roda.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

API_URL = "https://pt.wikipedia.org/w/api.php"
USER_AGENT = "genoma-llm/0.4 (experimento de pesquisa; contato via github.com/deeghaw)"
LICENSE_NOTE = "CC BY-SA 4.0 (texto da Wikipedia em português)"
DEFAULT_SOURCE = "pt.wikipedia.org"

PROJECTS = {
    "wikipedia": {
        "host": "pt.wikipedia.org",
        "license": LICENSE_NOTE,
    },
    "wikisource": {
        "host": "pt.wikisource.org",
        "license": "CC BY-SA 4.0 / domínio público (texto da Wikisource em português)",
    },
    "wikibooks": {
        "host": "pt.wikibooks.org",
        "license": "CC BY-SA 4.0 (texto do Wikilivros em português)",
    },
}


@dataclass
class Article:
    pageid: int
    title: str
    text: str
    url: str
    retrieved_at: str
    license: str = LICENSE_NOTE
    source: str = DEFAULT_SOURCE
    author: str = ""

    @property
    def chars(self) -> int:
        return len(self.text)


def clean_text(raw: str) -> str:
    """Limpeza leve do texto extraído: espaços e linhas vazias repetidas."""
    text = re.sub(r"[ \t]+", " ", raw)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


class _HTMLTextParser(HTMLParser):
    """Extrai texto legível do HTML renderizado de Wikisource/Wikilivros."""

    _BLOCK_TAGS = {
        "br", "p", "div", "li", "ul", "ol", "tr", "td", "th", "table",
        "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "section",
        "article", "header", "footer", "pre",
    }
    _SKIP_TAGS = {"script", "style", "noscript", "sup"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)


def html_to_text(raw_html: str) -> str:
    """Converte HTML de página Wikimedia em texto limpo."""
    parser = _HTMLTextParser()
    parser.feed(raw_html)
    parser.close()
    text = html.unescape(parser.text())
    return clean_text(text)


def parse_extract_response(payload: dict, source: str = DEFAULT_SOURCE,
                           license_note: str = LICENSE_NOTE) -> list[Article]:
    """Converte a resposta da API (prop=extracts) em artigos limpos."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    articles: list[Article] = []
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        extract = clean_text(page.get("extract", ""))
        if not extract or page.get("ns", 0) != 0:
            continue
        title = page.get("title", "")
        articles.append(
            Article(
                pageid=int(page.get("pageid", 0)),
                title=title,
                text=extract,
                url="https://pt.wikipedia.org/wiki/"
                + urllib.parse.quote(title.replace(" ", "_")),
                retrieved_at=now,
                license=license_note,
                source=source,
            )
        )
    return articles


def _slug(source: str) -> str:
    if source == DEFAULT_SOURCE:
        return ""
    host = source.split("/")[0].lower()
    labels = [re.sub(r"[^a-z0-9]+", "", label) for label in host.split(".")]
    labels = [label for label in labels if label and label not in {"org", "com", "net", "www"}]
    return "".join(labels) or "fonte"


class WikiForager:
    """Lê artigos de projetos Wikimedia e textos locais, com cache local."""

    def __init__(self, cache_dir: str | Path = "data/wiki", pause_s: float = 1.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.cache_dir / "manifest.jsonl"
        self.pause_s = pause_s
        self._keys: set[tuple[str, int]] = set()
        self._titles: dict[str, set[str]] = {}
        self._file_sources: dict[str, str] = {}
        self.chars_by_source: dict[str, int] = {}
        self.total_chars = 0
        if self.manifest_path.exists():
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                source = entry.get("source") or DEFAULT_SOURCE
                pageid = int(entry["pageid"])
                chars = int(entry.get("chars", 0))
                self._keys.add((source, pageid))
                self._titles.setdefault(source, set()).add(entry.get("title", ""))
                self.total_chars += chars
                self.chars_by_source[source] = (
                    self.chars_by_source.get(source, 0) + chars)
                file_name = entry.get("file")
                if file_name:
                    self._file_sources[file_name] = source

    @property
    def read_count(self) -> int:
        return len(self._keys)

    def has(self, pageid: int, source: str = DEFAULT_SOURCE) -> bool:
        return (source, int(pageid)) in self._keys

    def has_title(self, title: str, source: str = DEFAULT_SOURCE) -> bool:
        return title in self._titles.get(source, set())

    def _api(self, params: dict, project: str = "wikipedia") -> dict:
        if project not in PROJECTS:
            raise ValueError(f"projeto desconhecido: {project}")
        host = PROJECTS[project]["host"]
        query = urllib.parse.urlencode(
            {
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "maxlag": "5",
                **params,
            }
        )
        request = urllib.request.Request(
            f"https://{host}/w/api.php?{query}",
            headers={"User-Agent": USER_AGENT, "Api-User-Agent": USER_AGENT},
        )
        delay = 2.0
        payload: dict = {}
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                error = payload.get("error", {})
                if error.get("code") in {"maxlag", "ratelimited"} and attempt < 4:
                    wait = delay
                    print(f"  servidor pediu calma ({error.get('code')}); "
                          f"esperando {wait:.0f}s...")
                    time.sleep(wait)
                    delay *= 2
                    continue
                break
            except urllib.error.HTTPError as error:
                if error.code not in (429, 502, 503, 504) or attempt == 4:
                    raise
                retry_after = error.headers.get("Retry-After") if error.headers else None
                wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                wait = min(wait, 60.0)
                print(f"  Wikipedia pediu calma (HTTP {error.code}); "
                      f"esperando {wait:.0f}s e tentando de novo...")
                time.sleep(wait)
                delay *= 2
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == 4:
                    raise
                print(f"  falha de rede ({error}); tentando de novo em {delay:.0f}s...")
                time.sleep(delay)
                delay *= 2
        if self.pause_s:
            time.sleep(self.pause_s)
        return payload

    def _api_parse(self, params: dict, project: str = "wikipedia") -> dict:
        if project not in PROJECTS:
            raise ValueError(f"projeto desconhecido: {project}")
        host = PROJECTS[project]["host"]
        query = urllib.parse.urlencode(
            {
                "action": "parse",
                "format": "json",
                "formatversion": "2",
                "maxlag": "5",
                **params,
            }
        )
        request = urllib.request.Request(
            f"https://{host}/w/api.php?{query}",
            headers={"User-Agent": USER_AGENT, "Api-User-Agent": USER_AGENT},
        )
        delay = 2.0
        payload: dict = {}
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                error = payload.get("error", {})
                if error.get("code") in {"maxlag", "ratelimited"} and attempt < 4:
                    print(f"  servidor pediu calma ({error.get('code')}); "
                          f"esperando {delay:.0f}s...")
                    time.sleep(delay)
                    delay *= 2
                    continue
                break
            except urllib.error.HTTPError as error:
                if error.code not in (429, 502, 503, 504) or attempt == 4:
                    raise
                retry_after = error.headers.get("Retry-After") if error.headers else None
                wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                wait = min(wait, 60.0)
                print(f"  Wikimedia pediu calma (HTTP {error.code}); "
                      f"esperando {wait:.0f}s e tentando de novo...")
                time.sleep(wait)
                delay *= 2
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == 4:
                    raise
                print(f"  falha de rede ({error}); tentando de novo em {delay:.0f}s...")
                time.sleep(delay)
                delay *= 2
        if self.pause_s:
            time.sleep(self.pause_s)
        return payload

    def _fetch_extracts(self, titles: list[str], project: str = "wikipedia") -> list[Article]:
        # A API devolve o texto completo de um artigo por requisição;
        # um título de cada vez, no ritmo educado do pause_s.
        source = PROJECTS[project]["host"]
        license_note = PROJECTS[project]["license"]
        articles: list[Article] = []
        for title in titles:
            payload = self._api(
                {
                    "prop": "extracts",
                    "explaintext": "1",
                    "exsectionformat": "plain",
                    "titles": title,
                    "redirects": "1",
                },
                project=project,
            )
            pages = payload.get("query", {}).get("pages", [])
            if isinstance(pages, list):
                payload["query"]["pages"] = {
                    str(p.get("pageid")): p for p in pages
                }
            articles.extend(parse_extract_response(
                payload, source=source, license_note=license_note))
        return articles

    def _fetch_rendered(self, titles: list[str], project: str = "wikipedia") -> list[Article]:
        """Busca páginas cujo texto vem de HTML renderizado (Wikisource etc.)."""
        source = PROJECTS[project]["host"]
        license_note = PROJECTS[project]["license"]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        articles: list[Article] = []
        for title in titles:
            payload = self._api_parse(
                {
                    "page": title,
                    "prop": "text",
                    "disabletoc": "1",
                    "disableeditsection": "1",
                    "redirects": "1",
                },
                project=project,
            )
            page = payload.get("parse")
            if not page or page.get("error"):
                continue
            text = html_to_text(page.get("text", ""))
            if not text:
                continue
            title_out = page.get("title", title)
            articles.append(Article(
                pageid=int(page.get("pageid", 0)),
                title=title_out,
                text=text,
                url=f"https://{source}/wiki/"
                + urllib.parse.quote(title_out.replace(" ", "_")),
                retrieved_at=now,
                license=license_note,
                source=source,
            ))
        return articles

    def _fetch(self, titles: list[str], project: str) -> list[Article]:
        if project == "wikipedia":
            return self._fetch_extracts(titles, project=project)
        return self._fetch_rendered(titles, project=project)

    def forage_search(self, term: str, limit: int = 10, min_chars: int = 0,
                      project: str = "wikipedia") -> list[Article]:
        """Busca um termo e lê os resultados mais relevantes ainda não lidos."""
        payload = self._api(
            {"list": "search", "srsearch": term, "srlimit": str(limit * 2),
             "srnamespace": "0"},
            project=project,
        )
        titles = [hit["title"] for hit in payload.get("query", {}).get("search", [])]
        return self._read_new(titles, limit, min_chars, project)

    def forage_category(self, category: str, limit: int = 10, min_chars: int = 0,
                        project: str = "wikipedia") -> list[Article]:
        """Lê artigos de uma categoria (sem o prefixo 'Categoria:')."""
        payload = self._api(
            {
                "list": "categorymembers",
                "cmtitle": f"Categoria:{category}",
                "cmtype": "page",
                "cmlimit": str(min(500, max(limit * 4, 10))),
            },
            project=project,
        )
        titles = [
            member["title"]
            for member in payload.get("query", {}).get("categorymembers", [])
        ]
        return self._read_new(titles, limit, min_chars, project)

    def forage_titles(self, titles: list[str], limit: int | None = None,
                      min_chars: int = 0, project: str = "wikipedia") -> list[Article]:
        """Lê uma lista curada de títulos ainda não presentes no acervo."""
        target = limit if limit is not None else len(titles)
        return self._read_new(titles, target, min_chars, project)

    def _read_new(self, titles: list[str], limit: int, min_chars: int = 0,
                  project: str = "wikipedia") -> list[Article]:
        source = PROJECTS[project]["host"]
        fresh: list[Article] = []
        for title in titles:
            if len(fresh) >= limit:
                break
            if self.has_title(title, source=source):
                continue
            for article in self._fetch([title], project):
                if self.has(article.pageid, source=article.source):
                    continue
                if article.chars < min_chars:
                    continue
                self._store(article)
                fresh.append(article)
        return fresh

    def import_local_text(self, title: str, text: str, license_note: str,
                          source: str = "local", author: str = "",
                          url: str = "", pageid: int | None = None,
                          min_chars: int = 0) -> Article | None:
        """Guarda um texto confiável fornecido localmente (ex.: Gutenberg)."""
        cleaned = clean_text(text)
        if len(cleaned) < min_chars:
            return None
        if self.has_title(title, source=source):
            return None
        if pageid is None:
            digest = hashlib.sha1(f"{source}:{title}".encode("utf-8")).hexdigest()
            pageid = int(digest[:12], 16)
        if self.has(pageid, source=source):
            return None
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        article = Article(
            pageid=int(pageid),
            title=title,
            text=cleaned,
            url=url,
            retrieved_at=now,
            license=license_note,
            source=source,
            author=author,
        )
        self._store(article)
        return article

    def _store(self, article: Article) -> None:
        slug = _slug(article.source)
        name = f"{article.pageid}.txt" if not slug else f"{slug}-{article.pageid}.txt"
        path = self.cache_dir / name
        path.write_text(article.text, encoding="utf-8")
        entry = {k: v for k, v in asdict(article).items() if k != "text"}
        if not entry.get("author"):
            entry.pop("author", None)
        entry["chars"] = article.chars
        entry["file"] = path.name
        with self.manifest_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._keys.add((article.source, article.pageid))
        self._titles.setdefault(article.source, set()).add(article.title)
        self._file_sources[path.name] = article.source
        self.chars_by_source[article.source] = (
            self.chars_by_source.get(article.source, 0) + article.chars)
        self.total_chars += article.chars

    def corpus_text(self) -> str:
        """Todo o texto já forrageado, para treino.

        Fontes que não são a Wikipedia vêm primeiro e os artigos da
        Wikipedia em português ficam no fim. Assim o corte de validação do
        `run_v4.py` (últimos 5% dos tokens) é sempre Wikipedia pura,
        enquanto livros e outras fontes entram apenas no treino.
        """
        def order(path: Path) -> tuple[int, str]:
            source = self._file_sources.get(path.name, DEFAULT_SOURCE)
            return (1 if source == DEFAULT_SOURCE else 0, path.name)

        parts = []
        for path in sorted(self.cache_dir.glob("*.txt"), key=order):
            parts.append(path.read_text(encoding="utf-8"))
        return "\n\n".join(parts)
