"""Forrageador da Wikipedia: a criatura lê, mas só dentro da cerca.

Acesso somente leitura e direcionado: apenas a API pública da Wikipedia
em português, com ritmo educado, cache local fora do git e diário de
bordo (fonte, data, licença) de cada artigo lido. O repositório guarda
o genoma e o forrageador — o conhecimento da humanidade fica onde
estava, e o cache de leitura fica na máquina de quem roda.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://pt.wikipedia.org/w/api.php"
USER_AGENT = "genoma-llm/0.4 (experimento de pesquisa; contato via github.com/deeghaw)"
LICENSE_NOTE = "CC BY-SA 4.0 (texto da Wikipedia em português)"


@dataclass
class Article:
    pageid: int
    title: str
    text: str
    url: str
    retrieved_at: str
    license: str = LICENSE_NOTE

    @property
    def chars(self) -> int:
        return len(self.text)


def clean_text(raw: str) -> str:
    """Limpeza leve do texto extraído: espaços e linhas vazias repetidas."""
    text = re.sub(r"[ \t]+", " ", raw)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def parse_extract_response(payload: dict) -> list[Article]:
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
            )
        )
    return articles


class WikiForager:
    """Lê artigos da Wikipedia PT por busca ou categoria, com cache local."""

    def __init__(self, cache_dir: str | Path = "data/wiki", pause_s: float = 1.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.cache_dir / "manifest.jsonl"
        self.pause_s = pause_s
        self._seen: set[int] = set()
        if self.manifest_path.exists():
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._seen.add(int(json.loads(line)["pageid"]))

    def _api(self, params: dict) -> dict:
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
            f"{API_URL}?{query}",
            headers={"User-Agent": USER_AGENT, "Api-User-Agent": USER_AGENT},
        )
        delay = 2.0
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as error:
                if error.code not in (429, 503) or attempt == 4:
                    raise
                retry_after = error.headers.get("Retry-After") if error.headers else None
                wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                wait = min(wait, 60.0)
                print(f"  Wikipedia pediu calma (HTTP {error.code}); "
                      f"esperando {wait:.0f}s e tentando de novo...")
                time.sleep(wait)
                delay *= 2
        if self.pause_s:
            time.sleep(self.pause_s)
        return payload

    def _fetch_extracts(self, titles: list[str]) -> list[Article]:
        # A API devolve o texto completo de um artigo por requisição;
        # um título de cada vez, no ritmo educado do pause_s.
        articles: list[Article] = []
        for title in titles:
            payload = self._api(
                {
                    "prop": "extracts",
                    "explaintext": "1",
                    "exsectionformat": "plain",
                    "titles": title,
                }
            )
            pages = payload.get("query", {}).get("pages", [])
            if isinstance(pages, list):
                payload["query"]["pages"] = {str(p.get("pageid")): p for p in pages}
            articles.extend(parse_extract_response(payload))
        return articles

    def forage_search(self, term: str, limit: int = 10, min_chars: int = 0) -> list[Article]:
        """Busca um termo e lê os artigos mais relevantes ainda não lidos."""
        payload = self._api(
            {"list": "search", "srsearch": term, "srlimit": str(limit * 2), "srnamespace": "0"}
        )
        titles = [hit["title"] for hit in payload.get("query", {}).get("search", [])]
        return self._read_new(titles, limit, min_chars)

    def forage_category(self, category: str, limit: int = 10, min_chars: int = 0) -> list[Article]:
        """Lê artigos de uma categoria (sem o prefixo 'Categoria:')."""
        payload = self._api(
            {
                "list": "categorymembers",
                "cmtitle": f"Categoria:{category}",
                "cmtype": "page",
                "cmlimit": str(limit * 4),
            }
        )
        titles = [
            member["title"]
            for member in payload.get("query", {}).get("categorymembers", [])
        ]
        return self._read_new(titles, limit, min_chars)

    def _read_new(self, titles: list[str], limit: int, min_chars: int = 0) -> list[Article]:
        fresh: list[Article] = []
        for title in titles:
            if len(fresh) >= limit:
                break
            for article in self._fetch_extracts([title]):
                if article.pageid in self._seen or article.chars < min_chars:
                    continue
                self._store(article)
                fresh.append(article)
        return fresh

    def _store(self, article: Article) -> None:
        path = self.cache_dir / f"{article.pageid}.txt"
        path.write_text(article.text, encoding="utf-8")
        entry = {k: v for k, v in asdict(article).items() if k != "text"}
        entry["chars"] = article.chars
        entry["file"] = path.name
        with self.manifest_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._seen.add(article.pageid)

    def corpus_text(self) -> str:
        """Todo o texto já forrageado, para treino."""
        parts = []
        for path in sorted(self.cache_dir.glob("*.txt")):
            parts.append(path.read_text(encoding="utf-8"))
        return "\n\n".join(parts)

    @property
    def read_count(self) -> int:
        return len(self._seen)
