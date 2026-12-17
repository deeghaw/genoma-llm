"""Busca lexical no acervo local, com trechos e procedência."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..semantic_text import fold
from .base import Skill, SkillResult, SkillSpec


RESEARCH_SPEC = SkillSpec(
    id="pesquisa",
    name="Conhecimento e pesquisa",
    description="Recupera trechos do acervo local e identifica suas fontes.",
    capabilities=("busca_local", "trechos_relevantes", "citacao_de_fontes"),
    requirements=("acervo local em data/wiki com manifest de procedência",),
    examples=("O que é fotossíntese?", "Pesquise no acervo sobre DNA"),
)
_STOPWORDS = {
    "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos",
    "e", "em", "entre", "essa", "esse", "esta", "este", "eu", "me", "meu",
    "minha", "na", "nas", "no", "nos", "o", "os", "ou", "para", "por",
    "qual", "quais", "que", "se", "sobre", "um", "uma", "umas", "uns", "é",
    "são", "fale", "falar", "explique", "explicar", "pesquise", "pesquisar",
    "conte", "diga", "defina", "definir", "quem", "onde", "quando",
    "quanto", "quantos", "quantas", "porque", "sera", "será",
}


def _tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", fold(text))
        if len(token) > 1 and token not in _STOPWORDS
    }


class LocalResearchSkill(Skill):
    spec = RESEARCH_SPEC

    def __init__(self, corpus_dir: str | Path = "data/wiki") -> None:
        self.corpus_dir = Path(corpus_dir)
        self.manifest_path = self.corpus_dir / "manifest.jsonl"
        self._stamp: tuple[int, int] | None = None
        self._entries: list[dict] = []

    def _load_entries(self) -> list[dict]:
        try:
            stat = self.manifest_path.stat()
        except FileNotFoundError:
            return []
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp == self._stamp:
            return self._entries
        entries = []
        with self.manifest_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Manifest inválido na linha {line_number}."
                    ) from error
                if isinstance(entry, dict) and isinstance(entry.get("file"), str):
                    entries.append(entry)
        self._entries = entries
        self._stamp = stamp
        return entries

    def run(self, value: str) -> SkillResult:
        if not isinstance(value, str) or not value.strip() or len(value) > 1000:
            raise ValueError("A consulta precisa conter de 1 a 1.000 caracteres.")
        terms = _tokens(value)
        if not terms:
            raise ValueError("A consulta precisa conter termos pesquisáveis.")

        candidates = []
        for entry in self._load_entries():
            title = entry.get("title", "")
            if not isinstance(title, str):
                continue
            title_terms = _tokens(title)
            overlap = len(terms & title_terms)
            if overlap:
                candidates.append((overlap / len(terms), entry))
        candidates.sort(
            key=lambda item: (-item[0], str(item[1].get("title", "")).casefold())
        )

        results = []
        for title_score, entry in candidates[:12]:
            filename = entry["file"]
            if Path(filename).name != filename:
                raise ValueError("O manifest contém um caminho de fonte inválido.")
            path = self.corpus_dir / filename
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
            ranked = []
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                overlap = len(terms & _tokens(sentence))
                if overlap:
                    ranked.append((overlap, sentence))
            ranked.sort(key=lambda item: (-item[0], len(item[1])))
            excerpt = " ".join(sentence for _, sentence in ranked[:2])
            if not excerpt:
                excerpt = text[:600].strip()
            results.append((title_score, entry, excerpt[:700]))
            if len(results) >= 3:
                break

        if not results:
            return SkillResult(
                "Não encontrei um trecho correspondente no acervo local.",
                success=False,
                confidence=0.0,
                metadata={"matches": 0},
            )
        citations = []
        snippets = []
        for _, entry, excerpt in results:
            title = str(entry.get("title") or "(sem título)")
            source = str(entry.get("source") or "fonte local")
            url = entry.get("url")
            license_note = entry.get("license")
            citation = f"{title} — {source}"
            if url:
                citation += f" ({url})"
            if license_note:
                citation += f"; licença: {license_note}"
            citations.append(citation)
            snippets.append(f"Trecho de “{title}”: {excerpt}")
        return SkillResult(
            "Encontrei estes trechos no acervo local:\n"
            + "\n".join(snippets)
            + "\nFontes:\n"
            + "\n".join(f"- {citation}" for citation in citations),
            evidence=citations,
            confidence=min(0.95, 0.65 + 0.1 * len(results)),
            metadata={"matches": len(results)},
        )
