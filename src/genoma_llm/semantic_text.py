"""Utilidades de texto para a camada semântica (pt-BR, sem dependências).

A normalização preserva o texto original para exibição, mas cria uma
forma dobrável (sem acentos, minúscula) usada para casar conceitos,
relações e intenções. O singularizador é propositalmente simples e
determinístico: cobre o vocabulário do projeto e palavras inventadas
regulares ("zorbo/zorbos", "flingo/flingos").
"""
from __future__ import annotations

import re
import unicodedata

ARTICLES = {
    "o", "a", "os", "as", "um", "uma", "uns", "umas",
    "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "ao", "aos", "à", "às",
}
INVARIANT_S = {
    "seis", "tres", "dois", "duas", "mas", "mais", "menos", "lapis",
    "onibus", "virus", "tenis", "pais", "gases", "sim", "nao",
}
# Formas verbais frequentes no vocabulário do projeto -> infinitivo.
VERBS_TO_INFINITIVE = {
    "voa": "voar", "voam": "voar",
    "nada": "nadar", "nadam": "nadar",
    "corre": "correr", "correm": "correr",
    "late": "latir", "latem": "latir",
    "mia": "miar", "miam": "miar",
    "canta": "cantar", "cantam": "cantar",
    "pula": "pular", "pulam": "pular",
    "rasteja": "rastejar", "rastejam": "rastejar",
    "amamenta": "amamentar", "amamentam": "amamentar",
    "morde": "morder", "mordem": "morder",
    "come": "comer", "comem": "comer",
    "vive": "viver", "vivem": "viver",
    "mora": "morar", "moram": "morar",
    "produz": "produzir", "produzem": "produzir",
    "faz": "fazer", "fazem": "fazer",
    "flutua": "flutuar", "flutuam": "flutuar",
    "carrega": "carregar", "carregam": "carregar",
    "trabalha": "trabalhar", "trabalham": "trabalhar",
    "pica": "picar", "picam": "picar",
    "caca": "cacar", "cacam": "cacar",
    "gira": "girar", "giram": "girar",
    "bota": "botar", "botam": "botar",
    "poe": "botar", "poem": "botar",
    "transporta": "transportar", "transportam": "transportar",
    "andal": "andar",
    "anda": "andar", "andam": "andar",
    "pensa": "pensar", "pensam": "pensar",
    "fala": "falar", "falam": "falar",
    "marteia": "martelar", "martela": "martelar",
    "pregar": "pregar", "pregam": "pregar",
    "serra": "serrar", "serram": "serrar",
    "corta": "cortar", "cortam": "cortar",
    "informa": "informar", "informam": "informar",
    "ensina": "ensinar", "ensinam": "ensinar",
    "processa": "processar", "processam": "processar",
    "calcula": "calcular", "calculam": "calcular",
    "aprende": "aprender", "aprendem": "aprender",
    "respira": "respirar", "respiram": "respirar",
    "alimenta": "alimentar", "alimentam": "alimentar",
    "cresce": "crescer", "crescem": "crescer",
    "nasce": "nascer", "nascem": "nascer",
}


def fold(text: str) -> str:
    """Minúsculas sem acentos (NFKD)."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(
        ch for ch in decomposed if not unicodedata.combining(ch)
    ).lower()


def clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def singularize(word: str) -> str:
    """Singularização regular e conservadora para pt-BR."""
    word = fold(word)
    if not word or word in INVARIANT_S or len(word) <= 3:
        return word
    if re.search(r"\d", word):
        return word
    if word.endswith("oes"):
        return word[:-3] + "ao"
    if word.endswith("aes"):
        return word[:-3] + "ao"
    if word.endswith("ais"):
        return word[:-2] + "l"
    if word.endswith("eis"):
        return word[:-2] + "l"
    if word.endswith("ois"):
        return word[:-2] + "l"
    if word.endswith("ns"):
        return word[:-2] + "m"
    if word.endswith("zes") or word.endswith("ses"):
        return word[:-2]
    if word.endswith("res"):
        # "flores" -> "flor" (vogal + res), mas "chifres" -> "chifre"
        # (consoante + res, plural só somou "s").
        if len(word) >= 4 and word[-4] in "aeiou":
            return word[:-2]
        return word[:-1]
    if word.endswith("s"):
        return word[:-1]
    return word


def canonical_tokens(text: str) -> list[str]:
    folded = fold(text)
    tokens = re.findall(r"[a-z0-9]+", folded)
    return [singularize(token) for token in tokens]


def canonical_term(text: str) -> str:
    """Forma canônica de um termo/conceito (singular, sem acento)."""
    tokens = canonical_tokens(text)
    while tokens and tokens[0] in ARTICLES:
        tokens = tokens[1:]
    while tokens and tokens[-1] in ARTICLES:
        tokens = tokens[:-1]
    # Artigos no meio de expressões ("sangue de ...") não atrapalham a
    # comparação; remove apenas preposições iniciais já tratadas.
    return " ".join(tokens)


def raw_tokens(text: str) -> list[str]:
    """Tokens preservando acentos e caixa (para respostas e exibição)."""
    return re.findall(r"[\wÀ-ÿ]+", text, flags=re.UNICODE)


def folded_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(text))


def strip_articles_phrase(text: str) -> str:
    tokens = raw_tokens(text)
    while tokens and fold(tokens[0]) in ARTICLES:
        tokens = tokens[1:]
    words = fold(text).split()
    while words and words[0] in ARTICLES:
        words = words[1:]
    return " ".join(words)


def split_sentences(text: str) -> list[str]:
    """Quebra por . ! ? e novas linhas, mantendo o sinal final."""
    pieces: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for match in re.finditer(r"[^.!?]+[.!?]?", line):
            piece = match.group(0).strip()
            if piece and any(ch.isalnum() for ch in piece):
                pieces.append(piece)
    return pieces


def sentence_kind(sentence: str) -> str:
    stripped = sentence.strip()
    if stripped.endswith("?"):
        return "pergunta"
    if stripped.endswith("!"):
        return "exclamacao"
    return "afirmacao"


def format_list(items: list[str], conj: str = "e") -> str:
    unique: list[str] = []
    for item in items:
        if item and item not in unique:
            unique.append(item)
    if not unique:
        return ""
    if len(unique) == 1:
        return unique[0]
    if len(unique) == 2:
        return f"{unique[0]} {conj} {unique[1]}"
    return ", ".join(unique[:-1]) + f" {conj} " + unique[-1]


INFINITIVE_VERBS = set(VERBS_TO_INFINITIVE.values())


def verb_infinitive(word: str, strict: bool = False) -> str | None:
    folded = fold(word)
    if folded in VERBS_TO_INFINITIVE:
        return VERBS_TO_INFINITIVE[folded]
    if folded in INFINITIVE_VERBS:
        return folded
    if not strict and folded.endswith(("ar", "er", "ir")) and len(folded) >= 4:
        return folded
    return None


def cap_first(text: str) -> str:
    if not text:
        return text
    return text[0].upper() + text[1:]
