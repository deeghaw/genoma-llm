"""Parser determinístico de fatos e perguntas em português.

Transforma frases simples em fatos (sujeito, relação, objeto) e
perguntas em consultas estruturadas. Não tenta ser um parserlinguístico
geral: cobre o português usado no projeto (definições, afirmações,
perguntas de relação, composição, analogia e premissas com conceitos
inventados), de forma previsível e testável.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .semantic_memory import SemanticMemory
from .semantic_text import (ARTICLES, canonical_term, fold, raw_tokens,
                            singularize, verb_infinitive)

NEGATED_STRINGS = ("nao",)


@dataclass
class ParsedFact:
    subject: str
    subject_display: str
    relation: str
    object: str
    object_display: str
    universal: bool = False
    negated: bool = False


@dataclass
class Query:
    kind: str
    data: dict = field(default_factory=dict)


def _strip_end(text: str) -> str:
    return text.strip().rstrip(".!?;:").strip()


def _clean_phrase(raw: str) -> str:
    """Remove artigos/possessivos nas pontas e pontuação."""
    raw = _strip_end(raw)
    words = [w for w in raw.split() if w]
    drop = ARTICLES | {"meu", "minha", "seu", "sua", "nosso", "nossa"}
    while words and fold(words[0]) in drop:
        words = words[1:]
    while words and fold(words[-1]) in {"de", "do", "da", "em"}:
        words = words[:-1]
    return " ".join(words)


def _subject_key(raw: str, memory: SemanticMemory) -> tuple[str, str]:
    display = _clean_phrase(raw)
    if not display:
        return "", ""
    resolved = memory.resolve_concept(display)
    canonical = resolved or canonical_term(display)
    return canonical, display


def _object_key(raw: str, memory: SemanticMemory) -> tuple[str, str]:
    display = _clean_phrase(raw)
    if not display:
        return "", ""
    resolved = memory.resolve_concept(display)
    canonical = resolved or canonical_term(display)
    return canonical, display


def _split_objects(raw: str) -> list[str]:
    """Separa 'pelo e garras' em objetos; preserva frases com ' e ' sem
    cara de lista? Para o vocabulário do projeto, separar por ' e ' é seguro
    quando cada parte tem conteúdo."""
    raw = _strip_end(raw)
    parts = [p.strip() for p in raw.split(" e ") if p.strip()]
    return parts or [raw]


def _looks_like_pronoun_subject(subject: str) -> bool:
    first = fold(subject).split()[0] if subject.split() else ""
    return first in {"eu", "voce", "nos", "eles", "elas"} or first.startswith(
        ("meu", "minha", "seu", "sua"))


# ----------------------------------------------------------------------
# Fatos
# ----------------------------------------------------------------------
_STATEMENT_PREFIX = __import__("re").compile(
    r"^(?:(?:na verdade|corrigindo|desculpe|voce errou|nao|não)\s*[,:]?\s*|"
    r"(?:considere|suponha|imagine|saiba|vamos supor|digamos|"
    r"tenho certeza de|acredito|acho|lembre(?:-se)? de)\s+(?:que\s+)?)+",
    flags=__import__("re").IGNORECASE,
)


def _parse_single_statement(text: str, memory: SemanticMemory) -> list[ParsedFact]:
    import re
    sentence = _strip_end(text)
    if not sentence:
        return []
    if re.search(
        r"\b(?:meu nome\s+(?:e|é)|eu me chamo|me chamo|"
        r"pode me chamar de|me chama de|pode chamar de)\b",
        fold(sentence),
    ):
        return []
    previous = None
    while previous != sentence:
        previous = sentence
        sentence = _STATEMENT_PREFIX.sub("", sentence, count=1).strip()
    if not sentence:
        return []
    folded = fold(sentence)
    universal = False
    negated_universal = False

    universal_match = None
    for prefix in ("todos os ", "todas as ", "todos ", "todas ", "todo ", "toda "):
        if folded.startswith(prefix):
            universal_match = (prefix, folded[len(prefix):])
            break
    if folded.startswith("nenhum ") or folded.startswith("nenhuma "):
        prefix_len = len("nenhum ") if folded.startswith("nenhum ") else len("nenhuma ")
        universal = True
        negated_universal = True
        body = folded[prefix_len:]
    elif universal_match:
        prefix, body = universal_match
        universal = True
        body = body
    else:
        body = folded

    body = body.strip()

    # Sujeito + conectivo + complemento. Tentamos os padrões mais
    # específicos primeiro; o conectivo "e" cobre tanto "é" quanto "e"
    # depois de dobrar acentos, então usamos pistas estruturais.
    def make(subject_raw: str, relation: str, object_raw: str,
             negated: bool = False) -> list[ParsedFact]:
        s_key, s_display = _subject_key(subject_raw, memory)
        if not s_key or _looks_like_pronoun_subject(s_display):
            return []
        facts: list[ParsedFact] = []
        if relation in {"is_a", "is_not_a", "part_of", "not_part_of",
                        "opposite_of"}:
            objects = [object_raw]
        else:
            objects = _split_objects(object_raw)
        for obj_raw in objects:
            if not obj_raw.strip():
                continue
            o_key, o_display = _object_key(obj_raw, memory)
            if not o_key:
                continue
            # "e"/"é" com dois conceitos: se a frase tem mais de um verbo,
            # não é uma afirmação simples.
            facts.append(ParsedFact(
                subject=s_key, subject_display=s_display,
                relation=relation, object=o_key, object_display=o_display,
                universal=universal, negated=negated,
            ))
        return facts

    # 1) padrões de traço negativo: "X não tem Y", "X não pode Y"... 
    neg_patterns = [
        (r"^(?P<s>.+?)\s+nao\s+(?:tem|possui)\s+(?P<o>.+)$", "does_not_have"),
        (r"^(?P<s>.+?)\s+nao\s+(?:pode|consegue)\s+(?P<o>.+)$", "cannot"),
        (r"^(?P<s>.+?)\s+nao\s+(?:vive|mora|habita)\s+(?:em|na|no|nas|nos)\s+(?P<o>.+)$",
         "does_not_live_in"),
        (r"^(?P<s>.+?)\s+nao\s+(?:come|se alimenta de)\s+(?P<o>.+)$", "does_not_eat"),
        (r"^(?P<s>.+?)\s+nao\s+produz\s+(?P<o>.+)$", "does_not_produce"),
        (r"^(?P<s>.+?)\s+nao\s+(?:e|sao)\s+(?P<o>.+)$", "is_not_a"),
    ]
    for pattern, relation in neg_patterns:
        match = __import__("re").match(pattern, body)
        if match and not _has_extra_verb(match.group("s")):
            facts = make(match.group("s"), relation, match.group("o"), True)
            if facts:
                return facts

    # 2) negação de verbo intransitivo: "o pinguim não voa"
    import re
    match = re.match(r"^(?P<s>.+?)\s+nao\s+(?P<v>[a-z]+)$", body)
    if match:
        infinitive = verb_infinitive(match.group("v"), strict=True)
        if infinitive and not _has_extra_verb(match.group("s")):
            facts = make(match.group("s"), "cannot", infinitive, True)
            if facts:
                return facts

    # 3) traços positivos
    positive_patterns = [
        (r"^(?P<s>.+?)\s+(?:tem|possui)\s+(?P<o>.+)$", "has"),
        (r"^(?P<s>.+?)\s+(?:pode|consegue)\s+(?P<o>.+)$", "can"),
        (r"^(?P<s>.+?)\s+(?:vive|mora|habita)\s+(?:em|na|no|nas|nos)\s+(?P<o>.+)$",
         "lives_in"),
        (r"^(?P<s>.+?)\s+(?:come|se alimenta de)\s+(?P<o>.+)$", "eats"),
        (r"^(?P<s>.+?)\s+produz\s+(?P<o>.+)$", "produces"),
        (r"^(?P<s>.+?)\s+(?:faz parte de|e parte de)\s+(?P<o>.+)$", "part_of"),
        (r"^(?P<s>.+?)\s+(?:e o oposto de|e oposto de|e contrario de)\s+(?P<o>.+)$",
         "opposite_of"),
    ]
    negative_relations = {
        "is_a": "is_not_a",
        "has": "does_not_have",
        "can": "cannot",
        "lives_in": "does_not_live_in",
        "eats": "does_not_eat",
        "produces": "does_not_produce",
        "part_of": "not_part_of",
    }
    for pattern, relation in positive_patterns:
        match = re.match(pattern, body)
        if match and not _has_extra_verb(match.group("s")):
            if negated_universal:
                relation = negative_relations.get(relation, relation)
            facts = make(match.group("s"), relation, match.group("o"),
                         negated=negated_universal or facts_negated(relation))
            if facts:
                return facts

    # 4) verbo intransitivo conjugado: "o pardal voa", "o gato mia"
    match = re.match(r"^(?P<s>.+?)\s+(?P<v>[a-z]+)$", body)
    if match:
        infinitive = verb_infinitive(match.group("v"), strict=True)
        if infinitive and not _has_extra_verb(match.group("s")):
            relation = "cannot" if negated_universal else "can"
            facts = make(match.group("s"), relation, infinitive,
                         negated=negated_universal)
            if facts:
                return facts

    # 5) "X é (um) Y" / "X são Y" — cuidado com "e" de conjunção. Se o
    # texto original (com acentos) tem "é", é verbo; sem acento, só
    # aceitamos quando o verbo é "são" ou o complemento parece
    # predicativo (artigo) e não há outro verbo depois.
    match = re.match(r"^(?P<s>.+?)\s+(?P<v>e|sao)\s+(?P<o>.+)$", body)
    if match and not _has_extra_verb(match.group("s")):
        subject_raw = match.group("s")
        object_raw = match.group("o")
        verb = match.group("v")
        if (" e " not in subject_raw and " e " not in object_raw
                and not _has_extra_verb(object_raw)):
            if verb == "sao" or _has_accented_e_is(sentence) or _starts_with_article(
                    object_raw):
                relation = "is_not_a" if negated_universal else "is_a"
                facts = make(subject_raw, relation, object_raw,
                             negated=negated_universal)
                if facts:
                    return facts

    return []


def facts_negated(relation: str) -> bool:
    return relation.startswith(("does_not", "is_not")) or relation in {
        "cannot", "not_part_of",
    }


def _has_accented_e_is(sentence: str) -> bool:
    import re
    return bool(re.search(r"\b[éeÉ]\b", sentence))


def _starts_with_article(phrase: str) -> bool:
    tokens = phrase.split()
    return bool(tokens) and fold(tokens[0]) in ARTICLES


def _has_extra_verb(text: str) -> bool:
    import re
    folded = fold(text)
    return bool(re.search(
        r"\b(?:e|sao|tem|tem|têm|pode|podem|consegue|conseguem|vive|vivem|"
        r"mora|moram|produz|produzem|come|comem|faz|fazem)\b", folded))


def _split_compound_clauses(sentence: str) -> list[str]:
    """Separa 'X é Y e Z é W' ou 'X é Y, mas Z é W' em cláusulas."""
    import re
    sentence = _strip_end(sentence)
    # vírgula + conectivo
    parts = re.split(r",\s*(?:e|mas|porem|porém)\s+", sentence)
    if len(parts) > 1:
        return [p for p in parts if p.strip()]
    # " e " ligando duas orações completas (cada lado tem verbo)
    for match in re.finditer(r"\s+e\s+", sentence, flags=re.IGNORECASE):
        left = sentence[:match.start()].strip()
        right = sentence[match.end():].strip()
        if (_clause_has_verb(left) and _clause_has_verb(right)
                and not _starts_with_verb(right)):
            return [left, right]
    return [sentence]


def _clause_has_verb(text: str) -> bool:
    import re
    return bool(re.search(
        r"\b(?:e|sao|tem|pode|consegue|vive|mora|produz|come|faz)\b",
        fold(text)))


def _starts_with_verb(text: str) -> bool:
    words = fold(text).split()
    return bool(words) and words[0] in {
        "e", "tem", "pode", "consegue", "vive", "mora", "produz", "come",
        "faz", "nao",
    }


def _subject_from_clause(left_fact: ParsedFact) -> str:
    return left_fact.subject_display


_INTERROGATIVE_STARTS = (
    "o que", "qual", "quais", "quem", "onde", "como", "quanto", "quando",
    "por que", "me diga", "me explique", "me responda", "me fale",
    "liste", "mostre", "explique", "defina", "descreva", "voce sabe",
    "voce pode", "sera que", "e verdade", "confirma", "quanto vale",
)


def _is_interrogative_sentence(sentence: str) -> bool:
    stripped = sentence.strip()
    if stripped.endswith("?"):
        return True
    folded = fold(stripped)
    return folded.startswith(_INTERROGATIVE_STARTS)


def parse_facts(text: str, memory: SemanticMemory) -> list[ParsedFact]:
    """Extrai fatos de uma ou mais frases (inclui elipse de sujeito)."""
    from .semantic_text import split_sentences
    facts: list[ParsedFact] = []
    clauses: list[str] = []
    for sentence in split_sentences(text or ""):
        if _is_interrogative_sentence(sentence):
            continue
        clauses.extend(_split_compound_clauses(sentence))
    for clause in clauses:
        found = _parse_single_statement(clause, memory)
        if found:
            facts.extend(found)
            continue
        # tenta elipse: "O zorbo é mamífero e tem pelo"
        import re
        match = re.match(
            r"^(?P<first>.+?)\s+e\s+(?P<rest>(?:nao\s+)?(?:tem|possui|pode|"
            r"consegue|vive|mora|produz|come|se alimenta de)\b.+)$",
            clause, flags=re.IGNORECASE)
        if match:
            first_facts = _parse_single_statement(match.group("first"), memory)
            if len(first_facts) == 1:
                subject = first_facts[0].subject_display
                second = _parse_single_statement(
                    f"{subject} {match.group('rest')}", memory)
                if second:
                    facts.extend(first_facts)
                    facts.extend(second)
                    continue
        facts.extend(found)
    # remove duplicatas preservando ordem
    unique: list[ParsedFact] = []
    seen = set()
    for fact in facts:
        key = (fact.subject, fact.relation, fact.object)
        if key not in seen:
            seen.add(key)
            unique.append(fact)
    return unique


# ----------------------------------------------------------------------
# Perguntas
# ----------------------------------------------------------------------
def _strip_prefixes(text: str) -> str:
    import re
    text = fold(_strip_end(text))
    prefixes = [
        "e verdade que", "voce pode me dizer", "confirma que", "sera que",
        "me responda", "responda", "me diga", "voce sabe", "por favor",
        "agora", "entao", "mas", "e",
    ]
    pattern = re.compile(
        r"^(?:(?:" + "|".join(re.escape(p) for p in prefixes) + r")\s+)+"
    )
    previous = None
    while previous != text:
        previous = text
        text = pattern.sub("", text).strip()
    return text


def _map_verb_to_relation(verb: str) -> str | None:
    verb = fold(verb)
    mapping = {
        "e": "is_a", "sao": "is_a",
        "tem": "has", "possuem": "has", "possui": "has", "possuem": "has",
        "pode": "can", "podem": "can", "consegue": "can", "conseguem": "can",
        "vive": "lives_in", "vivem": "lives_in", "mora": "lives_in",
        "come": "eats", "comem": "eats", "produz": "produces",
        "produzem": "produces",
    }
    return mapping.get(verb)


def parse_conditions(raw: str, first_relation: str = "has"
                     ) -> list[tuple[str, str]]:
    """Interpreta 'tem bigodes e pode miar' -> [(has,bigode),(can,miar)]."""
    conditions: list[tuple[str, str]] = []
    chunks = [c.strip() for c in raw.split(" e ") if c.strip()]
    current = first_relation
    for chunk in chunks:
        folded_chunk = fold(chunk)
        matched_verb = None
        for prefix, relation in (
            ("tem ", "has"), ("possui ", "has"), ("pode ", "can"),
            ("consegue ", "can"), ("vive em ", "lives_in"),
            ("vive na ", "lives_in"), ("vive no ", "lives_in"),
            ("come ", "eats"), ("produz ", "produces"),
        ):
            if folded_chunk.startswith(prefix):
                matched_verb = (prefix, relation)
                break
        if matched_verb:
            prefix, relation = matched_verb
            obj = chunk[len(prefix):].strip()
            current = relation
        else:
            words = folded_chunk.split()
            infinitive = verb_infinitive(words[0], strict=True) if words else None
            if infinitive and len(words) == 1:
                current = "can"
                obj = infinitive
            elif infinitive and words[0] in {
                "voa", "nada", "corre", "late", "mia", "canta", "pula",
                "rasteja", "vive", "mora", "produz", "come",
            }:
                current = "can"
                obj = infinitive + (" " + " ".join(words[1:]) if len(words) > 1 else "")
            else:
                obj = chunk
        obj_clean = canonical_term(_clean_phrase(obj)) or canonical_term(obj)
        if obj_clean:
            conditions.append((current, obj_clean))
    return conditions


def parse_question(question: str, memory: SemanticMemory) -> Query | None:
    """Converte uma pergunta/período em consulta estruturada."""
    import re
    if not question or not question.strip():
        return None
    sentence = _strip_prefixes(question)
    if sentence.endswith("?"):
        sentence = sentence[:-1].strip()
    folded = sentence
    if not folded:
        return None

    def concept(raw: str) -> tuple[str, str]:
        display = _clean_phrase(raw)
        resolved = memory.resolve_concept(display)
        return resolved or canonical_term(display), display

    # Definição
    definition_prefixes = (
        "o que e ", "o que sao ", "o que significa ", "o que quer dizer ",
        "qual e o significado de ", "qual o significado de ", "defina ",
        "definicao de ", "descreva ", "fale sobre ", "me fale sobre ",
        "me explique ", "explique ",
    )
    for prefix in definition_prefixes:
        if folded.startswith(prefix):
            rest = sentence[len(prefix):].strip()
            rest_folded = fold(rest)
            for inner in ("o que e ", "o que sao ", "o que significa ",
                          "quem e ", "o que "):
                if rest_folded.startswith(inner):
                    rest = rest[len(inner):].strip()
                    break
            rest = _clean_phrase(rest)
            if not rest:
                break
            rest_folded = fold(rest)
            for opp_prefix in ("o oposto de ", "o contrario de ",
                               "oposto de ", "contrario de "):
                if rest_folded.startswith(opp_prefix):
                    subject_raw = rest[len(opp_prefix):].strip()
                    subject_key = memory.resolve_concept(
                        subject_raw) or canonical_term(subject_raw)
                    return Query("trait_list", {
                        "subject": subject_key,
                        "relation": "opposite_of",
                    })
            key = memory.resolve_concept(rest) or canonical_term(rest)
            return Query("definition", {"concept": key, "text": rest})

    # Composição: o que X e Y têm em comum?
    match = re.match(
        r"^o que\s+(?P<a>.+?)\s+e\s+(?P<b>.+?)\s+(?:tem|possuem)\s+em comum$",
        folded)
    if match:
        a, _ = concept(match.group("a"))
        b, _ = concept(match.group("b"))
        return Query("composition_common", {"a": a, "b": b})

    # Composição: qual/quais destes ...
    match = re.match(
        r"^(?:qual|quais)\s+(?:desse|dessa|desses|dessas|deste|desta|destes|destas)\s+"
        r"(?P<verb>e|sao|tem|possuem|podem|pode|conseguem|consegue)\s+"
        r"(?P<obj>[^:]+?)\s*:\s*(?P<items>.+)$", folded)
    if match:
        relation = _map_verb_to_relation(match.group("verb")) or "is_a"
        obj_key, _ = _object_key(match.group("obj"), memory)
        raw_items = re.split(r",|\s+e\s+|\s+ou\s+", match.group("items"))
        candidates = []
        for item in raw_items:
            item_key, item_display = _subject_key(item, memory)
            if item_key:
                candidates.append(item_key)
        return Query("composition_which", {
            "candidates": candidates, "relation": relation, "object": obj_key,
        })
    # variação: entre X, Y e Z, qual é ...
    match = re.match(
        r"^entre\s+(?P<items>.+?),\s*qual\s+(?P<verb>e|tem|pode)\s+"
        r"(?P<obj>.+)$", folded)
    if match:
        relation = _map_verb_to_relation(match.group("verb")) or "is_a"
        obj_key, _ = _object_key(match.group("obj"), memory)
        candidates = [
            _subject_key(item, memory)[0]
            for item in re.split(r",|\s+e\s+|\s+ou\s+", match.group("items"))
            if _subject_key(item, memory)[0]
        ]
        return Query("composition_which", {
            "candidates": candidates, "relation": relation, "object": obj_key,
        })

    # Analogia: X está para Y assim como Z está para ?
    match = re.match(
        r"^(?P<a>.+?)\s+(?:esta|e)\s+para\s+(?P<b>.+?)\s+assim como\s+"
        r"(?P<c>.+?)\s+(?:esta|e)\s+para\s*(?:o que|quem|qual|que)?$",
        folded)
    if match:
        a, _ = concept(match.group("a"))
        b, _ = concept(match.group("b"))
        c, _ = concept(match.group("c"))
        return Query("analogy", {"a": a, "b": b, "c": c})

    # Relação entre dois conceitos
    match = re.match(
        r"^qual\s+(?:e\s+)?a\s+relacao\s+entre\s+(?P<a>.+?)\s+e\s+(?P<b>.+)$",
        folded)
    if match:
        a, _ = concept(match.group("a"))
        b, _ = concept(match.group("b"))
        return Query("relation_between", {"a": a, "b": b})

    # Identificação: qual animal tem X e Y?
    match = re.match(r"^(?:qual|que)\s+(?P<rest>.+)$", folded)
    if match:
        rest = match.group("rest")
        words = rest.split()
        verb_index = None
        for index, word in enumerate(words):
            if word in {"tem", "possui", "pode", "consegue", "voa", "nada",
                        "corre", "late", "mia", "canta", "pula", "rasteja",
                        "produz", "come", "vive"}:
                verb_index = index
                break
        if verb_index is not None and verb_index >= 1:
            kind_raw = " ".join(words[:verb_index])
            kind_key = memory.resolve_concept(kind_raw)
            # só trata como identificação se o "tipo" for uma categoria
            if kind_key:
                verb = words[verb_index]
                after = " ".join(words[verb_index + 1:])
                if verb in {"tem", "possui", "pode", "consegue"}:
                    first_rel = "has" if verb in {"tem", "possui"} else "can"
                    conditions = parse_conditions(
                        f"{verb} {after}".strip(), first_relation=first_rel)
                else:
                    infinitive = verb_infinitive(verb, strict=True) or verb
                    conditions = [("can", canonical_term(infinitive))]
                if conditions:
                    return Query("identify", {
                        "kind": kind_key, "conditions": conditions,
                    })

    # O que X tem / pode / come / produz / onde vive / oposto
    match = re.match(r"^o que\s+(?P<s>.+?)\s+(?:tem|possui)$", folded)
    if match:
        s, _ = concept(match.group("s"))
        if not _subject_looks_invalid(s):
            return Query("trait_list", {"subject": s, "relation": "has"})
    match = re.match(
        r"^o que\s+(?P<s>.+?)\s+(?:pode fazer|pode|consegue fazer|consegue)$",
        folded)
    if match:
        s, _ = concept(match.group("s"))
        if not _subject_looks_invalid(s):
            return Query("trait_list", {"subject": s, "relation": "can"})
    match = re.match(r"^(?:quais sao as habilidades|o que sabe fazer) de\s+(?P<s>.+)$",
                     folded)
    if match:
        s, _ = concept(match.group("s"))
        if not _subject_looks_invalid(s):
            return Query("trait_list", {"subject": s, "relation": "can"})
    match = re.match(r"^onde\s+(?P<s>.+?)\s+(?:vive|mora|habita)$", folded)
    if match:
        s, _ = concept(match.group("s"))
        if not _subject_looks_invalid(s):
            return Query("trait_list", {"subject": s, "relation": "lives_in"})
    match = re.match(r"^o que\s+(?P<s>.+?)\s+(?:come|produz)$", folded)
    if match:
        s, _ = concept(match.group("s"))
        relation = "eats" if folded.endswith("come") else "produces"
        if not _subject_looks_invalid(s):
            return Query("trait_list", {"subject": s, "relation": relation})
    match = re.match(
        r"^(?:qual\s+(?:e\s+)?o\s+oposto|o que\s+e\s+o\s+contrario)\s+de\s+(?P<s>.+)$",
        folded)
    if match:
        s, _ = concept(match.group("s"))
        return Query("trait_list", {"subject": s, "relation": "opposite_of"})
    match = re.match(r"^do que\s+(?P<s>.+?)\s+faz parte$", folded)
    if match:
        s, _ = concept(match.group("s"))
        return Query("trait_list", {"subject": s, "relation": "part_of"})

    # Composição com dois sujeitos: "X e Y são Z?" / "X e Y têm Z?"
    match = re.match(
        r"^(?P<left>.+?)\s+(?P<verb>sao|tem|possuem|podem|podem|conseguem|"
        r"pode|consegue)\s+(?P<obj>.+)$", folded)
    if match and " e " in match.group("left"):
        left_parts = [p.strip() for p in match.group("left").split(" e ")]
        if len(left_parts) >= 2 and all(left_parts):
            subjects = [concept(part)[0] for part in left_parts]
            relation = _map_verb_to_relation(match.group("verb")) or "is_a"
            obj_raw = match.group("obj")
            obj_folded = fold(obj_raw)
            for prefix in ("ambos ", "ambas ", "os dois ", "as duas "):
                if obj_folded.startswith(prefix):
                    obj_raw = obj_raw[len(prefix):]
                    break
            obj_key, _ = _object_key(obj_raw, memory)
            if subjects and obj_key:
                return Query("composition_both", {
                    "subjects": subjects, "relation": relation,
                    "object": obj_key,
                })

    # "X é um Y que <predicado>?"
    match = re.match(
        r"^(?P<s>.+?)\s+(?:e|sao)\s+(?:um |uma |o |a )?(?P<kind>[a-z ]+?)\s+que\s+"
        r"(?P<pred>.+)$", folded)
    if match:
        s_key, _ = concept(match.group("s"))
        kind_key = memory.resolve_concept(match.group("kind"))
        if kind_key:
            pred = match.group("pred")
            first_rel = "has"
            if pred.startswith(("tem ", "possui ", "pode ", "consegue ")):
                pred_full = pred
            else:
                pred_full = pred
            conditions = parse_conditions(pred_full, first_relation=first_rel)
            if conditions:
                return Query("subject_that", {
                    "subject": s_key, "kind": kind_key,
                    "conditions": conditions,
                })

    # Perguntas negativas: "X não é Y?", "X não tem Y?", "X não voa?"
    match = re.match(
        r"^(?P<s>.+?)\s+nao\s+(?P<verb>e|sao|tem|possui|pode|consegue|"
        r"vive|mora|produz|come)\b\s*(?:em |na |no )?(?P<obj>.*)$", folded)
    if match:
        s_key, _ = concept(match.group("s"))
        verb = match.group("verb")
        obj_raw = match.group("obj")
        if verb in {"vive", "mora"}:
            relation = "lives_in"
        else:
            relation = _map_verb_to_relation(verb) or "is_a"
        o_key, _ = _object_key(obj_raw, memory) if obj_raw.strip() else ("", "")
        if s_key and o_key:
            return Query("negated_yes", {
                "subject": s_key, "relation": relation, "object": o_key,
            })
    match = re.match(r"^(?P<s>.+?)\s+nao\s+(?P<v>[a-z]+)$", folded)
    if match:
        infinitive = verb_infinitive(match.group("v"), strict=True)
        if infinitive:
            s_key, _ = concept(match.group("s"))
            if not _subject_looks_invalid(s_key):
                return Query("negated_yes", {
                    "subject": s_key, "relation": "can",
                    "object": canonical_term(infinitive),
                })

    # "A alegria é o oposto da tristeza?"
    match = re.match(
        r"^(?P<s>.+?)\s+(?:e|sao)\s+(?:o\s+|a\s+)?(?:oposto|contrario)\s+"
        r"(?:de|da|do|dos|das)\s+(?P<o>.+)$", folded)
    if match:
        s_key, _ = concept(match.group("s"))
        o_key, _ = concept(match.group("o"))
        if s_key and o_key:
            return Query("trait_yes", {
                "subject": s_key, "relation": "opposite_of", "object": o_key,
            })

    # Relações sim/não simples
    match = re.match(
        r"^(?P<s>.+?)\s+(?P<verb>e|sao|tem|possui|pode|consegue|vive|mora|"
        r"produz|come)\s*(?P<prep>em |na |no )?(?P<o>.+)$", folded)
    if match and " que " not in match.group("s"):
        s_key, _ = concept(match.group("s"))
        verb = match.group("verb")
        obj_raw = match.group("o")
        if verb in {"vive", "mora"}:
            relation = "lives_in"
        elif verb == "come":
            relation = "eats"
        elif verb == "produz":
            relation = "produces"
        else:
            relation = _map_verb_to_relation(verb) or "is_a"
        o_key, _ = _object_key(obj_raw, memory)
        if (s_key and o_key and not _subject_looks_invalid(s_key)
                and "," not in obj_raw
                and not any(word in obj_raw.split() for word in (
                    "lembra", "lembrar", "disse", "falei", "perguntei",
                    "chamo", "significa", "voce"))):
            return Query("trait_yes", {
                "subject": s_key, "relation": relation, "object": o_key,
            })

    # "X voa?" / "X late?"
    match = re.match(r"^(?P<s>.+?)\s+(?P<v>[a-z]+)$", folded)
    if match:
        infinitive = verb_infinitive(match.group("v"), strict=True)
        if infinitive:
            s_key, _ = concept(match.group("s"))
            if s_key and not _subject_looks_invalid(s_key):
                return Query("trait_yes", {
                    "subject": s_key, "relation": "can",
                    "object": canonical_term(infinitive),
                })

    # "E verdade que ..." já foi retirado pelo strip de prefixos e
    # caiu nos padrões acima; se sobrou algo, não é consulta conhecida.
    return None


def _subject_looks_invalid(subject: str) -> bool:
    if subject in {
        "", "o que", "que", "qual", "quais", "quem", "quanto", "quantos",
        "quantas", "onde", "como", "quando", "por que", "porque",
    }:
        return True
    if subject.startswith(
        ("o que ", "que ", "qual ", "quais ", "quem ", "quanto ", "quantos ",
         "quantas ", "como ", "onde ", "quando ", "por que ", "porque ")):
        return True
    if " voce " in f" {subject} " or " eu " in f" {subject} ":
        return True
    first = subject.split()[0] if subject.split() else ""
    if first in {
        "meu", "minha", "meus", "minhas", "seu", "sua", "seus", "suas",
        "nosso", "nossa", "eu", "voce", "ele", "ela", "eles", "elas",
        "isso", "isto", "que",
    }:
        return True
    return False
