"""Memória semântica: conceitos, relações, herança e correção de crenças.

A memória é um grafo pequeno e inspecionável:

- conceitos têm um tipo (relação ``is_a``) e sinônimos;
- relações ligam conceitos a traços (``has``, ``can``, ``lives_in``...)
  ou a outros conceitos (``is_a``, ``part_of``, ``opposite_of``);
- traços e negações são herdados pela cadeia ``is_a``, com precedência
  do conceito mais específico (permite exceções como morcego que voa e
  pinguim que não voa);
- fatos aprendidos na conversa ficam numa camada episódica separada da
  base, então uma correção do usuário pode ser revertida sem apagar o
  conhecimento de fundo.

Tudo é determinístico e não depende de rede neural: é a parte de
"compreensão" que o transformer não precisa decorar em seus pesos.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

from .semantic_text import (canonical_term, canonical_tokens, cap_first,
                            fold, format_list, singularize)
from .semantic_seed import SEED_CONCEPTS

TRAIT_PAIRS = {
    "has": ("has", "does_not_have"),
    "does_not_have": ("has", "does_not_have"),
    "can": ("can", "cannot"),
    "cannot": ("can", "cannot"),
    "lives_in": ("lives_in", "does_not_live_in"),
    "does_not_live_in": ("lives_in", "does_not_live_in"),
    "eats": ("eats", "does_not_eat"),
    "does_not_eat": ("eats", "does_not_eat"),
    "produces": ("produces", "does_not_produce"),
    "does_not_produce": ("produces", "does_not_produce"),
    "part_of": ("part_of", "not_part_of"),
    "not_part_of": ("part_of", "not_part_of"),
    "opposite_of": ("opposite_of", None),
    "is_a": ("is_a", "is_not_a"),
    "is_not_a": ("is_a", "is_not_a"),
}
NEGATIVE_OF = {
    "has": "does_not_have",
    "does_not_have": "has",
    "can": "cannot",
    "cannot": "can",
    "lives_in": "does_not_live_in",
    "does_not_live_in": "lives_in",
    "eats": "does_not_eat",
    "does_not_eat": "eats",
    "produces": "does_not_produce",
    "does_not_produce": "produces",
    "is_a": "is_not_a",
    "is_not_a": "is_a",
    "part_of": "not_part_of",
    "not_part_of": "part_of",
}
# Relações que herdam pela cadeia is_a.
INHERITED_RELATIONS = {
    "has", "does_not_have", "can", "cannot", "lives_in", "does_not_live_in",
    "eats", "does_not_eat", "produces", "does_not_produce",
}


@dataclass
class LearnResult:
    status: str  # novo | confirmado | corrigido | contradiz | contradiz_base
    subject: str
    relation: str
    object: str

    @property
    def ok(self) -> bool:
        return self.status in {"novo", "confirmado", "corrigido"}


def _new_edgedict() -> dict[str, dict[tuple[str, str], None]]:
    return {}


class SemanticMemory:
    def __init__(self, seed: list[dict] | None = None) -> None:
        self.concepts: dict[str, dict] = {}
        self.aliases: dict[str, str] = {}
        self.displays: dict[str, str] = {}
        self.base_concepts: set[str] = set()
        self.base_edges: dict[str, dict[tuple[str, str], None]] = _new_edgedict()
        self.extra_edges: dict[str, dict[tuple[str, str], None]] = _new_edgedict()
        self._extra_concepts: set[str] = set()
        if seed is not None:
            self._load_seed(seed)

    # ------------------------------------------------------------------
    # Construção e registro de termos
    # ------------------------------------------------------------------
    def _load_seed(self, seed: list[dict]) -> None:
        # Primeiro registra todos os conceitos (para sinônimos e displays),
        # depois as relações, preservando a ordem do arquivo.
        for item in seed:
            self._add_concept(
                item["name"], kind=None, synonyms=item.get("synonyms", ()),
                definition=item.get("definition"), layer="base",
            )
        relation_fields = (
            "kind", "has", "does_not_have", "can", "cannot", "lives_in",
            "does_not_live_in", "eats", "does_not_eat", "produces",
            "does_not_produce", "part_of", "not_part_of", "opposite_of",
        )
        for item in seed:
            subject = self.resolve_concept(item["name"]) or canonical_term(item["name"])
            kind = item.get("kind")
            if kind:
                obj = self.resolve_concept(kind) or self._add_concept(kind, layer="base")
                self._add_edge("is_a", subject, obj, layer="base")
            for field in relation_fields:
                if field == "kind":
                    continue
                values = item.get(field) or ()
                if isinstance(values, str):
                    values = [values]
                for value in values:
                    if field == "opposite_of":
                        obj = self.resolve_concept(value) or self._add_concept(value, layer="base")
                    else:
                        obj = self._canonical_object(value)
                        if obj not in self.concepts and field == "part_of":
                            self._add_concept(value, layer="base")
                    self._add_edge(field, subject, obj, layer="base")

    def _register_display(self, key: str, display: str) -> None:
        if key and key not in self.displays:
            self.displays[key] = display.strip().lower()

    def _add_concept(
        self, name: str, kind: str | None = None,
        synonyms: tuple[str, ...] | list[str] = (),
        definition: str | None = None, layer: str = "extra",
    ) -> str:
        key = canonical_term(name) or fold(name).strip()
        if not key:
            raise ValueError("conceito vazio")
        display = name.strip().lower()
        if key not in self.concepts:
            self.concepts[key] = {"definition": None}
            self.displays[key] = display
            if layer == "base":
                self.base_concepts.add(key)
            else:
                self._extra_concepts.add(key)
        elif key not in self.displays:
            self.displays[key] = display
        if definition and not self.concepts[key].get("definition"):
            self.concepts[key]["definition"] = definition
        self.aliases[fold(name)] = key
        self.aliases[key] = key
        for synonym in synonyms:
            self.aliases[fold(synonym)] = key
            self.aliases[canonical_term(synonym)] = key
        return key

    def add_concept(self, name: str, kind: str | None = None,
                    synonyms: tuple[str, ...] | list[str] = (),
                    definition: str | None = None) -> str:
        """Adiciona um conceito episódico (aprendido na conversa)."""
        key = self._add_concept(name, synonyms=synonyms, definition=definition,
                                layer="extra")
        if kind:
            parent = self.resolve_concept(kind) or self._add_concept(
                kind, layer="extra")
            self._add_edge("is_a", key, parent, layer="extra")
        return key

    def _canonical_object(self, value: str) -> str:
        canonical = canonical_term(value)
        if not canonical:
            canonical = fold(value).strip()
        if canonical in self.aliases:
            return self.aliases[canonical]
        self._register_display(canonical, value)
        return canonical

    def _add_edge(self, relation: str, subject: str, obj: str,
                  layer: str = "extra") -> None:
        bucket = self.base_edges if layer == "base" else self.extra_edges
        bucket.setdefault(relation, {})[(subject, obj)] = None

    def _remove_extra_edge(self, relation: str, subject: str, obj: str) -> bool:
        edges = self.extra_edges.get(relation)
        if edges and (subject, obj) in edges:
            del edges[(subject, obj)]
            return True
        return False

    def register_alias(self, alias: str, target_key: str) -> None:
        self.aliases[fold(alias)] = target_key
        self.aliases[canonical_term(alias)] = target_key

    # ------------------------------------------------------------------
    # Resolução de termos
    # ------------------------------------------------------------------
    def resolve_concept(self, text: str) -> str | None:
        if not text:
            return None
        canonical = canonical_term(text)
        if canonical in self.aliases:
            return self.aliases[canonical]
        folded = fold(text).strip()
        if folded in self.aliases:
            return self.aliases[folded]
        words = canonical_tokens(text)
        while words and words[0] in {"o", "a", "os", "as", "um", "uma"}:
            words = words[1:]
        if words:
            joined = " ".join(words)
            if joined in self.aliases:
                return self.aliases[joined]
        return None

    def ensure_entity(self, text: str) -> str:
        """Resolve um conceito; se não existir, cria entidade episódica."""
        resolved = self.resolve_concept(text)
        if resolved:
            return resolved
        return self.add_concept(text)

    def display(self, term: str) -> str:
        key = term
        if key in self.concepts:
            return self.displays.get(key, key)
        canonical = canonical_term(term)
        if canonical in self.aliases:
            return self.displays.get(self.aliases[canonical], canonical)
        return self.displays.get(canonical, self.displays.get(term, canonical or term))

    def display_name(self, term: str) -> str:
        return cap_first(self.display(term))

    def _object_display(self, term: str) -> str:
        if term in self.aliases and self.aliases[term] in self.concepts:
            return self.display(self.aliases[term])
        return self.displays.get(term, term)

    def _alias_phrases(self) -> list[tuple[tuple[str, ...], str]]:
        phrases: dict[tuple[str, ...], str] = {}
        for alias, key in self.aliases.items():
            tokens = tuple(canonical_tokens(alias))
            if not tokens:
                continue
            # só considera aliases que existem de fato na memória
            if key in self.concepts:
                phrases[tokens] = key
        for key in self.concepts:
            tokens = tuple(canonical_tokens(key))
            if tokens:
                phrases.setdefault(tokens, key)
        return sorted(phrases.items(), key=lambda item: -len(item[0]))

    def mentions(self, text: str) -> list[str]:
        """Conceitos mencionados no texto, na ordem em que aparecem."""
        tokens = canonical_tokens(text)
        if not tokens:
            return []
        phrase_map = self._alias_phrases()
        found: list[tuple[int, str]] = []
        i = 0
        while i < len(tokens):
            matched = None
            for phrase, key in phrase_map:
                length = len(phrase)
                if tuple(tokens[i:i + length]) == phrase:
                    matched = (length, key)
                    break
            if matched:
                length, key = matched
                found.append((i, key))
                i += length
            else:
                i += 1
        result: list[str] = []
        for _, key in sorted(found):
            if key not in result:
                result.append(key)
        return result

    # ------------------------------------------------------------------
    # Consultas estruturais
    # ------------------------------------------------------------------
    def _layers(self, layers: tuple[str, ...] | None) -> tuple[str, ...]:
        return layers or ("base", "extra")

    def _concept_exists(self, key: str, layers: tuple[str, ...]) -> bool:
        if key not in self.concepts:
            return False
        if key in self.base_concepts and "base" in layers:
            return True
        if key in self._extra_concepts and "extra" in layers:
            return True
        return False

    def _edges_for(self, relation: str, layers: tuple[str, ...]):
        seen: set[tuple[str, str]] = set()
        for layer in layers:
            bucket = self.base_edges if layer == "base" else self.extra_edges
            for pair in bucket.get(relation, ()):
                if pair not in seen:
                    seen.add(pair)
                    yield pair

    def _direct_edges(self, relation: str, subject: str,
                      layers: tuple[str, ...]) -> list[str]:
        return [obj for (s, obj) in self._edges_for(relation, layers)
                if s == subject]

    def ancestors_with_distance(self, name: str,
                                layers: tuple[str, ...] = ("base", "extra")
                                ) -> list[tuple[str, int]]:
        """Cadeia is_a em largura: [(conceito, distância), ...] sem repetir."""
        if not self._concept_exists(name, layers):
            return []
        result = [(name, 0)]
        seen = {name}
        frontier = [name]
        distance = 0
        while frontier:
            distance += 1
            next_frontier: list[str] = []
            for node in frontier:
                for parent in self._direct_edges("is_a", node, layers):
                    if parent not in seen:
                        seen.add(parent)
                        result.append((parent, distance))
                        next_frontier.append(parent)
            frontier = next_frontier
        return result

    def ancestors(self, name: str, layers: tuple[str, ...] = ("base", "extra")
                  ) -> list[str]:
        return [node for node, _ in self.ancestors_with_distance(name, layers)]

    def direct_kinds(self, name: str, layers: tuple[str, ...] = ("base", "extra")
                     ) -> list[str]:
        return self._direct_edges("is_a", name, layers)

    def is_a(self, subject: str, obj: str,
             layers: tuple[str, ...] | None = None) -> bool | None:
        layers = self._layers(layers)
        subject = self.resolve_concept(subject) or canonical_term(subject)
        obj = self.resolve_concept(obj) or canonical_term(obj)
        if not subject or not obj:
            return None
        if subject == obj:
            return True
        if not self._concept_exists(subject, layers) and not self._concept_exists(obj, layers):
            return None
        chain = self.ancestors_with_distance(subject, layers)
        if any(node == obj for node, _ in chain):
            return True
        # Negação explícita (herdada pela cadeia is_a).
        for node, _ in chain:
            if any(o == obj for o in self._direct_edges("is_not_a", node, layers)):
                return False
        # Taxonomia fechada: se ambos os conceitos são conhecidos e o
        # sujeito já tem um lugar na hierarquia, a ausência de caminho
        # significa que a relação não vale.
        if self._concept_exists(obj, layers) and self._concept_exists(subject, layers):
            subject_knows_place = (
                len(chain) > 1
                or subject in self.base_concepts
                or any(s == subject for (s, _) in self._edges_for("is_not_a", layers))
            )
            if subject_knows_place:
                return False
        return None

    def trait_status(self, subject: str, relation: str, obj: str,
                     layers: tuple[str, ...] | None = None) -> bool | None:
        layers = self._layers(layers)
        subject = self.resolve_concept(subject) or canonical_term(subject)
        obj = self.resolve_concept(obj) or canonical_term(obj)
        if not subject or not obj:
            return None
        if relation == "is_a":
            return self.is_a(subject, obj, layers)
        if relation == "is_not_a":
            value = self.is_a(subject, obj, layers)
            return None if value is None else not value
        if relation == "opposite_of":
            for (s, o) in self._edges_for("opposite_of", layers):
                if (s == subject and o == obj) or (s == obj and o == subject):
                    return True
            return None
        if relation in {"part_of", "not_part_of"}:
            chain = self._part_of_chain(subject, layers)
            found = obj in chain
            if relation == "part_of":
                if found:
                    return True
                if any(self._has_direct("not_part_of", node, obj, layers)
                       for node, _ in self.ancestors_with_distance(subject, layers)):
                    return False
                return None
            if found:
                return False
            if any(self._has_direct("not_part_of", node, obj, layers)
                   for node, _ in self.ancestors_with_distance(subject, layers)):
                return True
            return None
        pair = TRAIT_PAIRS.get(relation)
        if not pair:
            return False if any(
                s == subject and o == obj
                for (s, o) in self._edges_for(relation, layers)
            ) else None
        positive_rel, negative_rel = pair
        want_positive = relation == positive_rel
        chain = self.ancestors_with_distance(subject, layers)
        if not chain:
            # entidade desconhecida ainda pode ter fato episódico direto
            chain = [(subject, 0)]
        pos_distance = None
        neg_distance = None
        for node, distance in chain:
            if pos_distance is None and self._has_direct(
                    positive_rel, node, obj, layers):
                pos_distance = distance
            if negative_rel and neg_distance is None and self._has_direct(
                    negative_rel, node, obj, layers):
                neg_distance = distance
        if pos_distance is None and neg_distance is None:
            return None
        if pos_distance is not None and neg_distance is not None:
            if pos_distance < neg_distance:
                return True if want_positive else False
            if neg_distance < pos_distance:
                return False if want_positive else True
            return None  # conflito no mesmo nível
        if pos_distance is not None:
            return True if want_positive else False
        return False if want_positive else True

    def _has_direct(self, relation: str, subject: str, obj: str,
                    layers: tuple[str, ...]) -> bool:
        return any(s == subject and o == obj
                   for (s, o) in self._edges_for(relation, layers))

    def _part_of_chain(self, subject: str,
                       layers: tuple[str, ...]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        frontier = [subject]
        while frontier:
            next_frontier = []
            for node in frontier:
                for obj in self._direct_edges("part_of", node, layers):
                    if obj not in seen:
                        seen.add(obj)
                        result.append(obj)
                        next_frontier.append(obj)
            frontier = next_frontier
        return result

    def inherited_traits(self, subject: str, relation: str,
                         layers: tuple[str, ...] | None = None
                         ) -> list[str]:
        """Valores positivos herdados de `relation` no sujeito."""
        layers = self._layers(layers)
        subject = self.resolve_concept(subject) or canonical_term(subject)
        pair = TRAIT_PAIRS.get(relation)
        if not pair:
            return []
        positive_rel, negative_rel = pair
        chain = self.ancestors_with_distance(subject, layers)
        if not chain:
            chain = [(subject, 0)]
        entries: dict[str, dict] = {}
        order: list[str] = []
        for node, distance in chain:
            for (s, obj) in self._edges_for(positive_rel, layers):
                if s != node:
                    continue
                if obj not in entries:
                    entries[obj] = {"pos": distance, "neg": None}
                    order.append(obj)
                elif entries[obj]["pos"] is None:
                    entries[obj]["pos"] = distance
            if negative_rel:
                for (s, obj) in self._edges_for(negative_rel, layers):
                    if s != node:
                        continue
                    if obj not in entries:
                        entries[obj] = {"pos": None, "neg": distance}
                        order.append(obj)
                    elif entries[obj]["neg"] is None:
                        entries[obj]["neg"] = distance
        result = []
        for obj in order:
            pos, neg = entries[obj]["pos"], entries[obj]["neg"]
            if pos is not None and (neg is None or pos < neg):
                result.append(obj)
            elif pos is not None and neg is not None and pos == neg:
                continue
        return result

    def inherited_negatives(self, subject: str, relation: str,
                            layers: tuple[str, ...] | None = None) -> list[str]:
        layers = self._layers(layers)
        subject = self.resolve_concept(subject) or canonical_term(subject)
        pair = TRAIT_PAIRS.get(relation)
        if not pair:
            return []
        positive_rel, negative_rel = pair
        if not negative_rel:
            return []
        chain = self.ancestors_with_distance(subject, layers)
        if not chain:
            chain = [(subject, 0)]
        entries: dict[str, dict] = {}
        order: list[str] = []
        for node, distance in chain:
            for (s, obj) in self._edges_for(negative_rel, layers):
                if s != node:
                    continue
                if obj not in entries:
                    entries[obj] = {"pos": None, "neg": distance}
                    order.append(obj)
                elif entries[obj]["neg"] is None:
                    entries[obj]["neg"] = distance
            for (s, obj) in self._edges_for(positive_rel, layers):
                if s != node:
                    continue
                if obj not in entries:
                    entries[obj] = {"pos": distance, "neg": None}
                    order.append(obj)
                elif entries[obj]["pos"] is None:
                    entries[obj]["pos"] = distance
        return [
            obj for obj in order
            if entries[obj]["neg"] is not None
            and (entries[obj]["pos"] is None
                 or entries[obj]["neg"] < entries[obj]["pos"])
        ]

    def all_objects(self, subject: str, relation: str,
                    layers: tuple[str, ...] | None = None) -> list[str]:
        layers = self._layers(layers)
        subject = self.resolve_concept(subject) or canonical_term(subject)
        if relation == "opposite_of":
            result = []
            for (s, o) in self._edges_for("opposite_of", layers):
                candidate = None
                if s == subject:
                    candidate = o
                elif o == subject:
                    candidate = s
                if candidate is not None and candidate not in result:
                    result.append(candidate)
            return result
        return self.inherited_traits(subject, relation, layers)

    def list_concepts(self, kind: str | None = None,
                      layers: tuple[str, ...] | None = None) -> list[str]:
        layers = self._layers(layers)
        result = []
        parent = self.resolve_concept(kind) if kind else None
        for key in self.concepts:
            if not self._concept_exists(key, layers):
                continue
            if parent is None:
                result.append(key)
            else:
                chain = self.ancestors(key, layers)
                if parent in chain:
                    result.append(key)
        return result

    def common(self, a: str, b: str) -> dict:
        a = self.resolve_concept(a) or canonical_term(a)
        b = self.resolve_concept(b) or canonical_term(b)
        chain_a = self.ancestors_with_distance(a)
        chain_b = self.ancestors_with_distance(b)
        ancestors_b = {node for node, _ in chain_b}
        shared_ancestors = [node for node, _ in chain_a
                            if node in ancestors_b and node != a and node != b]
        shared_has: list[str] = []
        set_b_has = set(self.inherited_traits(b, "has"))
        for item in self.inherited_traits(a, "has"):
            if item in set_b_has and item not in shared_has:
                shared_has.append(item)
        shared_can: list[str] = []
        set_b_can = set(self.inherited_traits(b, "can"))
        for item in self.inherited_traits(a, "can"):
            if item in set_b_can and item not in shared_can:
                shared_can.append(item)
        return {
            "ancestors": shared_ancestors,
            "has": shared_has,
            "can": shared_can,
        }

    def describe(self, concept: str) -> str | None:
        key = self.resolve_concept(concept)
        if not key or key not in self.concepts:
            return None
        explicit = self.concepts[key].get("definition")
        if explicit:
            return explicit
        name = self.display_name(key)
        kinds = self.direct_kinds(key)
        parts: list[str] = []
        if kinds:
            parts.append(f"{name} é um tipo de {self.display(kinds[0])}.")
        else:
            parts.append(f"{name} é um conceito.")
        has = self.inherited_traits(key, "has")
        if has:
            parts.append(f"Tem {format_list([self._object_display(x) for x in has[:6]])}.")
        produces = self.inherited_traits(key, "produces")
        if produces:
            parts.append(
                f"Produz {format_list([self._object_display(x) for x in produces[:3]])}."
            )
        lives = self.inherited_traits(key, "lives_in")
        if lives:
            parts.append(
                f"Vive em {format_list([self._object_display(x) for x in lives[:2]])}."
            )
        can = self.inherited_traits(key, "can")
        if can:
            parts.append(f"Pode {format_list([self._object_display(x) for x in can[:4]])}.")
        return " ".join(parts)

    # ------------------------------------------------------------------
    # Aprendizagem, verificação e correção
    # ------------------------------------------------------------------
    def _canonical_fact(self, subject: str, relation: str, obj: str
                        ) -> tuple[str, str, str]:
        resolved = self.resolve_concept(subject)
        if resolved:
            subject_key = resolved
        else:
            subject_key = canonical_term(subject)
            if subject_key and subject_key not in self.displays:
                self._register_display(subject_key, subject)
        if relation in {"is_a", "is_not_a", "part_of", "not_part_of",
                        "opposite_of"}:
            obj_key = self.resolve_concept(obj) or canonical_term(obj)
        else:
            obj_key = self._canonical_object(obj)
        return subject_key, relation, obj_key

    def check_fact(self, subject: str, relation: str, obj: str,
                   layers: tuple[str, ...] | None = None) -> str:
        subject, relation, obj = self._canonical_fact(subject, relation, obj)
        if not subject or not obj:
            return "unknown"
        if relation == "is_not_a":
            value = self.is_a(subject, obj, layers)
            if value is True:
                return "contradicts"
            if value is False:
                return "entails"
            return "unknown"
        value = self.trait_status(subject, relation, obj, layers)
        if value is True:
            return "entails"
        if value is False:
            return "contradicts"
        return "unknown"

    def learn_fact(self, subject: str, relation: str, obj: str,
                   corrected: bool = False, source: str = "usuario"
                   ) -> LearnResult:
        subject, relation, obj = self._canonical_fact(subject, relation, obj)
        if not subject or not obj:
            return LearnResult("contradiz", subject, relation, obj)
        if relation not in TRAIT_PAIRS:
            return LearnResult("contradiz", subject, relation, obj)
        # Garante que o sujeito (e objetos-conceito) existam na memória.
        if not self._concept_exists(subject, ("base", "extra")):
            self.add_concept(self.displays.get(subject, subject))
            subject = self.resolve_concept(subject) or subject
        if relation in {"is_a", "is_not_a", "part_of", "not_part_of",
                        "opposite_of"}:
            if relation in {"is_a", "is_not_a", "opposite_of"}:
                if not self._concept_exists(obj, ("base", "extra")):
                    self.add_concept(self.displays.get(obj, obj))
                    obj = self.resolve_concept(obj) or obj
        status = self.check_fact(subject, relation, obj)
        if status == "entails":
            return LearnResult("confirmado", subject, relation, obj)
        if status == "unknown":
            self._add_edge(relation, subject, obj, layer="extra")
            return LearnResult("novo", subject, relation, obj)
        # Contradiz algo conhecido.
        if not corrected:
            return LearnResult("contradiz", subject, relation, obj)
        # Correção do usuário: só pode sobrescrever conhecimento episódico;
        # a base de fundo permanece íntegra e é reportada como conflito.
        base_status = self.check_fact(subject, relation, obj, layers=("base",))
        if base_status == "contradicts":
            return LearnResult("contradiz_base", subject, relation, obj)
        if relation == "is_a":
            removed = self._remove_conflicting_episodic_kinds(subject, obj)
            post_status = self.check_fact(subject, relation, obj)
            if post_status == "contradicts":
                for old in removed:
                    self._add_edge("is_a", subject, old, layer="extra")
                return LearnResult("contradiz_base", subject, relation, obj)
        else:
            negative = NEGATIVE_OF.get(relation)
            if negative:
                self._remove_extra_edge(negative, subject, obj)
            if relation not in INHERITED_RELATIONS:
                self._remove_extra_edge(relation, subject, obj)
        self._add_edge(relation, subject, obj, layer="extra")
        return LearnResult("corrigido", subject, relation, obj)

    def _remove_conflicting_episodic_kinds(self, subject: str, new_kind: str
                                           ) -> list[str]:
        removed: list[str] = []
        for old in list(self._direct_edges("is_a", subject, ("extra",))):
            if old == new_kind:
                continue
            old_is_ancestor = self.is_a(old, new_kind) is True
            new_is_ancestor = self.is_a(new_kind, old) is True
            if old_is_ancestor or new_is_ancestor:
                continue
            if self._remove_extra_edge("is_a", subject, old):
                removed.append(old)
        return removed

    def retract_fact(self, subject: str, relation: str, obj: str) -> bool:
        subject, relation, obj = self._canonical_fact(subject, relation, obj)
        return self._remove_extra_edge(relation, subject, obj)

    def clone(self) -> "SemanticMemory":
        return copy.deepcopy(self)

    def stats(self) -> dict:
        relations = sum(len(edges) for edges in self.base_edges.values())
        relations += sum(len(edges) for edges in self.extra_edges.values())
        return {
            "conceitos": len(self.concepts),
            "relacoes": relations,
            "episodicos": sum(len(e) for e in self.extra_edges.values()),
        }


def build_seed_memory() -> SemanticMemory:
    return SemanticMemory(SEED_CONCEPTS)
