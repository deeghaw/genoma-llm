"""Memória de trabalho dialógica: nome, entidades, tópico e pronomes.

A memória de trabalho é reconstruível a partir do histórico
(`mensagens` no formato role/content usado pelo dashboard e pelos
diálogos do currículo). Isso permite que uma chamada isolada de chat
recupere o contexto sem guardar estado no servidor: basta reproduzir os
turnos do usuário sobre uma memória semântica.

Além de reconstruir, a classe oferece resolução determinística de
pronomes ("ele", "ela", "o mesmo"... -> última entidade saliente) e de
elipses ("E o gato?" depois de uma pergunta sobre outro sujeito).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .semantic_memory import SemanticMemory
from .semantic_parser import ParsedFact, parse_facts
from .semantic_text import cap_first, fold, raw_tokens

_NAME_PATTERN = re.compile(
    r"(?:meu nome\s+(?:e|é)|eu me chamo|me chamo|pode me chamar de|"
    r"me chama de|pode chamar de)\s+([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'\-]*)",
    flags=re.IGNORECASE,
)
_NAME_STOPWORDS = {
    "nao", "não", "um", "uma", "o", "a", "de", "do", "da", "que", "e",
}
PRONOUNS = (
    "o mesmo", "a mesma", "ele", "ela", "eles", "elas", "esse", "essa",
    "esses", "essas", "este", "esta", "estes", "estas", "aquele", "aquela",
    "aquilo", "isso", "isto",
)
_CORRECTION_MARKERS = re.compile(
    r"^(?:nao[, ]|nao\b|corrigindo|na verdade|eu quis dizer|"
    r"voce (?:errou|se enganou)|isso (?:esta|e) errado)",
    flags=re.IGNORECASE,
)


def extract_user_name(text: str) -> str | None:
    match = _NAME_PATTERN.search(text or "")
    if not match:
        return None
    name = match.group(1).strip("-'")
    if fold(name) in _NAME_STOPWORDS or len(name) < 2:
        return None
    return cap_first(name)


def is_correction_marker(text: str) -> bool:
    return bool(_CORRECTION_MARKERS.search(fold(text or "")))


@dataclass
class DiscourseState:
    user_name: str | None = None
    entities: list[str] = field(default_factory=list)
    last_topic: str | None = None
    premises: list[ParsedFact] = field(default_factory=list)
    user_questions: list[str] = field(default_factory=list)
    assistant_messages: list[str] = field(default_factory=list)
    last_user_message: str | None = None
    last_assistant_message: str | None = None
    last_question: str | None = None
    last_query_kind: str | None = None

    # ------------------------------------------------------------------
    # Atualização
    # ------------------------------------------------------------------
    def remember_entity(self, key: str | None, limit: int = 12) -> None:
        if not key:
            return
        if key in self.entities:
            self.entities.remove(key)
        self.entities.append(key)
        if len(self.entities) > limit:
            self.entities = self.entities[-limit:]

    def observe_user(self, text: str, memory: SemanticMemory,
                     learn: bool = True) -> list:
        """Registra um turno do usuário, aprendendo fatos afirmados.

        Retorna a lista de `LearnResult` dos fatos extraídos (vazia para
        perguntas ou frases sem fato reconhecido).
        """
        from .semantic_memory import LearnResult
        self.last_user_message = text
        name = extract_user_name(text)
        if name:
            self.user_name = name
        stripped = (text or "").strip()
        if stripped.endswith("?"):
            self.user_questions.append(stripped)
            self.last_question = stripped
        mentioned = memory.mentions(stripped)
        for key in mentioned:
            self.remember_entity(key)
        results: list[LearnResult] = []
        # Afirmações (inclusive correções) viram premissas episódicas.
        # parse_facts ignora frases interrogativas dentro do texto.
        corrected = is_correction_marker(stripped)
        facts = parse_facts(stripped, memory)
        for fact in facts:
            if learn:
                results.append(memory.learn_fact(
                    fact.subject_display, fact.relation, fact.object_display,
                    corrected=corrected,
                ))
            else:
                results.append(LearnResult(
                    "confirmado", fact.subject, fact.relation, fact.object,
                ))
            self.premises.append(fact)
            # O sujeito do fato fica como entidade mais saliente (para
            # pronomes como "ele" no turno seguinte).
            self.remember_entity(fact.subject)
        if facts and not stripped.endswith("?"):
            self.last_topic = facts[-1].subject
        elif mentioned:
            self.last_topic = mentioned[-1]
        return results

    def observe_assistant(self, text: str) -> None:
        self.last_assistant_message = text
        self.assistant_messages.append(text)

    # ------------------------------------------------------------------
    # Contexto e referências
    # ------------------------------------------------------------------
    @property
    def current_entity(self) -> str | None:
        return self.entities[-1] if self.entities else None

    def recent_entities(self, n: int = 4) -> list[str]:
        return self.entities[-n:]

    def has_pronoun(self, text: str) -> bool:
        folded = fold(text)
        for pronoun in PRONOUNS:
            if re.search(rf"\b{re.escape(pronoun)}\b", folded):
                return True
        return False

    def resolve_pronouns(self, text: str, memory: SemanticMemory,
                         entity_key: str | None = None) -> str:
        """Troca o primeiro pronome anafórico pela entidade saliente."""
        if entity_key is None:
            if not self.entities:
                return text
            entity_key = self.entities[-1]
        if not entity_key:
            return text
        display = memory.display(entity_key)
        if not display or display == entity_key and entity_key not in memory.concepts:
            display = entity_key
        tokens = raw_tokens(text)
        result_tokens: list[str] = []
        replaced = False
        i = 0
        folded_tokens = [fold(t) for t in tokens]
        while i < len(tokens):
            if not replaced:
                two = " ".join(folded_tokens[i:i + 2]) if i + 1 < len(tokens) else ""
                if two in {"o mesmo", "a mesma"}:
                    result_tokens.append(display)
                    i += 2
                    replaced = True
                    continue
                raw_lower = tokens[i].lower()
                # "está" (verbo) não é pronome "esta"; exige forma sem
                # acento idêntica à dobrada para tratar como demonstrativo.
                is_pronoun = (
                    folded_tokens[i] in {
                        "ele", "ela", "eles", "elas", "esse", "essa", "esses",
                        "essas", "este", "esta", "estes", "estas", "aquele",
                        "aquela", "aquilo", "isso", "isto",
                    }
                    and raw_lower == folded_tokens[i]
                )
                if is_pronoun:
                    result_tokens.append(display)
                    i += 1
                    replaced = True
                    continue
            result_tokens.append(tokens[i])
            i += 1
        return " ".join(result_tokens) if replaced else text

    def context_answer(self, memory: SemanticMemory) -> str:
        """Resposta a perguntas explícitas sobre o contexto da conversa."""
        if self.user_name:
            return f"Seu nome é {self.user_name}."
        return "Você ainda não me disse seu nome."

    def describe_topic(self, memory: SemanticMemory) -> str:
        if not self.entities:
            return "Ainda não temos um assunto em andamento."
        names = [memory.display_name(key) for key in self.entities[-3:]]
        if len(names) == 1:
            return f"Estávamos falando de {names[0]}."
        return "Estávamos falando de " + ", ".join(names[:-1]) + " e " + names[-1] + "."

    # ------------------------------------------------------------------
    # Reconstrução a partir do histórico
    # ------------------------------------------------------------------
    @classmethod
    def from_history(cls, memory: SemanticMemory, messages: list[dict] | None,
                     learn: bool = True) -> "DiscourseState":
        state = cls()
        for message in messages or ():
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if not isinstance(content, str):
                continue
            if role == "user":
                state.observe_user(content, memory, learn=learn)
            elif role == "assistant":
                state.observe_assistant(content)
        return state

    def snapshot(self) -> dict:
        return {
            "user_name": self.user_name,
            "entities": list(self.entities),
            "last_topic": self.last_topic,
            "premises": [
                {
                    "subject": f.subject,
                    "relation": f.relation,
                    "object": f.object,
                }
                for f in self.premises
            ],
            "last_question": self.last_question,
        }
