"""Agente semântico da Maria.

O agente acopla a memória semântica (grafo de conceitos), a memória de
trabalho dialógica e o classificador de intenções ao transformer
existente, sem mudar a arquitetura neural:

1. classifica a intenção do turno;
2. reconstrói/atualiza a memória de trabalho e aprende fatos afirmados
   (inclusive correções);
3. resolve pronomes e elipses usando o contexto;
4. consulta o grafo semântico para responder com justificativa e
   abstenção explícita quando não sabe;
5. só recorre ao LM (callback opcional) para intenções fora da camada
   semântica, como conhecimento geral e contas que não conseguiu
   interpretar.

Tudo é determinístico (exceto o callback opcional do LM), o que torna o
comportamento reproduzível e testável.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .discourse import DiscourseState, extract_user_name, is_correction_marker
from .intent import IntentClassifier, IntentResult, classify_intent
from .semantic_memory import (NEGATIVE_OF, TRAIT_PAIRS, LearnResult,
                              SemanticMemory, build_seed_memory)
from .semantic_parser import Query, parse_facts, parse_question
from .semantic_text import (canonical_term, cap_first, clean_spaces, fold,
                            format_list, split_sentences)

PRESENT = {
    "voar": "voa", "nadar": "nada", "correr": "corre", "latir": "late",
    "miar": "mia", "cantar": "canta", "pular": "pula", "rastejar": "rasteja",
    "amamentar": "amamenta", "respirar": "respira", "se mover": "se move",
    "se alimentar": "se alimenta", "transportar": "transporta",
    "flutuar": "flutua", "carregar": "carrega", "trabalhar": "trabalha",
    "picar": "pica", "cacar": "caça", "caçar": "caça", "martelar": "martela",
    "pregar": "prega", "serrar": "serra", "cortar": "corta",
    "informar": "informa", "ensinar": "ensina", "processar": "processa",
    "calcular": "calcula", "aprender": "aprende", "funcionar": "funciona",
    "fazer fotossintese": "faz fotossíntese",
    "fazer fotossíntese": "faz fotossíntese", "botar ovos": "bota ovos",
    "rugir": "ruge", "andar": "anda", "viver": "vive",
}

_FOLLOWUP_RE = re.compile(
    r"^(?:e|mas e|que tal|e sobre|e quanto a)\s+(?P<rest>.+?)\s*\??$",
    flags=re.IGNORECASE,
)

_FEMININE_EXCEPTIONS = {
    "ave", "árvore", "arvore", "flor", "nuvem", "luz", "semente",
    "sangue", "leite", "mel", "pó", "po", "nariz", "pele", "raiz",
    "voz", "paz", "cidade", "parede", "noite", "tarde", "fome", "sede",
}
_MASCULINE_ENDINGS = ("or", "ol", "il", "el", "im", "um", "om")

_WORD_NUMBERS = {
    "zero": 0, "um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3,
    "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9,
    "dez": 10, "onze": 11, "doze": 12, "treze": 13, "quatorze": 14,
    "catorze": 14, "quinze": 15, "dezesseis": 16, "dezessete": 17,
    "dezoito": 18, "dezenove": 19, "vinte": 20, "trinta": 30,
    "quarenta": 40, "cinquenta": 50, "sessenta": 60, "setenta": 70,
    "oitenta": 80, "noventa": 90, "cem": 100, "cento": 100,
    "duzentos": 200, "trezentos": 300, "quatrocentos": 400,
    "quinhentos": 500,
}

_DEFINITIONAL_INTENTS = {
    "pergunta_definicao", "pergunta_relacao", "pergunta_composicao",
    "pergunta_geral",
}

_SOCIAL_INTENTS = {
    "saudacao", "despedida", "agradecimento", "estado",
    "identidade", "capacidades", "aprendizagem",
}

# Pools de variantes para respostas sociais: a escolha é determinística
# (contador por intenção), então a conversa continua reproduzível sem
# repetir a mesma frase em todo turno.
_GREETING_PLAIN = [
    "Olá{suffix}! Eu sou a Maria. Em que posso ajudar?",
    "Oi{suffix}! Que bom te ver por aqui. Sou a Maria — em que posso ajudar?",
    "Olá{suffix}! Eu sou a Maria, sua assistente de conversação. Como posso ajudar?",
]
_GREETING_WELL = [
    "Olá{suffix}! Estou bem, obrigada por perguntar! Em que posso ajudar?",
    "Tudo bem, obrigada! E você{suffix}? Em que posso ajudar?",
    "Vou bem, obrigada! Como posso ajudar você hoje?",
]
_FEELING = [
    "Estou bem, obrigada por perguntar! Em que posso ajudar?",
    "Tudo bem por aqui, obrigada! E você, como está?",
    "Vou bem! Gosto de aprender coisas novas. Em que posso ajudar?",
]
_FAREWELL = [
    "Até logo{suffix}! Foi bom conversar com você.",
    "Tchau{suffix}! Até a próxima.",
    "Até mais! Foi um prazer conversar. Cuide-se bem.",
]
_THANKS = [
    "De nada! Fico feliz em ajudar.",
    "Por nada! Se precisar de mais alguma coisa, é só perguntar.",
    "De nada{suffix}! Foi um prazer ajudar.",
]
_IDENTITY = [
    "Eu sou a Maria, uma inteligência artificial com uma camada "
    "semântica e um pequeno transformer próprio em português. "
    "Posso conversar, explicar conceitos, relacionar ideias e "
    "aprender com você.",
    "Eu sou a Maria — uma IA com memória semântica e um pequeno "
    "transformer em português. Adoro conversar, explicar ideias e "
    "aprender com você.",
    "Chamo-me Maria. Guardo o que aprendo numa memória semântica e "
    "gero texto com um transformer próprio. Posso conversar e me "
    "ensinar coisas novas.",
]
_CAPABILITIES = [
    "Posso definir conceitos, responder relações e comparações, "
    "lembrar do contexto da conversa, aprender fatos novos, "
    "corrigir o que aprendi e fazer contas simples.",
    "Consigo explicar ideias, relacionar conceitos, guardar o que "
    "você me ensina e resolver problemas de matemática e lógica.",
    "Posso conversar, pesquisar no meu acervo local, aprender fatos "
    "novos com você e fazer contas. Também sei dizer quando não sei "
    "algo.",
]
_LEARNING = [
    "Aprendo de três formas: guardo fatos que você afirma numa "
    "memória semântica, busco trechos no meu acervo local de textos "
    "e continuo sendo treinada como transformer.",
    "Cada fato que você me diz vira uma relação na minha memória "
    "semântica; para conhecimento geral eu consulto o acervo local. "
    "Também aprendo com os exercícios de treino.",
    "Meu aprendizado é híbrido: memória semântica para o que "
    "conversamos, acervo de textos para consulta e treino contínuo "
    "do modelo neural.",
]


@dataclass
class AgentReply:
    text: str
    intent: str = "pergunta_geral"
    route: str = "semantico"
    confidence: float = 1.0
    evidence: list[str] = field(default_factory=list)
    used_fallback: bool = False
    corrected: bool = False
    memory_updated: list[str] = field(default_factory=list)
    query_kind: str | None = None

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "intent": self.intent,
            "route": self.route,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
            "used_fallback": self.used_fallback,
            "corrected": self.corrected,
            "memory_updated": list(self.memory_updated),
            "query_kind": self.query_kind,
        }


# ----------------------------------------------------------------------
# Formatação em português
# ----------------------------------------------------------------------
def _norm_key(display: str) -> str:
    return fold(display or "").strip()


def _is_feminine(display: str) -> bool:
    lowered = _norm_key(display)
    if not lowered:
        return False
    first = lowered.split()[0]
    if first in _FEMININE_EXCEPTIONS:
        return True
    if first.endswith(("ção", "são", "ade", "ice", "agem", "ura")):
        return True
    if first.endswith(_MASCULINE_ENDINGS):
        return False
    return first.endswith("a")


def _article_def(display: str) -> str:
    return "a" if _is_feminine(display) else "o"


def _article_indef(display: str) -> str:
    return "uma" if _is_feminine(display) else "um"


def _with_article(display: str) -> str:
    return f"{_article_def(display)} {display}"


def _pluralize(display: str) -> str:
    words = display.split()
    if not words:
        return display
    word = words[-1]
    lowered = fold(word)
    irregular = {
        "reptil": "repteis", "animal": "animais", "leao": "leoes",
        "pinguim": "pinguins", "homem": "homens", "mao": "maos",
        "flor": "flores", "arvore": "arvores", "ave": "aves",
    }
    if lowered in irregular:
        plural = irregular[lowered]
        if word[:1].isupper():
            plural = cap_first(plural)
        prefix = " ".join(words[:-1])
        return (prefix + " " if prefix else "") + plural
    if lowered.endswith(("ao",)):
        plural = word[:-2] + ("ões" if "ã" in word else "oes")
    elif lowered.endswith(("l",)):
        plural = word[:-1] + "is"
    elif lowered.endswith("m"):
        plural = word[:-1] + "ns"
    elif lowered.endswith(("r", "z")):
        plural = word + "es"
    elif lowered.endswith("s"):
        plural = word
    elif lowered and lowered[-1] in "aeiouáéíóúâêôãõ":
        plural = word + "s"
    else:
        plural = word + "es"
    prefix = " ".join(words[:-1])
    return (prefix + " " if prefix else "") + plural


class SemanticAgent:
    def __init__(self, memory: SemanticMemory | None = None,
                 fallback_lm: Callable[[str], str] | None = None,
                 classifier: IntentClassifier | None = None,
                 use_fallback: bool = True) -> None:
        base_memory = memory or build_seed_memory()
        self._base_memory = base_memory.clone()
        self.memory = base_memory
        self.state = DiscourseState()
        self.history: list[dict] = []
        self.fallback_lm = fallback_lm
        self.use_fallback = use_fallback
        self.classifier = classifier or _DEFAULT_CLASSIFIER
        self.last_query: Query | None = None
        self.last_semantic_question: str | None = None
        self._variant_counts: dict[str, int] = {}
        self._qa_cache: dict[str, str] = {}
        self._pending_question: str | None = None
        self._pending_repeat = False

    # ------------------------------------------------------------------
    # Preparação de estado / histórico
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.memory = self._base_memory.clone()
        self.state = DiscourseState()
        self.history = []
        self.last_query = None
        self.last_semantic_question = None
        self._variant_counts = {}
        self._qa_cache = {}
        self._pending_question = None
        self._pending_repeat = False

    def _replay_history(self, history: list[dict], current_text: str) -> None:
        messages = [
            m for m in (history or [])
            if isinstance(m, dict)
            and m.get("role") in {"user", "assistant"}
            and isinstance(m.get("content"), str)
        ]
        if (messages and messages[-1].get("role") == "user"
                and messages[-1]["content"].strip() == current_text.strip()):
            replay = messages[:-1]
        else:
            replay = messages
        self.memory = self._base_memory.clone()
        self.state = DiscourseState()
        self.history = list(replay)
        for message in replay:
            if message["role"] == "user":
                self.state.observe_user(message["content"], self.memory)
            else:
                self.state.observe_assistant(message["content"])
        self.last_query = None
        self.last_semantic_question = None
        if self.state.last_question:
            resolved = self.state.resolve_pronouns(
                self.state.last_question, self.memory)
            self.last_query = parse_question(resolved, self.memory)
        if self.last_query is not None:
            self.last_semantic_question = self.state.last_question
        else:
            for question in reversed(self.state.user_questions):
                if parse_question(question, self.memory) is not None:
                    self.last_semantic_question = question
                    break

    # ------------------------------------------------------------------
    # Ponto de entrada
    # ------------------------------------------------------------------
    def chat(self, text: str, history: list[dict] | None = None,
             use_fallback: bool | None = None) -> AgentReply:
        text = (text or "").strip()
        if history is not None:
            self._replay_history(history, text)
        prev = {
            "last_question": self.state.last_question,
            "last_user": self.state.last_user_message,
            "last_assistant": self.state.last_assistant_message,
            "last_topic": self.state.last_topic,
            "entities": list(self.state.entities),
            "current_entity": self.state.current_entity,
        }
        if not text:
            return self._finish(
                text, AgentReply("Por favor, escreva algo para eu responder.",
                                 route="social", confidence=0.3))

        sentences = split_sentences(text)
        question_sentences = [s for s in sentences if s.strip().endswith("?")]
        question_part = question_sentences[-1].strip() if question_sentences else None
        if question_part:
            self._pending_question = clean_spaces(
                re.sub(r"[^a-z0-9\s]+", " ", fold(question_part)))
            self._pending_repeat = (
                self._pending_question in self._qa_cache)
        else:
            self._pending_question = None
            self._pending_repeat = False
        premise_sentences = [
            s for s in sentences if not s.strip().endswith("?")
        ]
        premise_text = " ".join(premise_sentences)
        premise_facts = parse_facts(premise_text, self.memory) if premise_text else []

        # Referência para pronomes no turno atual: sujeito de premissa
        # recém-afirmada ou entidade mais saliente do histórico.
        ref_entity = prev["current_entity"]
        if premise_facts:
            ref_entity = premise_facts[-1].subject
        current_name = extract_user_name(text)

        # Aprende/observa o turno (fatos de frases afirmativas).
        learn_results: list[LearnResult] = self.state.observe_user(
            text, self.memory)
        memory_updates = [
            f"{r.relation}({r.subject},{r.object})={r.status}"
            for r in learn_results
        ]

        intent_source = question_part or text
        if not question_part and is_correction_marker(text):
            intent_source = text
        intent_res = self.classifier.classify(intent_source)

        resolved_question = (
            self.state.resolve_pronouns(question_part, self.memory, ref_entity)
            if question_part else None
        )

        # Rota 1: tarefa matemática explícita.
        if intent_res.intent == "tarefa_matematica" and not learn_results:
            reply = self._route_math(text, intent_res, use_fallback)
            return self._finish(text, self._attach_intent(reply, intent_res),
                                memory_updates)

        # Rota 2: consulta semântica reconhecida pelo parser.
        query_text = resolved_question or text
        is_question_like = (
            question_part is not None
            or intent_res.intent in _DEFINITIONAL_INTENTS
            or intent_res.intent in {"pedido", "tarefa_matematica", "desafio"}
        )
        query = parse_question(query_text, self.memory) if is_question_like else None

        if query is not None:
            reply = self._answer_query(query, query_text)
            reply = self._attach_intent(reply, intent_res)
            self.last_query = query
            self.last_semantic_question = question_part or text
            return self._finish(text, reply, memory_updates)

        # Rota 3: contexto explícito.
        if intent_res.intent == "pergunta_contexto":
            reply = self._answer_context(text, prev)
            reply.query_kind = "contexto"
            reply = self._attach_intent(reply, intent_res)
            return self._finish(text, reply, memory_updates)

        # Rota 4: elipse/continuação ("E o gato?", "E ele?").
        followup = self._maybe_followup(
            query_text, premise_facts, ref_entity, prev, intent_res)
        if followup is not None:
            return self._finish(text, followup, memory_updates)

        # Rota 5: afirmação / correção / nome.
        if intent_res.intent in {"afirmacao", "correcao"} or (
                learn_results and question_part is None):
            if (current_name and question_part is None and not learn_results
                    and intent_res.intent == "afirmacao"):
                reply = AgentReply(
                    f"Prazer, {current_name}! Vou lembrar do seu nome.",
                    route="contexto", confidence=0.95,
                )
                reply = self._attach_intent(reply, intent_res)
                return self._finish(text, reply, memory_updates)
            reply = self._answer_learn(
                learn_results, text, prev, corrected=intent_res.intent == "correcao")
            reply = self._attach_intent(reply, intent_res)
            return self._finish(text, reply, memory_updates)

        # Rota 6: autocorreção / desafio.
        if intent_res.intent == "pedido_autocorrecao":
            reply = self._answer_autocorrect(text, prev)
            reply = self._attach_intent(reply, intent_res)
            return self._finish(text, reply, memory_updates)

        if intent_res.intent == "desafio":
            reply = self._answer_challenge(text, prev)
            reply = self._attach_intent(reply, intent_res)
            return self._finish(text, reply, memory_updates)

        # Rota 7: pedidos e listas.
        if intent_res.intent == "pedido":
            reply = self._answer_request(text, intent_res, use_fallback)
            return self._finish(text, self._attach_intent(reply, intent_res),
                                memory_updates)

        # Rota 8: conversa social.
        if intent_res.intent in _SOCIAL_INTENTS:
            reply = self._answer_social(text, intent_res)
            return self._finish(text, self._attach_intent(reply, intent_res),
                                memory_updates)

        # Rota 9: definição sem parser (ex.: "O que é?" apontando para o tópico).
        if intent_res.intent == "pergunta_definicao" or intent_res.intent == "pergunta_relacao":
            if self.last_query is not None and prev["last_topic"]:
                reply = self._describe_entity(prev["last_topic"])
                reply = self._attach_intent(reply, intent_res)
                return self._finish(text, reply, memory_updates)
            if intent_res.intent == "pergunta_relacao":
                # Pergunta de relação sem parser (paráfrase): tenta
                # transformar em consulta sobre o tópico saliente.
                reply = self._fallback_or_abstain(text, intent_res, use_fallback)
                return self._finish(text, self._attach_intent(reply, intent_res),
                                    memory_updates)

        # Rota 10: pedido de definição/conhecimento geral -> LM ou abstenção.
        reply = self._fallback_or_abstain(text, intent_res, use_fallback)
        return self._finish(text, self._attach_intent(reply, intent_res),
                            memory_updates)

    def _finish(self, text: str, reply: AgentReply,
                memory_updates: list[str] | None = None) -> AgentReply:
        if memory_updates:
            reply.memory_updated = list(memory_updates)
        if self._pending_question:
            previous = self._qa_cache.get(self._pending_question)
            if previous is not None and previous == reply.text:
                reply.text = "Como eu disse antes: " + reply.text
            else:
                self._qa_cache[self._pending_question] = reply.text
            self._pending_question = None
            self._pending_repeat = False
        self.state.observe_assistant(reply.text)
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": reply.text})
        self.history = self.history[-16:]
        return reply

    @staticmethod
    def _attach_intent(reply: AgentReply, intent_res: IntentResult) -> AgentReply:
        reply.intent = intent_res.intent
        if reply.confidence >= 0.99 and intent_res.confidence < 0.7:
            reply.confidence = round(max(0.6, intent_res.confidence), 3)
        return reply

    # ------------------------------------------------------------------
    # Roteamento auxiliar
    # ------------------------------------------------------------------
    def _fallback_or_abstain(self, text: str, intent_res: IntentResult,
                             use_fallback: bool | None
                             ) -> AgentReply:
        want_fallback = self.use_fallback if use_fallback is None else use_fallback
        if want_fallback and self.fallback_lm is not None:
            reply = self._call_fallback(text, intent_res)
            if reply is not None:
                return reply
        return AgentReply(
            "Não sei responder isso com o que aprendi até agora.",
            route="abstencao", confidence=0.75,
            evidence=["fora do escopo da memória semântica"],
        )

    def _build_prompt(self, text: str) -> str:
        turns = self.history[-7:] + [{"role": "user", "content": text}]
        parts = []
        for message in turns:
            speaker = "Usuário" if message["role"] == "user" else "Maria"
            parts.append(f"{speaker}: {message['content'].strip()}\n")
        return "".join(parts) + "Maria:"

    def _call_fallback(self, text: str, intent_res: IntentResult
                       ) -> AgentReply | None:
        prompt = self._build_prompt(text)
        raw = self.fallback_lm(prompt)
        if not isinstance(raw, str):
            return None
        output = raw
        for marker in ("\nUsuário:", "\nMaria:"):
            if marker in output:
                output = output.split(marker)[0]
        output = output.strip()
        if not output:
            return None
        return AgentReply(
            output, route="fallback_lm", confidence=0.5, used_fallback=True,
            evidence=["gerado pelo transformer (fallback LM)"],
        )

    # ------------------------------------------------------------------
    # Matemática determinística
    # ------------------------------------------------------------------
    def _normalize_math_text(self, text: str) -> str:
        normalized = fold(text)
        # dezenas compostas: "vinte e dois" -> 22
        for tens_word, tens_value in list(_WORD_NUMBERS.items()):
            if tens_value < 20 or tens_value >= 100:
                continue
            for unit_word, unit_value in _WORD_NUMBERS.items():
                if unit_value >= 10:
                    continue
                pattern = rf"\b{re.escape(tens_word)}\s+e\s+{re.escape(unit_word)}\b"
                normalized = re.sub(
                    pattern, str(tens_value + unit_value), normalized)

        def replace_word(match: re.Match) -> str:
            word = match.group(0)
            return str(_WORD_NUMBERS[word])

        if _WORD_NUMBERS:
            pattern = r"\b(?:" + "|".join(
                sorted((re.escape(w) for w in _WORD_NUMBERS),
                       key=len, reverse=True)
            ) + r")\b"
            normalized = re.sub(pattern, replace_word, normalized)
        return normalized

    @staticmethod
    def _format_number(value: float) -> str:
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:.4f}".rstrip("0").rstrip(".").replace(".", ",")

    def _answer_math(self, text: str) -> tuple[str, list[str]] | None:
        normalized = self._normalize_math_text(text)
        if re.search(r"\b(dividido|divida|divisao|dividir)\b", normalized):
            op_symbol = "÷"
        elif re.search(r"\b(vezes|multiplicado|multiplicacao|multiplicar)\b",
                       normalized):
            op_symbol = "×"
        elif re.search(r"\b(menos|subtraia|subtracao|diferenca|subtrair)\b",
                       normalized):
            op_symbol = "−"
        elif re.search(r"\b(mais|some|soma|somado|adicao|adicionar)\b",
                       normalized):
            op_symbol = "+"
        else:
            return None
        numbers = re.findall(r"\d+(?:[.,]\d+)?", normalized)
        if len(numbers) < 2:
            return None
        try:
            a = float(numbers[0].replace(",", "."))
            b = float(numbers[1].replace(",", "."))
        except ValueError:
            return None
        if op_symbol == "+":
            result = a + b
        elif op_symbol == "−":
            result = a - b
        elif op_symbol == "×":
            result = a * b
        else:
            if b == 0:
                return ("Não é possível dividir por zero.",
                        ["divisão por zero detectada"])
            result = a / b
        answer = (
            f"{self._format_number(a)} {op_symbol} "
            f"{self._format_number(b)} = {self._format_number(result)}."
        )
        return answer, [f"conta determinística: {answer}"]

    def _route_math(self, text: str, intent_res: IntentResult,
                    use_fallback: bool | None) -> AgentReply:
        computed = self._answer_math(text)
        if computed is not None:
            answer, evidence = computed
            return AgentReply(answer, route="matematica", confidence=0.99,
                              evidence=evidence)
        return self._fallback_or_abstain(text, intent_res, use_fallback)

    # ------------------------------------------------------------------
    # Contexto e elipses
    # ------------------------------------------------------------------
    def _answer_context(self, text: str, prev: dict) -> AgentReply:
        folded = fold(text)
        if "nome" in folded or "me chamo" in folded:
            if self.state.user_name:
                return AgentReply(
                    f"Seu nome é {self.state.user_name}.",
                    route="contexto", confidence=0.98,
                    evidence=["nome extraído da conversa"],
                )
            return AgentReply(
                "Você ainda não me disse seu nome.",
                route="contexto", confidence=0.9,
            )
        if ("perguntei" in folded or "ultima pergunta" in folded
                or "qual foi minha pergunta" in folded):
            if prev.get("last_question"):
                return AgentReply(
                    f"Sua última pergunta foi: {prev['last_question']}",
                    route="contexto", confidence=0.95,
                )
            return AgentReply(
                "Você ainda não tinha feito uma pergunta antes desta.",
                route="contexto", confidence=0.9,
            )
        if ("acabei de falar" in folded or "acabei de dizer" in folded
                or ("o que eu" in folded and ("falei" in folded or "disse" in folded))):
            if prev.get("last_user"):
                return AgentReply(
                    f"Você disse: {prev['last_user']}",
                    route="contexto", confidence=0.95,
                )
            return AgentReply(
                "Você ainda não tinha dito nada antes desta mensagem.",
                route="contexto", confidence=0.9,
            )
        if ("falando" in folded or "conversamos" in folded
                or "assunto" in folded or "sobre o que" in folded):
            topic = prev.get("last_topic")
            if not topic and prev.get("entities"):
                topic = prev["entities"][-1]
            if topic:
                display = self.memory.display(topic)
                return AgentReply(
                    f"Estávamos falando de {display}.",
                    route="contexto", confidence=0.95,
                    evidence=[f"tópico saliente: {display}"],
                )
            return AgentReply(
                "Ainda não estávamos falando de nenhum assunto específico.",
                route="contexto", confidence=0.9,
            )
        return AgentReply(
            self.state.context_answer(self.memory),
            route="contexto", confidence=0.85,
        )

    def _describe_entity(self, key: str) -> AgentReply:
        resolved = self.memory.resolve_concept(key) or canonical_term(key)
        description = self.memory.describe(resolved)
        if description:
            return AgentReply(description, route="semantico", confidence=0.97,
                              evidence=[f"definição/descrição de {resolved}"])
        return AgentReply(
            f"Ainda não sei o que é {self.memory.display(resolved)}.",
            route="abstencao", confidence=0.8,
        )

    def _maybe_followup(self, query_text: str, premise_facts: list,
                        ref_entity: str | None, prev: dict,
                        intent_res: IntentResult) -> AgentReply | None:
        if premise_facts:
            return None
        folded = fold(query_text).strip()
        match = _FOLLOWUP_RE.match(folded)
        new_entity = None
        if match:
            rest = match.group("rest").strip()
            mentions = self.memory.mentions(rest)
            if mentions:
                new_entity = mentions[-1]
            else:
                cleaned = canonical_term(rest)
                if cleaned in self.memory.concepts:
                    new_entity = cleaned
                elif ref_entity and cleaned in {"ele", "ela", "isso"}:
                    new_entity = ref_entity
        else:
            # Pergunta curta só com um conceito ("O gato?") logo após uma pergunta.
            if (query_text.strip().endswith("?")
                    and intent_res.intent in {"pergunta_geral", "pergunta_relacao"}
                    and len(folded.split()) <= 5):
                mentions = self.memory.mentions(query_text)
                if len(mentions) == 1 and self._looks_like_bare_entity(
                        query_text, mentions[0]):
                    new_entity = mentions[0]
        if not new_entity:
            return None
        # Se a frase tinha pronome, resolveu para nova entidade; atualiza.
        if new_entity not in self.memory.concepts:
            return AgentReply(
                f"Ainda não sei nada sobre {self.memory.display(new_entity)}.",
                route="abstencao", confidence=0.8,
                query_kind="continuacao",
            )
        last = self.last_query
        if last is not None:
            data = dict(last.data)
            if "subject" in data:
                data["subject"] = new_entity
                if last.kind == "subject_that":
                    data["kind"] = last.data.get("kind", new_entity)
                new_query = Query(last.kind, data)
                reply = self._answer_query(new_query, query_text)
                reply.query_kind = "continuacao"
                self.last_query = new_query
                return reply
            if "candidates" in data:
                data["candidates"] = [new_entity] * len(data["candidates"])
                reply = self._answer_query(Query(last.kind, data), query_text)
                reply.query_kind = "continuacao"
                return reply
        # Sem pergunta anterior compatível: descreve a entidade.
        reply = self._describe_entity(new_entity)
        reply.query_kind = "continuacao"
        self.state.remember_entity(new_entity)
        return reply

    def _looks_like_bare_entity(self, text: str, entity_key: str) -> bool:
        folded = fold(text)
        cleaned = re.sub(r"[?!.,]", " ", folded)
        tokens = [t for t in cleaned.split() if t]
        if not tokens:
            return False
        allowed = set(self.memory.display(entity_key).split())
        allowed |= {entity_key}
        allowed |= {"o", "a", "os", "as", "um", "uma", "e"}
        return all(token in allowed for token in tokens)

    # ------------------------------------------------------------------
    # Aprendizagem, correção e desafio
    # ------------------------------------------------------------------
    def _belief_phrase(self, subject: str, relation: str, obj: str) -> str:
        subject_display = self.memory.display(
            self.memory.resolve_concept(subject) or canonical_term(subject))
        if relation in {"is_a", "is_not_a"}:
            value = self.memory.trait_status(subject, "is_a", obj)
            if value is True:
                return self._affirm_phrase(subject, "is_a", obj)
            kinds = self.memory.direct_kinds(subject)
            if not kinds:
                chain = self.memory.ancestors(subject)
                if len(chain) >= 2:
                    kinds = [chain[1]]
            if kinds:
                return self._affirm_phrase(subject, "is_a", kinds[0])
            return self._affirm_phrase(subject, "is_a", obj, negated=True)
        pair = TRAIT_PAIRS.get(relation)
        if pair:
            positive, negative = pair
            if relation == positive:
                value = self.memory.trait_status(subject, positive, obj)
                return self._affirm_phrase(
                    subject, positive, obj, negated=(value is not True))
            value = self.memory.trait_status(subject, positive, obj)
            if value is True:
                return self._affirm_phrase(subject, positive, obj)
            return self._affirm_phrase(subject, positive, obj, negated=True)
        return f"{subject_display} {relation} {obj}"

    def _answer_learn(self, results: list[LearnResult], text: str,
                      prev: dict, corrected: bool = False) -> AgentReply:
        if not results:
            name = extract_user_name(text)
            if name and not self.state.last_question == text:
                if not fold(text).endswith("?"):
                    return AgentReply(
                        f"Prazer, {name}! Vou lembrar do seu nome.",
                        route="contexto", confidence=0.95,
                    )
            if corrected or is_correction_marker(text):
                rechecked = self._reevaluate_previous(prev)
                if rechecked is not None:
                    return AgentReply(
                        f"Desculpe. Revisei minha resposta: {rechecked.text}",
                        route="autocorrecao", confidence=0.9,
                        evidence=rechecked.evidence,
                        query_kind="revisao",
                    )
                return AgentReply(
                    "Não entendi qual fato devo corrigir. Pode dizer, por "
                    "exemplo, “na verdade o zorbo é uma ave”?",
                    route="abstencao", confidence=0.6,
                )
            return AgentReply(
                "Entendi, mas não reconheci nenhum fato concreto para "
                "registrar nessa frase.",
                route="abstencao", confidence=0.6,
            )
        sentences: list[str] = []
        any_corrected = False
        evidence: list[str] = []
        for result in results:
            subject_display = self.memory.display(result.subject)
            object_display = self.memory.display(result.object)
            if result.status == "novo":
                phrase = self._affirm_phrase(
                    result.subject, result.relation, result.object)
                sentences.append(f"Aprendi que {phrase}.")
                evidence.append(
                    f"fato episódico: {result.subject} {result.relation} "
                    f"{result.object}")
            elif result.status == "confirmado":
                if result.relation in {"is_not_a"} or result.relation in {
                        "does_not_have", "cannot", "does_not_live_in",
                        "does_not_eat", "does_not_produce", "not_part_of",
                }:
                    phrase = self._affirm_phrase(
                        result.subject, result.relation, result.object)
                else:
                    phrase = self._affirm_phrase(
                        result.subject, result.relation, result.object)
                sentences.append(f"Confirmo: {phrase}.")
                evidence.append(
                    f"fato já conhecido: {result.subject} {result.relation} "
                    f"{result.object}")
            elif result.status == "corrigido":
                any_corrected = True
                phrase = self._affirm_phrase(
                    result.subject, result.relation, result.object)
                sentences.append(f"Entendi a correção. Agora {phrase}.")
                evidence.append(
                    f"correção episódica: {result.subject} {result.relation} "
                    f"{result.object}")
            elif result.status == "contradiz":
                belief = self._belief_phrase(
                    result.subject, result.relation, result.object)
                sentences.append(
                    f"Isso contradiz o que eu sei: {belief}.")
                evidence.append(f"contradição com crença: {belief}")
            elif result.status == "contradiz_base":
                belief = self._belief_phrase(
                    result.subject, result.relation, result.object)
                sentences.append(
                    f"Não posso alterar esse fato da minha base de "
                    f"conhecimento: {belief}.")
                evidence.append(f"conflito com base: {belief}")
        if not sentences:
            sentences.append(
                "Não reconheci um fato concreto para registrar nessa frase.")
        return AgentReply(
            " ".join(sentences), route="aprendizagem", confidence=0.96,
            evidence=evidence, corrected=any_corrected,
        )

    def _reevaluate_previous(self, prev: dict) -> AgentReply | None:
        candidates = [prev.get("last_question"), self.last_semantic_question]
        for last_question in candidates:
            if not last_question:
                continue
            resolved = self.state.resolve_pronouns(
                last_question, self.memory, prev.get("current_entity"))
            query = parse_question(resolved, self.memory)
            if query is None:
                continue
            reply = self._answer_query(query, resolved)
            self.last_query = query
            self.last_semantic_question = last_question
            return reply
        return None

    def _answer_autocorrect(self, text: str, prev: dict) -> AgentReply:
        folded = fold(text)
        if "repita" in folded or "repetir" in folded:
            if prev.get("last_assistant"):
                return AgentReply(
                    f"Repetindo: {prev['last_assistant']}",
                    route="autocorrecao", confidence=0.9,
                    query_kind="repeticao",
                )
            return AgentReply(
                "Ainda não tenho uma resposta anterior para repetir.",
                route="autocorrecao", confidence=0.8,
            )
        rechecked = self._reevaluate_previous(prev)
        if rechecked is None:
            return AgentReply(
                "Não consegui verificar uma resposta anterior com a minha "
                "memória semântica.",
                route="autocorrecao", confidence=0.6,
            )
        return AgentReply(
            f"Revisando minha resposta anterior: {rechecked.text}",
            route="autocorrecao", confidence=0.92,
            evidence=rechecked.evidence, query_kind="revisao",
        )

    def _answer_challenge(self, text: str, prev: dict) -> AgentReply:
        rechecked = self._reevaluate_previous(prev)
        if rechecked is not None:
            if rechecked.route == "abstencao":
                return AgentReply(
                    f"Minha resposta anterior foi uma abstenção: "
                    f"{rechecked.text}",
                    route="desafio", confidence=0.85,
                    evidence=rechecked.evidence, query_kind="desafio",
                )
            return AgentReply(
                f"Tenho certeza. {rechecked.text}",
                route="desafio", confidence=0.95,
                evidence=rechecked.evidence, query_kind="desafio",
            )
        if prev.get("last_assistant"):
            return AgentReply(
                "Minha resposta anterior não veio de um fato que eu possa "
                "verificar na memória semântica. Se eu errei, me diga o "
                "fato correto que eu corrijo.",
                route="desafio", confidence=0.7, query_kind="desafio",
            )
        return AgentReply(
            "Não fiz nenhuma afirmação anterior para confirmar.",
            route="desafio", confidence=0.8, query_kind="desafio",
        )

    # ------------------------------------------------------------------
    # Pedidos / listas
    # ------------------------------------------------------------------
    def _answer_request(self, text: str, intent_res: IntentResult,
                        use_fallback: bool | None) -> AgentReply:
        folded = fold(text)
        mentions = self.memory.mentions(text)
        kind = None
        if mentions:
            kind = mentions[-1]
        elif re.search(r"\b(?:quais|liste|mostre|exemplos?)\b", folded):
            # "quais são os mamíferos?" -> mentions já cobre; se não, tenta
            # o último conceito citado no texto.
            kind = None
        if kind:
            children = [
                child for child in self.memory.list_concepts(kind)
                if child != kind
            ]
            # prefere descendentes diretos quando houver pelo menos dois
            direct = [
                child for child in children
                if kind in self.memory.direct_kinds(child)
            ]
            chosen = direct if len(direct) >= 2 else children
            if chosen:
                names = [self.memory.display(child) for child in chosen[:8]]
                label = self.memory.display(kind)
                return AgentReply(
                    f"Exemplos de {label}: {format_list(names)}.",
                    route="semantico", confidence=0.95,
                    evidence=[f"descendentes de {kind}"],
                    query_kind="listar",
                )
            return AgentReply(
                f"Não tenho exemplos de {self.memory.display(kind)} "
                f"na minha memória.",
                route="abstencao", confidence=0.8, query_kind="listar",
            )
        # "me diga uma curiosidade" ou pedido fora da memória.
        return self._fallback_or_abstain(text, intent_res, use_fallback)

    # ------------------------------------------------------------------
    # Conversa social
    # ------------------------------------------------------------------
    def _pick_variant(self, key: str, pool: list[str]) -> str:
        index = self._variant_counts.get(key, 0) % len(pool)
        self._variant_counts[key] = self._variant_counts.get(key, 0) + 1
        return pool[index]

    def _answer_social(self, text: str, intent_res: IntentResult) -> AgentReply:
        folded = fold(text)
        name = self.state.user_name
        suffix = f", {name}" if name else ""
        intent = intent_res.intent
        if intent == "saudacao":
            if "tudo bem" in folded or "como" in folded:
                return AgentReply(
                    self._pick_variant("saudacao_bem", _GREETING_WELL)
                    .format(suffix=suffix),
                    route="social", confidence=0.97,
                )
            pool = list(_GREETING_PLAIN)
            topic = self.state.last_topic
            if topic and self.state.entities:
                pool.append(
                    "Olá{suffix}! Que bom continuar nossa conversa sobre "
                    f"{self.memory.display(topic)}.")
            return AgentReply(
                self._pick_variant("saudacao", pool).format(suffix=suffix),
                route="social", confidence=0.97,
            )
        if intent == "estado":
            return AgentReply(
                self._pick_variant("estado", _FEELING),
                route="social", confidence=0.95,
            )
        if intent == "despedida":
            return AgentReply(
                self._pick_variant("despedida", _FAREWELL)
                .format(suffix=suffix),
                route="social", confidence=0.97,
            )
        if intent == "agradecimento":
            return AgentReply(
                self._pick_variant("agradecimento", _THANKS)
                .format(suffix=suffix),
                route="social", confidence=0.97,
            )
        if intent == "identidade":
            return AgentReply(
                self._pick_variant("identidade", _IDENTITY),
                route="social", confidence=0.97,
            )
        if intent == "capacidades":
            return AgentReply(
                self._pick_variant("capacidades", _CAPABILITIES),
                route="social", confidence=0.97,
            )
        if intent == "aprendizagem":
            return AgentReply(
                self._pick_variant("aprendizagem", _LEARNING),
                route="social", confidence=0.97,
            )
        return AgentReply(
            "Em que posso ajudar?",
            route="social", confidence=0.8,
        )

    # ------------------------------------------------------------------
    # Respostas semânticas
    # ------------------------------------------------------------------
    def _affirm_phrase(self, subject: str, relation: str, obj: str,
                       negated: bool = False) -> str:
        subject_display = self.memory.display(subject)
        obj_display = self.memory.display(obj)
        if relation in {"is_a", "is_not_a"}:
            if relation == "is_not_a":
                negated = not negated
            phrase = (
                f"{subject_display} {'não é' if negated else 'é'} "
                f"{_article_indef(obj_display)} {obj_display}"
            )
            return phrase
        if relation == "has":
            phrase = f"{subject_display} {'não tem' if negated else 'tem'} {obj_display}"
            return phrase
        if relation == "does_not_have":
            phrase = f"{subject_display} {'tem' if negated else 'não tem'} {obj_display}"
            return phrase
        if relation in {"can", "cannot"}:
            if relation == "cannot":
                negated = not negated
            present = PRESENT.get(obj_display) or PRESENT.get(fold(obj_display))
            if present:
                phrase = f"{subject_display} {'não ' if negated else ''}{present}"
            else:
                phrase = (
                    f"{subject_display} {'não pode' if negated else 'pode'} "
                    f"{obj_display}"
                )
            return phrase
        if relation in {"lives_in", "does_not_live_in"}:
            if relation == "does_not_live_in":
                negated = not negated
            phrase = (
                f"{subject_display} {'não vive' if negated else 'vive'} em "
                f"{obj_display}"
            )
            return phrase
        if relation in {"eats", "does_not_eat"}:
            if relation == "does_not_eat":
                negated = not negated
            phrase = f"{subject_display} {'não come' if negated else 'come'} {obj_display}"
            return phrase
        if relation in {"produces", "does_not_produce"}:
            if relation == "does_not_produce":
                negated = not negated
            phrase = (
                f"{subject_display} {'não produz' if negated else 'produz'} "
                f"{obj_display}"
            )
            return phrase
        if relation in {"part_of", "not_part_of"}:
            if relation == "not_part_of":
                negated = not negated
            phrase = (
                f"{subject_display} {'não faz' if negated else 'faz'} parte "
                f"de {obj_display}"
            )
            return phrase
        if relation == "opposite_of":
            phrase = (
                f"{subject_display} {'não é' if negated else 'é'} o oposto "
                f"de {obj_display}"
            )
            return phrase
        phrase = f"{subject_display} {relation} {obj_display}"
        return f"{subject_display} não {relation} {obj_display}" if negated else phrase

    def _trait_evidence(self, subject: str, relation: str, obj: str) -> list[str]:
        evidence: list[str] = []
        if relation == "is_a":
            chain = [self.memory.display(n)
                     for n, _ in self.memory.ancestors_with_distance(subject)]
            if chain:
                evidence.append("cadeia is_a: " + " -> ".join(chain))
        else:
            pair = TRAIT_PAIRS.get(relation)
            positive = pair[0] if pair else relation
            for node, distance in self.memory.ancestors_with_distance(subject):
                for (s, o) in self.memory._edges_for(positive, ("base", "extra")):
                    if s == node and o == obj:
                        if node == subject:
                            evidence.append(
                                f"{self.memory.display(subject)} {positive} "
                                f"{self.memory.display(obj)} (direto)")
                        else:
                            evidence.append(
                                f"{self.memory.display(subject)} herda "
                                f"{positive} de {self.memory.display(node)}")
                        return evidence
        return evidence

    def _answer_query(self, query: Query, source_text: str) -> AgentReply:
        kind = query.kind
        data = query.data
        if kind == "definition":
            key = data["concept"]
            description = self.memory.describe(key)
            if description:
                return AgentReply(
                    description, route="semantico", confidence=0.98,
                    evidence=[f"definição de {key}"], query_kind=kind,
                )
            return AgentReply(
                f"Ainda não sei o que é {self.memory.display(key)}. "
                f"Pode me ensinar?",
                route="abstencao", confidence=0.82, query_kind=kind,
            )
        if kind in {"trait_yes", "negated_yes"}:
            return self._answer_trait_yes(query)
        if kind == "trait_list":
            return self._answer_trait_list(query)
        if kind == "composition_common":
            return self._answer_common(query)
        if kind == "composition_which":
            return self._answer_which(query)
        if kind == "identify":
            return self._answer_identify(query)
        if kind == "analogy":
            return self._answer_analogy(query)
        if kind == "subject_that":
            return self._answer_subject_that(query)
        if kind == "composition_both":
            return self._answer_both(query)
        if kind == "relation_between":
            return self._answer_relation_between(query)
        return AgentReply(
            "Não sei responder essa pergunta.", route="abstencao",
            confidence=0.5, query_kind=kind,
        )

    def _known_concept(self, key: str) -> str | None:
        resolved = self.memory.resolve_concept(key)
        if resolved and resolved in self.memory.concepts:
            return resolved
        if key in self.memory.concepts:
            return key
        return None

    def _answer_trait_yes(self, query: Query) -> AgentReply:
        subject = query.data["subject"]
        relation = query.data["relation"]
        obj = query.data["object"]
        negated_question = query.kind == "negated_yes"
        subject_display = self.memory.display(subject)
        subject_known = self._known_concept(subject)
        value = self.memory.trait_status(subject, relation, obj)
        if value is None:
            if subject_known is None:
                return AgentReply(
                    f"Ainda não sei nada sobre {subject_display}. "
                    f"Pode me dizer o que {subject_display} é?",
                    route="abstencao", confidence=0.82,
                    query_kind=query.kind,
                )
            obj_display = self.memory.display(obj)
            return AgentReply(
                f"Não tenho essa informação sobre {subject_display} "
                f"({self._trait_phrase(subject, relation, obj_display)}).",
                route="abstencao", confidence=0.8,
                query_kind=query.kind,
            )
        evidence = self._trait_evidence(subject, relation, obj)
        if negated_question:
            # "O pinguim não voa?" -> confirma a negação quando value False.
            if value is False:
                phrase = self._affirm_phrase(
                    subject, relation, obj, negated=True)
                return AgentReply(
                    f"Sim, {phrase}.", route="semantico",
                    confidence=0.97, evidence=evidence,
                    query_kind=query.kind,
                )
            phrase = self._affirm_phrase(subject, relation, obj)
            return AgentReply(
                f"Não, na verdade {phrase}.", route="semantico",
                confidence=0.97, evidence=evidence, query_kind=query.kind,
            )
        if value is True:
            phrase = self._affirm_phrase(subject, relation, obj)
            return AgentReply(
                f"Sim, {phrase}.", route="semantico", confidence=0.98,
                evidence=evidence, query_kind=query.kind,
            )
        phrase = self._affirm_phrase(subject, relation, obj, negated=True)
        extra = ""
        if relation == "is_a" and subject_known:
            kinds = self.memory.direct_kinds(subject_known)
            if not kinds:
                chain = self.memory.ancestors(subject_known)
                kinds = chain[1:2]
            if kinds:
                extra = f" {cap_first(subject_display)} é {_article_indef(self.memory.display(kinds[0]))} {self.memory.display(kinds[0])}."
        return AgentReply(
            f"Não, {phrase}.{extra}", route="semantico",
            confidence=0.98, evidence=evidence, query_kind=query.kind,
        )

    @staticmethod
    def _trait_phrase(subject: str, relation: str, obj_display: str) -> str:
        if relation == "is_a":
            return f"se é {_article_indef(obj_display)} {obj_display}"
        if relation == "has":
            return f"se tem {obj_display}"
        if relation == "can":
            return f"se pode {obj_display}"
        if relation == "lives_in":
            return f"se vive em {obj_display}"
        if relation == "eats":
            return f"se come {obj_display}"
        if relation == "produces":
            return f"se produz {obj_display}"
        return f"{relation} {obj_display}"

    def _answer_trait_list(self, query: Query) -> AgentReply:
        subject = query.data["subject"]
        relation = query.data["relation"]
        subject_known = self._known_concept(subject)
        subject_display = self.memory.display(subject)
        if subject_known is None:
            return AgentReply(
                f"Ainda não sei o que é {subject_display}.",
                route="abstencao", confidence=0.82, query_kind=query.kind,
            )
        objects = self.memory.all_objects(subject_known, relation)
        displays = [self.memory.display(obj) for obj in objects]
        if not displays:
            return AgentReply(
                f"Não tenho essa informação sobre {subject_display}.",
                route="abstencao", confidence=0.8, query_kind=query.kind,
            )
        subject_cap = cap_first(subject_display)
        if relation == "opposite_of":
            text = f"O oposto de {subject_display} é {format_list(displays)}."
        elif relation == "part_of":
            text = f"{subject_cap} faz parte de {format_list(displays)}."
        elif relation == "has":
            text = f"{subject_cap} tem {format_list(displays)}."
        elif relation == "can":
            present = [PRESENT.get(item, f"pode {item}") for item in displays]
            # "pode se alimentar" quando não há conjugação direta
            parts = []
            for item, pres in zip(displays, present):
                parts.append(pres if PRESENT.get(item) else f"pode {item}")
            text = f"{subject_cap} {format_list(parts)}."
        elif relation == "lives_in":
            text = f"{subject_cap} vive em {format_list(displays)}."
        elif relation == "eats":
            text = f"{subject_cap} come {format_list(displays)}."
        elif relation == "produces":
            text = f"{subject_cap} produz {format_list(displays)}."
        else:
            text = f"{subject_cap}: {format_list(displays)}."
        return AgentReply(
            text, route="semantico", confidence=0.97,
            evidence=[f"{subject} {relation}: {', '.join(displays)}"],
            query_kind=query.kind,
        )

    def _answer_common(self, query: Query) -> AgentReply:
        a = query.data["a"]
        b = query.data["b"]
        a_known = self._known_concept(a)
        b_known = self._known_concept(b)
        if a_known is None or b_known is None:
            missing = a if a_known is None else b
            return AgentReply(
                f"Ainda não sei o que é {self.memory.display(missing)}.",
                route="abstencao", confidence=0.82, query_kind=query.kind,
            )
        common = self.memory.common(a_known, b_known)
        a_display = self.memory.display(a_known)
        b_display = self.memory.display(b_known)
        a_cap, b_cap = cap_first(a_display), cap_first(b_display)
        pieces: list[str] = []
        ancestors = [self.memory.display(x) for x in common["ancestors"]]
        if ancestors:
            pieces.append(
                f"são ambos {_pluralize(ancestors[0])}" + (
                    f" ({', '.join(ancestors[1:])})"
                    if len(ancestors) > 1 else ""))
        has = [self.memory.display(x) for x in common["has"]]
        if has:
            pieces.append(f"têm {format_list(has[:5])}")
        can = [self.memory.display(x) for x in common["can"]]
        if can:
            pieces.append(f"podem {format_list(can[:4])}")
        if not pieces:
            return AgentReply(
                f"{a_cap} e {b_display} não têm características em comum "
                f"registradas.",
                route="semantico", confidence=0.9, query_kind=query.kind,
            )
        text = f"{a_cap} e {b_display} têm em comum: " + "; ".join(pieces) + "."
        return AgentReply(
            text, route="semantico", confidence=0.97,
            evidence=[f"ancestrais comuns: {', '.join(ancestors) or 'nenhum'}"],
            query_kind=query.kind,
        )

    @staticmethod
    def _relation_phrase(subject_display: str, relation: str,
                         obj_display: str) -> str:
        if relation == "is_a":
            return f"é {_article_indef(obj_display)} {obj_display}"
        if relation == "has":
            return f"tem {obj_display}"
        if relation == "can":
            present = PRESENT.get(obj_display)
            return present if present else f"pode {obj_display}"
        if relation == "lives_in":
            return f"vive em {obj_display}"
        if relation == "eats":
            return f"come {obj_display}"
        if relation == "produces":
            return f"produz {obj_display}"
        if relation == "part_of":
            return f"faz parte de {obj_display}"
        if relation == "opposite_of":
            return f"é o oposto de {obj_display}"
        return f"{relation} {obj_display}"

    def _answer_which(self, query: Query) -> AgentReply:
        candidates = query.data["candidates"]
        relation = query.data["relation"]
        obj = query.data["object"]
        obj_display = self.memory.display(obj)
        matched: list[str] = []
        for candidate in candidates:
            value = self.memory.trait_status(candidate, relation, obj)
            if value is True:
                matched.append(self._known_concept(candidate) or candidate)
        if not matched:
            return AgentReply(
                "Nenhum desses atende à condição.",
                route="semantico", confidence=0.95,
                evidence=["nenhum candidato satisfaz a relação"],
                query_kind=query.kind,
            )
        displays = [self.memory.display(c) for c in matched]
        if relation == "is_a":
            if len(displays) == 1:
                display = displays[0]
                text = (
                    f"{cap_first(display)} é "
                    f"{_article_indef(obj_display)} {obj_display}."
                )
            else:
                text = (
                    f"{cap_first(format_list(displays))} são "
                    f"{_pluralize(obj_display)}."
                )
        elif relation == "has":
            if len(displays) == 1:
                text = f"{cap_first(displays[0])} tem {obj_display}."
            else:
                text = f"{cap_first(format_list(displays))} têm {obj_display}."
        elif relation == "can":
            if len(displays) == 1:
                text = f"{cap_first(displays[0])} {self._relation_phrase(displays[0], relation, obj_display)}."
            else:
                text = (
                    f"{cap_first(format_list(displays))} podem {obj_display}."
                )
        else:
            if len(displays) == 1:
                text = (
                    f"{cap_first(displays[0])} "
                    f"{self._relation_phrase(displays[0], relation, obj_display)}."
                )
            else:
                text = (
                    f"{cap_first(format_list(displays))} "
                    f"{self._relation_phrase('', relation, obj_display)}."
                )
        return AgentReply(
            text, route="semantico", confidence=0.97,
            evidence=[f"candidatos que satisfazem: {', '.join(displays)}"],
            query_kind=query.kind,
        )

    def _answer_identify(self, query: Query) -> AgentReply:
        kind = self._known_concept(query.data["kind"])
        conditions = query.data["conditions"]
        if kind is None:
            return AgentReply(
                "Não conheço essa categoria.",
                route="abstencao", confidence=0.8, query_kind=query.kind,
            )
        candidates = [
            c for c in self.memory.list_concepts(kind) if c != kind
        ]
        matches: list[str] = []
        for candidate in candidates:
            if all(self.memory.trait_status(candidate, rel, obj) is True
                   for rel, obj in conditions):
                matches.append(candidate)
        if not matches:
            return AgentReply(
                "Não conheço nenhum exemplo que atenda a essas "
                "características.",
                route="abstencao", confidence=0.85,
                evidence=["nenhum descendente satisfaz as condições"],
                query_kind=query.kind,
            )
        # Mais específicos primeiro (mais profundos na hierarquia).
        matches.sort(
            key=lambda c: (-len(self.memory.ancestors(c)), c))
        displays = [self.memory.display(c) for c in matches[:4]]
        grouped: dict[str, list[str]] = {}
        order: list[str] = []
        for rel, obj in conditions:
            obj_display = self.memory.display(obj)
            if rel == "has":
                verb = "tem"
            elif rel == "can":
                verb = "pode"
            elif rel == "lives_in":
                verb = "vive em"
            elif rel == "eats":
                verb = "come"
            elif rel == "produces":
                verb = "produz"
            else:
                verb = rel
            if verb not in grouped:
                grouped[verb] = []
                order.append(verb)
            grouped[verb].append(obj_display)
        condition_phrases = [
            f"{verb} {format_list(grouped[verb])}" for verb in order
        ]
        conditions_text = format_list(condition_phrases)
        if len(displays) == 1:
            text = (
                f"Quem {conditions_text} é "
                f"{_with_article(displays[0])}."
            )
        else:
            text = (
                f"Quem {conditions_text} pode ser: "
                f"{format_list([_with_article(d) for d in displays])}."
            )
        return AgentReply(
            text, route="semantico", confidence=0.95,
            evidence=[f"condições satisfeitas por: {', '.join(displays)}"],
            query_kind=query.kind,
        )

    def _answer_analogy(self, query: Query) -> AgentReply:
        a = self._known_concept(query.data["a"]) or query.data["a"]
        b = query.data["b"]
        c = self._known_concept(query.data["c"]) or query.data["c"]
        if self._known_concept(a) is None or self._known_concept(c) is None:
            missing = a if self._known_concept(a) is None else c
            return AgentReply(
                f"Ainda não sei o suficiente sobre "
                f"{self.memory.display(missing)} para completar a analogia.",
                route="abstencao", confidence=0.82, query_kind=query.kind,
            )
        # 1) relação is_a
        if self.memory.is_a(a, b) is True:
            chain_a = dict(self.memory.ancestors_with_distance(a))
            distance = chain_a.get(
                self.memory.resolve_concept(b) or canonical_term(b), 1)
            chain_c = self.memory.ancestors_with_distance(c)
            if not chain_c:
                candidates = []
            else:
                candidates = [node for node, d in chain_c if d == distance]
                if not candidates:
                    # usa o ancestral mais próximo na mesma direção
                    direct = self.memory.direct_kinds(c)
                    candidates = direct[:1]
            if candidates:
                answer = candidates[0]
                phrase_ab = self._affirm_phrase(a, "is_a", b)
                phrase_c = self._affirm_phrase(c, "is_a", answer)
                return AgentReply(
                    f"Assim como {phrase_ab}, {phrase_c}.",
                    route="semantico", confidence=0.95,
                    evidence=[f"analogia is_a: {a}->{b}, {c}->{answer}"],
                    query_kind=query.kind,
                )
        # 2) oposição
        if self.memory.trait_status(a, "opposite_of", b) is True:
            opposites = self.memory.all_objects(c, "opposite_of")
            if opposites:
                answer = opposites[0]
                phrase_ab = self._affirm_phrase(a, "opposite_of", b)
                phrase_c = self._affirm_phrase(c, "opposite_of", answer)
                return AgentReply(
                    f"Assim como {phrase_ab}, {phrase_c}.",
                    route="semantico", confidence=0.93,
                    evidence=[f"analogia opposite_of: {c}->{answer}"],
                    query_kind=query.kind,
                )
        # 3) parte-todo
        if self.memory.trait_status(a, "part_of", b) is True:
            parts = self.memory.all_objects(c, "part_of")
            if parts:
                answer = parts[0]
                phrase_ab = self._affirm_phrase(a, "part_of", b)
                phrase_c = self._affirm_phrase(c, "part_of", answer)
                return AgentReply(
                    f"Assim como {phrase_ab}, {phrase_c}.",
                    route="semantico", confidence=0.92,
                    evidence=[f"analogia part_of: {c}->{answer}"],
                    query_kind=query.kind,
                )
        # 4) traço compartilhado: "gato está para miar assim como cão está para ?"
        for relation, verb in (
            ("can", None), ("has", "tem"), ("lives_in", "vive em"),
            ("eats", "come"), ("produces", "produz"),
        ):
            if self.memory.trait_status(a, relation, b) is True:
                traits_c = self.memory.all_objects(c, relation)
                distinctive = [
                    t for t in traits_c
                    if self.memory.trait_status(a, relation, t) is not True
                ]
                pool = distinctive or traits_c
                if pool:
                    answer = pool[0]
                    phrase_ab = self._affirm_phrase(a, relation, b)
                    phrase_c = self._affirm_phrase(c, relation, answer)
                    return AgentReply(
                        f"Assim como {phrase_ab}, {phrase_c}.",
                        route="semantico", confidence=0.9,
                        evidence=[f"analogia {relation}: {c}->{answer}"],
                        query_kind=query.kind,
                    )
        return AgentReply(
            "Não consegui identificar uma relação analógica entre esses "
            "termos.",
            route="abstencao", confidence=0.75, query_kind=query.kind,
        )

    def _answer_subject_that(self, query: Query) -> AgentReply:
        subject = query.data["subject"]
        kind = query.data["kind"]
        conditions = query.data["conditions"]
        subject_display = self.memory.display(subject)
        subject_known = self._known_concept(subject)
        kind_known = self._known_concept(kind)
        if subject_known is None:
            return AgentReply(
                f"Ainda não sei nada sobre {subject_display}.",
                route="abstencao", confidence=0.82, query_kind=query.kind,
            )
        if kind_known is None:
            return AgentReply(
                f"Não conheço a categoria {self.memory.display(kind)}.",
                route="abstencao", confidence=0.8, query_kind=query.kind,
            )
        kind_display = self.memory.display(kind_known)
        kind_value = self.memory.is_a(subject_known, kind_known)
        if kind_value is False:
            kinds = self.memory.direct_kinds(subject_known)
            if not kinds:
                chain = self.memory.ancestors(subject_known)
                kinds = chain[1:2]
            extra = ""
            if kinds:
                extra = (
                    f" {cap_first(subject_display)} é "
                    f"{_article_indef(self.memory.display(kinds[0]))} "
                    f"{self.memory.display(kinds[0])}."
                )
            return AgentReply(
                f"Não, {subject_display} não é "
                f"{_article_indef(kind_display)} {kind_display}.{extra}",
                route="semantico", confidence=0.97,
                evidence=[f"{subject} não é {kind_known}"],
                query_kind=query.kind,
            )
        if kind_value is None:
            return AgentReply(
                f"Não sei se {subject_display} é "
                f"{_article_indef(kind_display)} {kind_display}.",
                route="abstencao", confidence=0.8, query_kind=query.kind,
            )
        statuses = [
            (rel, obj, self.memory.trait_status(subject_known, rel, obj))
            for rel, obj in conditions
        ]
        if all(value is True for _, _, value in statuses):
            parts = []
            for rel, obj, _ in statuses:
                obj_display = self.memory.display(obj)
                if rel == "has":
                    parts.append(f"tem {obj_display}")
                elif rel == "can":
                    present = PRESENT.get(obj_display)
                    parts.append(present if present else f"pode {obj_display}")
                elif rel == "lives_in":
                    parts.append(f"vive em {obj_display}")
                elif rel == "eats":
                    parts.append(f"come {obj_display}")
                else:
                    parts.append(f"{rel} {obj_display}")
            condition_phrase = format_list(parts)
            return AgentReply(
                f"Sim, {subject_display} é "
                f"{_article_indef(kind_display)} {kind_display} e "
                f"{condition_phrase}.",
                route="semantico", confidence=0.97,
                evidence=[f"{subject} é {kind} e {conditions}"],
                query_kind=query.kind,
            )
        if any(value is False for _, _, value in statuses):
            false_parts = []
            for rel, obj, value in statuses:
                if value is False:
                    obj_display = self.memory.display(obj)
                    phrase = self._affirm_phrase(
                        subject_known, rel, obj, negated=True)
                    false_parts.append(phrase)
            return AgentReply(
                f"Não. {cap_first(subject_display)} é "
                f"{_article_indef(kind_display)} {kind_display}, mas "
                f"{format_list(false_parts)}.",
                route="semantico", confidence=0.97,
                evidence=[f"{subject} é {kind}, mas condição falha"],
                query_kind=query.kind,
            )
        return AgentReply(
            f"Sei que {subject_display} é {_article_indef(kind_display)} "
            f"{kind_display}, mas não tenho informação suficiente sobre as "
            f"demais características.",
            route="abstencao", confidence=0.82, query_kind=query.kind,
        )

    def _answer_both(self, query: Query) -> AgentReply:
        subjects = query.data["subjects"]
        relation = query.data["relation"]
        obj = query.data["object"]
        obj_display = self.memory.display(obj)
        results = []
        for subject in subjects:
            results.append((subject, self.memory.trait_status(
                subject, relation, obj)))
        displays = [self.memory.display(s) for s in subjects]
        names = format_list(displays)
        if all(value is True for _, value in results):
            if relation == "is_a":
                text = (
                    f"Sim, {names} são {_pluralize(obj_display)}."
                )
            elif relation == "has":
                text = f"Sim, {names} têm {obj_display}."
            elif relation == "can":
                text = f"Sim, {names} podem {obj_display}."
            elif relation == "lives_in":
                text = f"Sim, {names} vivem em {obj_display}."
            else:
                text = (
                    f"Sim, {names} "
                    f"{self._relation_phrase('', relation, obj_display)}."
                )
            return AgentReply(
                text, route="semantico", confidence=0.97,
                evidence=[f"{s} {relation} {obj} para todos" for s in subjects],
                query_kind=query.kind,
            )
        if all(value is False for _, value in results):
            if relation == "is_a":
                text = f"Não, {names} não são {_pluralize(obj_display)}."
            elif relation == "has":
                text = f"Não, {names} não têm {obj_display}."
            elif relation == "can":
                text = f"Não, {names} não podem {obj_display}."
            elif relation == "lives_in":
                text = f"Não, {names} não vivem em {obj_display}."
            else:
                text = (
                    f"Não, {names} não "
                    f"{self._relation_phrase('', relation, obj_display)}."
                )
            return AgentReply(
                text, route="semantico", confidence=0.97,
                evidence=[f"{s} não {relation} {obj}" for s in subjects],
                query_kind=query.kind,
            )
        if any(value is None for _, value in results):
            unknown = [
                self.memory.display(s) for s, value in results if value is None
            ]
            return AgentReply(
                f"Não tenho informação suficiente sobre "
                f"{format_list(unknown)} para responder sobre ambos.",
                route="abstencao", confidence=0.82, query_kind=query.kind,
            )
        # Misto: explica quem satisfaz e quem não.
        yes = [self.memory.display(s) for s, value in results if value is True]
        no = [self.memory.display(s) for s, value in results if value is False]
        no_phrases = [
            self._affirm_phrase(s, relation, obj, negated=True)
            for s, value in results if value is False
        ]
        text = (
            f"Não, nem todos: {format_list(yes)} "
            f"{'satisfaz' if len(yes) == 1 else 'satisfazem'} a condição, "
            f"mas {format_list(no_phrases)}."
        )
        return AgentReply(
            text, route="semantico", confidence=0.95,
            evidence=[f"misto: sim={yes}, não={no}"],
            query_kind=query.kind,
        )

    def _answer_relation_between(self, query: Query) -> AgentReply:
        a = self._known_concept(query.data["a"]) or query.data["a"]
        b_raw = query.data["b"]
        b = self._known_concept(b_raw) or b_raw
        a_display = self.memory.display(a)
        b_display = self.memory.display(b)
        if self._known_concept(a) is not None and self.memory.is_a(a, b) is True:
            chain = [self.memory.display(n)
                     for n, _ in self.memory.ancestors_with_distance(a)]
            return AgentReply(
                f"{cap_first(a_display)} é um tipo de {b_display} "
                f"(cadeia: {' -> '.join(chain)}).",
                route="semantico", confidence=0.97,
                evidence=["cadeia is_a: " + " -> ".join(chain)],
                query_kind=query.kind,
            )
        if self._known_concept(b_raw) is not None and self.memory.is_a(b_raw, a) is True:
            return AgentReply(
                f"{cap_first(b_display)} é um tipo de {a_display}.",
                route="semantico", confidence=0.95, query_kind=query.kind,
            )
        for rel in ("has", "can", "lives_in", "eats", "produces", "part_of",
                    "opposite_of"):
            if self.memory.trait_status(a, rel, b_raw) is True:
                return AgentReply(
                    f"{self._affirm_phrase(a, rel, b_raw)}.",
                    route="semantico", confidence=0.93,
                    evidence=[f"relação {rel}"], query_kind=query.kind,
                )
            if self.memory.trait_status(b_raw, rel, a) is True:
                return AgentReply(
                    f"{self._affirm_phrase(b_raw, rel, a)}.",
                    route="semantico", confidence=0.9,
                    query_kind=query.kind,
                )
        a_known = self._known_concept(a)
        b_known = self._known_concept(b_raw)
        if a_known and b_known:
            common = self.memory.common(a_known, b_known)
            if common["ancestors"]:
                anc = self.memory.display(common["ancestors"][0])
                return AgentReply(
                    f"{cap_first(a_display)} e {b_display} são ambos "
                    f"{anc}, mas não têm uma relação direta de tipo entre si.",
                    route="semantico", confidence=0.9,
                    evidence=[f"ancestral comum: {anc}"],
                    query_kind=query.kind,
                )
        return AgentReply(
            f"Não encontrei uma relação direta entre {a_display} e "
            f"{b_display}.",
            route="abstencao", confidence=0.78, query_kind=query.kind,
        )


_DEFAULT_CLASSIFIER = IntentClassifier()


def create_agent(**kwargs) -> SemanticAgent:
    return SemanticAgent(**kwargs)


def answer_with_agent(text: str, history: list[dict] | None = None,
                      fallback_lm: Callable[[str], str] | None = None
                      ) -> AgentReply:
    """Atalho sem estado para o dashboard/benchmark."""
    agent = SemanticAgent(fallback_lm=fallback_lm)
    return agent.chat(text, history=history)
