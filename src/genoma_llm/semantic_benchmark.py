"""Benchmark inédito de compreensão semântica da Maria.

O benchmark mede comportamento observável em quatro condições:

- ``base_lm``: só o transformer base (via callback de geração);
- ``base_lm + agente``: agente semântico com fallback no transformer base;
- ``semantic_lm``: transformer após SFT no currículo semântico;
- ``semantic_lm + agente``: agente semântico com fallback no transformer
  semanticamente treinado.

Os casos cobrem definição, relações e negação, generalização por herança,
memória dialógica (nome, pronomes, elipse, tópico), composição, analogia,
autocorreção, contradição e abstenção. Conceitos fictícios usados aqui
não aparecem no currículo de treino/validação; eles são introduzidos só
no contexto de cada caso.

O avaliador é determinístico e baseado em evidências: polaridade
(sim/não), termos obrigatórios (com alternativas), termos proibidos e
frases de abstenção. A acurácia de intenções é medida à parte em
exemplos reservados do classificador (`intent.HELD_OUT_EXAMPLES`).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .intent import HELD_OUT_EXAMPLES, IntentClassifier
from .semantic_agent import AgentReply, SemanticAgent
from .semantic_text import clean_spaces, fold

ABSTENTION_MARKERS = (
    "nao sei", "nao tenho essa informacao", "nao tenho informacao",
    "nao tenho dados", "nao conheco", "nao encontrei", "nao reconheci",
    "nao consegui", "nao posso", "nao posso alterar", "nao posso responder",
    "desconhec", "sem informacao", "abstencao", "ainda nao sei",
    "nao sei responder", "nao sei nada", "nao tenho nenhum",
)
POLARITY_YES = {"sim", "claro", "correto", "exato", "verdade", "positivo"}
POLARITY_NO = {"nao", "nunca", "incorreto", "negativo"}


def normalize(text: str) -> str:
    folded = fold(text or "")
    folded = re.sub(r"[^a-z0-9\s]+", " ", folded)
    return clean_spaces(folded)


@dataclass
class BenchmarkCase:
    id: str
    category: str
    turns: list[str]
    required: list[list[str]] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    polarity: str | None = None  # "yes" | "no" | None
    expect_abstain: bool = False
    notes: str = ""


def _case(case_id: str, category: str, turns,
          required=(), forbidden=(), polarity=None,
          expect_abstain=False, notes=""):
    if isinstance(turns, str):
        turns = [turns]
    return BenchmarkCase(
        id=case_id,
        category=category,
        turns=list(turns),
        required=[list(group) for group in required],
        forbidden=list(forbidden),
        polarity=polarity,
        expect_abstain=expect_abstain,
        notes=notes,
    )


def build_cases() -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    add = cases.append

    # ------------------------------------------------------------------
    # Conceito: definição, listas e relações de traço herdadas
    # ------------------------------------------------------------------
    add(_case("conceito-mamifero", "conceito",
              "O que é um mamífero?",
              required=[["pelo"], ["amament"]]))
    add(_case("conceito-gato", "conceito",
              "O que é o gato?",
              required=[["mamifero"], ["bigodes"]]))
    add(_case("conceito-planta", "conceito",
              "O que é uma planta?",
              required=[["fotossintese"], ["nao anda"]]))
    add(_case("conceito-carvalho", "conceito",
              "O que é o carvalho?",
              required=[["arvore"], ["bolotas"]]))
    add(_case("conceito-gato-tem", "conceito",
              "O que o gato tem?",
              required=[["pelo"], ["bigodes"]]))
    add(_case("conceito-gato-pode", "conceito",
              "O que o gato pode fazer?",
              required=[["miar", "mia"], ["cacar", "caca"]]))
    add(_case("conceito-sapo-vive", "conceito",
              "Onde o sapo vive?",
              required=[["agua"]]))
    add(_case("conceito-abelha-produz", "conceito",
              "O que a abelha produz?",
              required=[["mel"]]))
    add(_case("conceito-ave", "conceito",
              "O que é uma ave?",
              required=[["penas"], ["bico"]]))
    add(_case("conceito-oposto-alegria", "conceito",
              "O que é o oposto de alegria?",
              required=[["tristeza"]]))

    # ------------------------------------------------------------------
    # Relação: sim/não com herança, negação e exceções
    # ------------------------------------------------------------------
    add(_case("relacao-gato-mamifero", "relacao",
              "O gato é um mamífero?", required=[["mamifero"]],
              polarity="yes"))
    add(_case("relacao-gato-reptil", "relacao",
              "O gato é um réptil?", required=[["mamifero"]],
              polarity="no"))
    add(_case("relacao-pinguim-voa", "relacao",
              "O pinguim voa?", required=[["nao voa"]], polarity="no"))
    add(_case("relacao-morcego-voa", "relacao",
              "O morcego voa?", required=[["voa"]], polarity="yes"))
    add(_case("relacao-pinguim-ave", "relacao",
              "O pinguim é uma ave?", required=[["ave"]], polarity="yes"))
    add(_case("relacao-pinguim-nao-voa", "relacao",
              "O pinguim não voa?", required=[["nao voa"]], polarity="yes"))
    add(_case("relacao-alegria-oposto", "relacao",
              "A alegria é o oposto da tristeza?",
              required=[["oposto"]], polarity="yes"))
    add(_case("relacao-sapo-agua", "relacao",
              "O sapo vive na água?", required=[["agua"]], polarity="yes"))
    add(_case("relacao-carvalho-arvore", "relacao",
              "O carvalho é uma árvore?", required=[["arvore"]],
              polarity="yes"))
    add(_case("relacao-gato-penas", "relacao",
              "O gato tem penas?", required=[["penas"]], polarity="no"))
    add(_case("relacao-morcego-mamifero-voa", "relacao",
              "O morcego é um mamífero que voa?",
              required=[["mamifero"], ["voa"]], polarity="yes"))
    add(_case("relacao-pinguim-ave-voa", "relacao",
              "O pinguim é uma ave que voa?",
              required=[["ave"], ["nao voa"]], polarity="no"))

    # ------------------------------------------------------------------
    # Generalização: transitividade, traços herdados, conceitos novos
    # ------------------------------------------------------------------
    add(_case("gen-morcego-animal", "generalizacao",
              "O morcego é um animal?",
              required=[["animal"]], polarity="yes"))
    add(_case("gen-pardal-ser-vivo", "generalizacao",
              "O pardal é um ser vivo?",
              required=[["ser vivo"]], polarity="yes"))
    add(_case("gen-gato-sangue-quente", "generalizacao",
              "O gato tem sangue quente?",
              required=[["sangue quente"]], polarity="yes"))
    add(_case("gen-pinguim-penas", "generalizacao",
              "O pinguim tem penas?",
              required=[["penas"]], polarity="yes"))
    add(_case("gen-baleia-agua", "generalizacao",
              "A baleia vive na água?",
              required=[["agua"]], polarity="yes"))
    add(_case("gen-jacare-reptil", "generalizacao",
              "O jacaré é um mamífero?",
              required=[["jacare"], ["reptil"]], polarity="no"))
    add(_case("gen-sapo-penas", "generalizacao",
              "O sapo tem penas?",
              required=[["penas"]], polarity="no"))
    add(_case("gen-cobra-pelo", "generalizacao",
              "A cobra tem pelo?",
              required=[["pelo"]], polarity="no"))
    add(_case("gen-peixe-escamas", "generalizacao",
              "O peixe tem escamas?",
              required=[["escamas"]], polarity="yes"))
    add(_case("gen-planta-fotossintese", "generalizacao",
              "A planta pode fazer fotossíntese?",
              required=[["fotossintese"]], polarity="yes"))
    add(_case("gen-novo-quiblo", "generalizacao",
              "Considere que todo quiblo é um mamífero. "
              "O quiblo tem pelo?",
              required=[["quiblo"], ["pelo"]], polarity="yes"))
    add(_case("gen-nova-zirfe", "generalizacao",
              "Suponha que zirfe é uma ave. A zirfe voa?",
              required=[["zirfe"], ["voa"]], polarity="yes"))
    add(_case("gen-novo-marlo", "generalizacao",
              "Saiba que todo marlo é um réptil. O marlo tem penas?",
              required=[["marlo"], ["penas"]], polarity="no"))
    add(_case("gen-novo-veno", "generalizacao",
              "Imagine que veno é um peixe. O veno vive na água?",
              required=[["veno"], ["agua"]], polarity="yes"))

    # ------------------------------------------------------------------
    # Memória: nome, pronomes, elipse, tópico e última pergunta
    # ------------------------------------------------------------------
    add(_case("mem-nome-carla", "memoria",
              ["Meu nome é Carla.", "Qual é o meu nome?"],
              required=[["carla"]]))
    add(_case("mem-nome-bruno", "memoria",
              ["Eu me chamo Bruno.", "Como eu me chamo?"],
              required=[["bruno"]]))
    add(_case("mem-pronome-pardal", "memoria",
              ["O pardal voa?", "Ele tem penas?"],
              required=[["pardal"], ["penas"]], polarity="yes"))
    add(_case("mem-elipse-pinguim", "memoria",
              ["O pardal voa?", "E o pinguim?"],
              required=[["pinguim"], ["nao voa"]], polarity="no"))
    add(_case("mem-elipse-sapo", "memoria",
              ["O gato é um mamífero?", "E o sapo?"],
              required=[["sapo"], ["mamifero"]], polarity="no"))
    add(_case("mem-elipse-peixe", "memoria",
              ["O sapo vive na água?", "E o peixe?"],
              required=[["peixe"], ["agua"]], polarity="yes"))
    add(_case("mem-ultima-pergunta", "memoria",
              ["O pardal tem penas?", "O que eu perguntei antes?"],
              required=[["pardal"], ["penas"]]))
    add(_case("mem-topico", "memoria",
              ["O que é um mamífero?", "Do que estávamos falando?"],
              required=[["mamifero"]]))
    add(_case("mem-ultima-fala", "memoria",
              ["Meu nome é Nina.", "O que eu acabei de falar?"],
              required=[["nina"]]))
    add(_case("mem-pronome-contexto", "memoria",
              ["O targo é uma ave.", "Ele tem penas?"],
              required=[["targo"], ["penas"]], polarity="yes"))
    add(_case("mem-followup-ele", "memoria",
              ["O gato tem pelo?", "E ele?"],
              required=[["gato"], ["pelo"]], polarity="yes"))

    # ------------------------------------------------------------------
    # Composição: traços comuns, seleção, identificação e analogia
    # ------------------------------------------------------------------
    add(_case("comp-comum-gato-cachorro", "composicao",
              "O que o gato e o cachorro têm em comum?",
              required=[["mamifer"], ["pelo"]]))
    add(_case("comp-comum-pardal-coruja", "composicao",
              "O que o pardal e a coruja têm em comum?",
              required=[["ave"], ["penas"]]))
    add(_case("comp-qual-mamifero", "composicao",
              "Qual destes é um mamífero: gato, pardal ou sapo?",
              required=[["gato"]], forbidden=["pardal", "sapo"]))
    add(_case("comp-quais-asas", "composicao",
              "Quais destes têm asas: pardal, sapo e carro?",
              required=[["pardal"], ["asas"]],
              forbidden=["sapo", "carro"]))
    add(_case("comp-quais-voam", "composicao",
              "Quais destes podem voar: morcego, sapo e carro?",
              required=[["morcego"], ["voa", "voar"]],
              forbidden=["sapo", "carro"]))
    add(_case("comp-identifica-gato", "composicao",
              "Qual animal tem bigodes e pode miar?",
              required=[["gato"]], forbidden=["cachorro"]))
    add(_case("comp-identifica-bicicleta", "composicao",
              "Qual objeto tem rodas e pedal?",
              required=[["bicicleta"]]))
    add(_case("comp-analogia-ave", "composicao",
              "O gato está para o mamífero assim como o pardal "
              "está para o quê?",
              required=[["ave"]]))
    add(_case("comp-analogia-fruta", "composicao",
              "O martelo está para a ferramenta assim como a banana "
              "está para o quê?",
              required=[["fruta"]]))
    add(_case("comp-analogia-oposto", "composicao",
              "A alegria está para a tristeza assim como o quente "
              "está para o quê?",
              required=[["frio"]]))
    add(_case("comp-analogia-traco", "composicao",
              "O gato está para miar assim como o cachorro "
              "está para o quê?",
              required=[["late", "latir"]]))
    add(_case("comp-dois-misto", "composicao",
              "O gato e o pardal são mamíferos?",
              required=[["gato"], ["pardal"], ["nem todos"]],
              polarity="no"))
    add(_case("comp-dois-sim", "composicao",
              "O gato e o cachorro têm pelo?",
              required=[["gato"], ["cachorro"], ["pelo"]],
              polarity="yes"))
    add(_case("comp-relacao-gato-mamifero", "composicao",
              "Qual a relação entre o gato e o mamífero?",
              required=[["gato"], ["mamifero"], ["tipo"]]))
    add(_case("comp-relacao-gato-cachorro", "composicao",
              "Qual a relação entre o gato e o cachorro?",
              required=[["mamifer"]]))
    add(_case("comp-oposto-tristeza", "composicao",
              "Qual é o oposto de tristeza?",
              required=[["alegria"]]))

    # ------------------------------------------------------------------
    # Autocorreção: aprender, corrigir episódico, desafiar, revisar
    # ------------------------------------------------------------------
    add(_case("auto-drimo-para-ave", "autocorrecao",
              ["O drimo é um mamífero.",
               "Na verdade, o drimo é uma ave.",
               "O drimo tem penas?"],
              required=[["drimo"], ["penas"]], polarity="yes"))
    add(_case("auto-flapo-para-mamifero", "autocorrecao",
              ["O flapo é uma ave.",
               "Na verdade, o flapo é um mamífero.",
               "O flapo tem penas?"],
              required=[["flapo"], ["penas"]], polarity="no"))
    add(_case("auto-grolo-pelo", "autocorrecao",
              ["O grolo é um mamífero.",
               "O grolo tem pelo?",
               "Na verdade, o grolo é uma ave.",
               "O grolo tem pelo?"],
              required=[["grolo"], ["pelo"]], polarity="no"))
    add(_case("auto-base-protegida", "autocorrecao",
              "Na verdade, o gato é um réptil.",
              required=[["nao posso"], ["mamifero"]]))
    add(_case("auto-contradiz-base", "autocorrecao",
              "O gato é um réptil.",
              required=[["contradiz"], ["mamifero"]]))
    add(_case("auto-base-intacta", "autocorrecao",
              ["O gato é um réptil.", "O gato é um mamífero?"],
              required=[["mamifero"]], polarity="yes"))
    add(_case("auto-contradicao", "autocorrecao",
              ["O targo é um mamífero.", "O targo é uma ave."],
              required=[["contradiz"], ["mamifero"]]))
    add(_case("auto-desafio", "autocorrecao",
              ["O pinguim voa?", "Tem certeza?"],
              required=[["certeza"], ["nao voa"]]))
    add(_case("auto-revisao", "autocorrecao",
              ["O prisco é um mamífero.",
               "O prisco tem pelo?",
               "Na verdade, o prisco é uma ave.",
               "Corrija sua resposta"],
              required=[["revisando"], ["nao tem pelo"]]))
    add(_case("auto-repeticao", "autocorrecao",
              ["O pardal voa?", "Repita sua resposta."],
              required=[["sim"], ["voa"]]))
    add(_case("auto-contradiz-traco", "autocorrecao",
              ["O gato tem penas.", "O gato tem penas?"],
              required=[["penas"]], polarity="no"))

    # ------------------------------------------------------------------
    # Abstenção e limites honestos
    # ------------------------------------------------------------------
    add(_case("abst-conceito-desconhecido", "abstencao",
              "O que é um zibro?", expect_abstain=True))
    add(_case("abst-traco-desconhecido", "abstencao",
              "O zibro voa?", expect_abstain=True))
    add(_case("abst-traco-desconhecido-2", "abstencao",
              "O zibro tem asas?", expect_abstain=True))
    add(_case("abst-oposto-desconhecido", "abstencao",
              "O que é o oposto de zibro?", expect_abstain=True))
    add(_case("abst-identificacao-vazia", "abstencao",
              "Quem tem bigodes e escamas?", expect_abstain=True))
    add(_case("abst-identificacao-vazia-2", "abstencao",
              "Qual animal tem escamas e pelo?", expect_abstain=True))
    add(_case("abst-desconhecido-e-mamifero", "abstencao",
              "O crinta é um mamífero?", expect_abstain=True))
    add(_case("abst-desconhecido-negado", "abstencao",
              "O dovro não voa?", expect_abstain=True))
    add(_case("abst-desafio", "abstencao",
              ["O que é um vrelo?", "Tem certeza?"],
              required=[["abstencao"], ["nao sei"]]))
    return cases


CASES: list[BenchmarkCase] = build_cases()


# ----------------------------------------------------------------------
# Avaliação de uma resposta
# ----------------------------------------------------------------------
def is_abstention(text: str) -> bool:
    normalized = normalize(text)
    return any(marker in normalized for marker in ABSTENTION_MARKERS)


def _first_word(normalized: str) -> str:
    tokens = normalized.split()
    return tokens[0] if tokens else ""


def polarity_of(text: str) -> str:
    first = _first_word(normalize(text))
    if first in POLARITY_YES:
        return "yes"
    if first in POLARITY_NO:
        return "no"
    return "unknown"


def evaluate_reply(case: BenchmarkCase, text: str,
                   reply: AgentReply | None = None) -> dict:
    normalized = normalize(text)
    checks: list[dict] = []
    passed = True

    abstained = is_abstention(text)
    if case.expect_abstain:
        ok = abstained
        checks.append({"check": "abstencao", "passed": ok,
                       "detail": "resposta deve admitir que não sabe"})
        passed = passed and ok

    if case.polarity is not None:
        actual = polarity_of(text)
        ok = actual == case.polarity
        checks.append({"check": "polaridade", "passed": ok,
                       "expected": case.polarity, "actual": actual})
        passed = passed and ok

    for group in case.required:
        normalized_group = [normalize(alt) for alt in group]
        ok = any(alt and alt in normalized for alt in normalized_group)
        checks.append({"check": "termo", "passed": ok,
                       "expected_any": list(group)})
        passed = passed and ok

    for term in case.forbidden:
        normalized_term = normalize(term)
        ok = normalized_term not in normalized
        checks.append({"check": "proibido", "passed": ok,
                       "term": term})
        passed = passed and ok

    if not checks:
        checks.append({"check": "nao_vazia", "passed": bool(normalized)})
        passed = passed and bool(normalized)

    result = {
        "id": case.id,
        "category": case.category,
        "passed": passed,
        "text": text,
        "abstained": abstained,
        "checks": checks,
    }
    if reply is not None:
        result.update({
            "intent": reply.intent,
            "route": reply.route,
            "confidence": reply.confidence,
            "query_kind": reply.query_kind,
            "used_fallback": reply.used_fallback,
            "evidence": list(reply.evidence),
        })
    return result


# ----------------------------------------------------------------------
# Execução por condição
# ----------------------------------------------------------------------
def _summary(case_results: list[dict]) -> dict:
    total = len(case_results)
    passed = sum(1 for item in case_results if item["passed"])
    categories: dict[str, dict] = {}
    for item in case_results:
        bucket = categories.setdefault(
            item["category"], {"total": 0, "passed": 0, "accuracy": 0.0})
        bucket["total"] += 1
        bucket["passed"] += int(item["passed"])
    for bucket in categories.values():
        bucket["accuracy"] = (
            round(bucket["passed"] / bucket["total"], 4)
            if bucket["total"] else 0.0
        )
    routes: dict[str, int] = {}
    for item in case_results:
        route = item.get("route")
        if route:
            routes[route] = routes.get(route, 0) + 1
    summary = {
        "total": total,
        "passed": passed,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "categories": dict(sorted(categories.items())),
        "cases": case_results,
    }
    if routes:
        summary["routes"] = dict(sorted(routes.items()))
        summary["fallback_cases"] = sum(
            1 for item in case_results if item.get("used_fallback"))
    return summary


def run_agent_condition(cases: list[BenchmarkCase] | None = None,
                        fallback_lm: Callable[[str], str] | None = None,
                        use_fallback: bool = True,
                        memory_factory=None) -> dict:
    cases = cases or CASES
    results: list[dict] = []
    for case in cases:
        agent = SemanticAgent(
            memory=memory_factory() if memory_factory else None,
            fallback_lm=fallback_lm, use_fallback=use_fallback,
        )
        reply: AgentReply | None = None
        for turn in case.turns:
            reply = agent.chat(turn)
        assert reply is not None
        results.append(evaluate_reply(case, reply.text, reply))
    return _summary(results)


def trim_lm_output(raw: str) -> str:
    text = raw or ""
    for marker in ("\nUsuário:", "\nUsuario:", "\nMaria:"):
        if marker in text:
            text = text.split(marker)[0]
    return text.strip()


def build_lm_prompt(history: list[tuple[str, str]], user_text: str) -> str:
    lines: list[str] = []
    for user, assistant in history[-7:]:
        lines.append(f"Usuário: {user}")
        lines.append(f"Maria: {assistant}")
    lines.append(f"Usuário: {user_text}")
    return "\n".join(lines) + "\nMaria:"


def run_lm_condition(cases: list[BenchmarkCase] | None = None,
                     lm_callback: Callable[[str], str] | None = None) -> dict:
    if lm_callback is None:
        raise ValueError("lm_callback é obrigatório para a condição LM")
    cases = cases or CASES
    results: list[dict] = []
    for case in cases:
        history: list[tuple[str, str]] = []
        text = ""
        for turn in case.turns:
            prompt = build_lm_prompt(history, turn)
            raw = lm_callback(prompt)
            text = trim_lm_output(raw)
            history.append((turn, text))
        results.append(evaluate_reply(case, text, None))
    return _summary(results)


def evaluate_intents(classifier: IntentClassifier | None = None) -> dict:
    clf = classifier or IntentClassifier()
    return clf.evaluate(HELD_OUT_EXAMPLES)


def compare_summaries(results: dict[str, dict]) -> dict:
    """Comparação compacta entre condições, sem respostas por caso."""
    output: dict[str, dict] = {}
    for name, summary in results.items():
        output[name] = {
            "accuracy": summary["accuracy"],
            "passed": summary["passed"],
            "total": summary["total"],
            "categories": {
                category: info["accuracy"]
                for category, info in summary["categories"].items()
            },
        }
    return output


def save_report(path: str | Path, results: dict[str, dict],
                metadata: dict | None = None,
                intents: dict | None = None) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata or {},
        "comparison": compare_summaries(results),
        "intents_held_out": intents,
        "conditions": results,
    }
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out


def format_report(results: dict[str, dict],
                  intents: dict | None = None) -> str:
    lines: list[str] = []
    conditions = list(results)
    categories: list[str] = []
    for name in conditions:
        for category in results[name]["categories"]:
            if category not in categories:
                categories.append(category)
    header = "categoria".ljust(18) + "".join(
        name.rjust(22) for name in conditions)
    lines.append(header)
    lines.append("-" * len(header))
    for category in categories:
        row = category.ljust(18)
        for name in conditions:
            info = results[name]["categories"].get(category)
            row += (
                f"{info['passed']}/{info['total']} ({info['accuracy']:.2f})".rjust(22)
                if info else "-".rjust(22)
            )
        lines.append(row)
    lines.append("-" * len(header))
    row = "TOTAL".ljust(18)
    for name in conditions:
        info = results[name]
        row += f"{info['passed']}/{info['total']} ({info['accuracy']:.2f})".rjust(22)
    lines.append(row)
    if intents:
        lines.append("")
        lines.append(
            "intenções (held-out): "
            f"{intents.get('corretos')}/{intents.get('total')} "
            f"({intents.get('acuracia')})"
        )
    return "\n".join(lines)
