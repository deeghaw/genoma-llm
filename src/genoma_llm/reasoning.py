"""Provas de raciocínio da v4: a criatura faz prova, não só lê.

Cada questão é um prompt com duas continuações possíveis (certa e
errada). A nota é a fração em que o modelo atribui maior
log-probabilidade média por token à continuação certa. As questões
são geradas por regra, com semente fixa, e nunca entram no treino —
são o exame, não o livro. Servem como segundo termo do fitness
quando a evolução do genoma do transformer entrar: perplexidade no
acervo mede leitura; isto aqui mede raciocínio.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable


@dataclass
class Question:
    kind: str
    prompt: str
    correct: str
    wrong: str


def make_questions(seed: int = 7, per_kind: int = 20) -> list[Question]:
    """Gera a prova: aritmética, sequência, comparação e silogismo."""
    rng = random.Random(seed)
    questions: list[Question] = []

    for _ in range(per_kind):
        a, b = rng.randint(2, 49), rng.randint(2, 49)
        questions.append(Question(
            "aritmetica", f"Quanto é {a} + {b}? Resposta:",
            f" {a + b}", f" {a + b + rng.choice([-2, -1, 1, 2, 10])}"))

    for _ in range(per_kind):
        start, step = rng.randint(1, 20), rng.randint(2, 9)
        seq = [start + step * i for i in range(4)]
        questions.append(Question(
            "sequencia",
            "Complete a sequência: " + ", ".join(map(str, seq)) + ",",
            f" {seq[-1] + step}", f" {seq[-1] + step + rng.choice([-1, 1, step])}"))

    for _ in range(per_kind):
        a, b = rng.sample(range(2, 100), 2)
        bigger, smaller = max(a, b), min(a, b)
        questions.append(Question(
            "comparacao", f"Qual número é maior, {a} ou {b}? Resposta:",
            f" {bigger}", f" {smaller}"))

    creatures = [("gatos", "mamíferos"), ("cachorros", "mamíferos"),
                 ("pardais", "aves"), ("salmões", "peixes"),
                 ("carvalhos", "plantas"), ("formigas", "insetos")]
    for _ in range(per_kind):
        group, category = rng.choice(creatures)
        other = rng.choice([c for _, c in creatures if c != category])
        questions.append(Question(
            "silogismo",
            f"Todos os {group} são {category}. {rng.choice(['Rex','Luna','Thor','Mel','Bento'])} é um dos {group}. "
            f"Logo, ele é:",
            f" {category[:-1] if category.endswith('s') else category}",
            f" {other[:-1] if other.endswith('s') else other}"))

    for _ in range(per_kind):
        a, b, c = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 9)
        questions.append(Question(
            "duas_etapas",
            f"Quanto é ({a} + {b}) x {c}? Resposta:",
            f" {(a + b) * c}",
            f" {a + b * c}"))  # erro clássico: ignorar o parêntese

    rng.shuffle(questions)
    return questions


def score_questions(
    questions: list[Question],
    logprob: Callable[[str, str], float],
) -> dict:
    """Nota da prova. `logprob(prompt, continuação)` devolve a
    log-probabilidade média por token da continuação."""
    by_kind: dict[str, list[bool]] = {}
    for question in questions:
        hit = (logprob(question.prompt, question.correct)
               > logprob(question.prompt, question.wrong))
        by_kind.setdefault(question.kind, []).append(hit)
    total = sum(len(v) for v in by_kind.values())
    hits = sum(sum(v) for v in by_kind.values())
    # Probabilidade de um chute puro (50%) acertar pelo menos isto:
    # 46/80 dá p≈0,11 — sinal, não prova. A prova precisa ser maior
    # para a nota virar conclusão.
    p_chute = (sum(math.comb(total, k) for k in range(hits, total + 1))
               / 2 ** total) if total else 1.0
    return {
        "acertos": hits,
        "total": total,
        "nota": hits / total if total else 0.0,
        "p_chute": p_chute,
        "por_tipo": {kind: sum(v) / len(v) for kind, v in sorted(by_kind.items())},
    }


def should_early_stop(step: int, best_step: int, patience_steps: int) -> bool:
    """Parada antecipada: a Maria sobreajustou depois do passo 1.200
    e gastou 1.800 passos decorando. Se a validação não melhora há
    `patience_steps`, para e guarda o melhor estado."""
    return best_step > 0 and step - best_step >= patience_steps


def should_retrain_tokenizer(trained_chars: int | None, corpus_chars: int) -> bool:
    """O tokenizer envelhece: se o acervo cresceu 50% desde o treino
    dele (ou não sabemos quando ele treinou e o acervo já é grande),
    retreina para os merges acompanharem o que a criatura comeu."""
    if trained_chars is None:
        return corpus_chars > 300_000
    return corpus_chars > trained_chars * 1.5
