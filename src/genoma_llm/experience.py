"""Aprendizado pela própria experiência (STaR / rejection sampling).

A Maria tenta resolver problemas novos, um verificador determinístico
confere a resposta final, e só as resoluções que ELA mesma acertou
viram material de treino. Nada de gabarito pronto: o sinal vem da
consequência da tentativa, como numa criança que empilha blocos e vê
a torre cair ou ficar de pé.

Os problemas têm formato próprio, diferente da prova de raciocínio
(reasoning.py) e do currículo (curriculum.py): a prova continua
medindo generalização, nunca é treinada.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

NAMES = ["Lia", "Otto", "Mara", "Ivo", "Nina", "Rui", "Teca", "Bento"]
ITEMS = ["pedras", "sementes", "conchas", "tampinhas", "cartas", "botões"]


@dataclass
class Task:
    kind: str
    prompt: str
    answer: str
    difficulty: int


def make_task(rng: random.Random, difficulty: int = 1) -> Task:
    kind = rng.choice(["soma", "duas_etapas", "sequencia", "comparacao"])
    if difficulty == 0:
        # Degrau de entrada: números de um dígito e resposta direta.
        # Sem um primeiro sucesso alcançável, não há experiência —
        # só frustração estatística (1/600 na primeira sessão).
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        if kind == "comparacao" and a == b:
            b += 1
        prompts = {
            "soma": f"Problema: quanto é {a} mais {b}?\nResposta:",
            "duas_etapas": f"Problema: {a} mais {b}, depois vezes 2. "
                           f"Quanto dá?\nResposta:",
            "sequencia": f"Problema: {a}, {a + b}, {a + 2 * b}, qual é o "
                         f"próximo?\nResposta:",
            "comparacao": f"Problema: entre {a} e {b}, qual é o maior?"
                          f"\nResposta:",
        }
        answers = {"soma": a + b, "duas_etapas": (a + b) * 2,
                   "sequencia": a + 3 * b, "comparacao": max(a, b)}
        return Task(kind, prompts[kind], str(answers[kind]), difficulty)
    scale = 10 ** difficulty
    if kind == "soma":
        a, b = rng.randint(3, 9 * scale), rng.randint(3, 9 * scale)
        prompt = (f"Problema: quanto é {a} mais {b}?\n"
                  f"Resolução passo a passo:")
        return Task(kind, prompt, str(a + b), difficulty)
    if kind == "duas_etapas":
        name, item = rng.choice(NAMES), rng.choice(ITEMS)
        a, b, c = (rng.randint(2, 9 * scale), rng.randint(2, 9 * scale),
                   rng.randint(2, 9))
        prompt = (f"Problema: {name} juntou {a} {item} de manhã e {b} à "
                  f"tarde. Depois dividiu tudo em {c} montes iguais? Não: "
                  f"multiplicou o total por {c} numa feira de trocas. "
                  f"Com quantos ficou?\nResolução passo a passo:")
        return Task(kind, prompt, str((a + b) * c), difficulty)
    if kind == "sequencia":
        start, step = rng.randint(1, 9 * scale), rng.randint(2, 9)
        seq = [start + step * j for j in range(4)]
        prompt = ("Problema: qual é o próximo número da sequência "
                  + ", ".join(map(str, seq)) + "?\nResolução passo a passo:")
        return Task(kind, prompt, str(seq[-1] + step), difficulty)
    a, b = rng.sample(range(10, 100 * scale), 2)
    prompt = (f"Problema: entre {a} e {b}, qual é o maior?\n"
              f"Resolução passo a passo:")
    return Task(kind, prompt, str(max(a, b)), difficulty)


FEW_SHOT = (
    "Problema: quanto é 2 mais 3?\nResposta: 5\n"
    "Problema: entre 4 e 7, qual é o maior?\nResposta: 7\n"
    "Problema: 1, 3, 5, qual é o próximo?\nResposta: 7\n"
)


def extract_answer(text: str) -> str | None:
    """Primeiro número da primeira linha: a resposta direta dela.
    (Último número de um texto livre era ruído enciclopédico.)"""
    first_line = text.strip().split("\n")[0]
    numbers = re.findall(r"-?\d+", first_line)
    return numbers[0] if numbers else None


def verify(task: Task, attempt: str) -> bool:
    return extract_answer(attempt) == task.answer


def adapt_difficulty(difficulty: int, success_rate: float) -> int:
    """Zona de desenvolvimento proximal: sobe quando acerta muito,
    desce quando quase nunca acerta. Aprende na fronteira do que sabe."""
    if success_rate > 0.7 and difficulty < 3:
        return difficulty + 1
    if success_rate < 0.2 and difficulty > 0:
        return difficulty - 1
    return difficulty
