"""Aprendizado pela própria experiência (STaR / rejection sampling).

A Maria tenta resolver problemas novos, um verificador determinístico
confere a resposta final, e só as resoluções que ELA mesma acertou
viram material de treino. Nada de gabarito pronto: o sinal vem da
consequência da tentativa, como numa criança que empilha blocos e vê
a torre cair ou ficar de pé.

Os problemas têm formato próprio, diferente da prova de raciocínio
(reasoning.py) e do currículo (curriculum.py): a prova continua
medindo generalização, nunca é treinada.

A experiência pode ser gerada em formato direto (Problema/Resposta)
ou em formato de diálogo (Usuário/Maria), para a mesma prática também
ensinar a forma de conversa usada no chat.
"""
from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass

NAMES = ["Lia", "Otto", "Mara", "Ivo", "Nina", "Rui", "Teca", "Bento",
         "Bia", "Léo", "Davi", "Ceci"]
ITEMS = ["pedras", "sementes", "conchas", "tampinhas", "cartas", "botões",
         "figurinhas", "lápis", "selos"]
GROUPS = [
    ("gatos", "gato", "mamíferos", "mamífero"),
    ("cachorros", "cachorro", "mamíferos", "mamífero"),
    ("pardais", "pardal", "aves", "ave"),
    ("salmões", "salmão", "peixes", "peixe"),
    ("carvalhos", "carvalho", "plantas", "planta"),
    ("formigas", "formiga", "insetos", "inseto"),
    ("borboletas", "borboleta", "insetos", "inseto"),
]
MAX_DIFFICULTY = 4
KINDS = (
    "soma",
    "subtracao",
    "multiplicacao",
    "divisao",
    "duas_etapas",
    "tres_etapas",
    "sequencia",
    "sequencia_geometrica",
    "comparacao",
    "parenteses",
    "silogismo",
)
ENTRY_KINDS = ("soma", "subtracao", "multiplicacao", "sequencia",
               "comparacao", "silogismo")
STYLES = ("direto", "dialogo")


@dataclass
class Task:
    kind: str
    prompt: str
    answer: str
    difficulty: int


def _problem(question: str, style_answer: bool = True) -> str:
    return f"Problema: {question}\nResposta:"


def _build(rng: random.Random, kind: str, difficulty: int) -> Task:
    d = max(0, min(MAX_DIFFICULTY, difficulty))
    scale = 10 ** d
    if kind == "soma":
        top = 9 if d == 0 else 9 * scale
        a, b = rng.randint(2, top), rng.randint(2, top)
        question, answer = f"quanto é {a} mais {b}?", str(a + b)
    elif kind == "subtracao":
        top = 9 if d == 0 else 9 * scale
        a = rng.randint(3, top)
        b = rng.randint(1, max(1, a - 1))
        question, answer = f"quanto é {a} menos {b}?", str(a - b)
    elif kind == "multiplicacao":
        top = 9 if d == 0 else max(9, 9 * scale)
        a, b = rng.randint(2, top), rng.randint(2, 9 if d == 0 else max(9, (9 * scale) // 10 + 9))
        question, answer = f"quanto é {a} vezes {b}?", str(a * b)
    elif kind == "divisao":
        divisor = rng.randint(2, 9)
        q = rng.randint(2, 9 if d == 0 else 9 * scale)
        n = divisor * q
        question, answer = f"quanto é {n} dividido por {divisor}?", str(q)
    elif kind == "duas_etapas":
        name, item = rng.choice(NAMES), rng.choice(ITEMS)
        top = 9 if d == 0 else 9 * scale
        a, b, c = rng.randint(2, top), rng.randint(2, top), rng.randint(2, 3 if d == 0 else 9)
        question = (f"{name} juntou {a} {item} de manhã e {b} à tarde. "
                    f"Depois multiplicou o total por {c} numa feira de "
                    f"trocas. Com quantos {item} ficou?")
        answer = str((a + b) * c)
    elif kind == "tres_etapas":
        name, item = rng.choice(NAMES), rng.choice(ITEMS)
        a, b = rng.randint(2, 5 if d == 0 else 9 * min(scale, 100)), rng.randint(2, 5 if d == 0 else 9)
        total = a * b
        c = rng.randint(1, max(1, total - 1))
        question = (f"{name} comprou {a} caixas com {b} {item} em cada "
                    f"uma e deu {c} {item} para um amigo. Com quantos "
                    f"{item} ficou?")
        answer = str(total - c)
    elif kind == "sequencia":
        start, step = rng.randint(1, 9 if d == 0 else 9 * scale), rng.randint(2, 5 if d == 0 else 12)
        seq = [start + step * j for j in range(4)]
        question = ("qual é o próximo número da sequência "
                    + ", ".join(map(str, seq)) + "?")
        answer = str(seq[-1] + step)
    elif kind == "sequencia_geometrica":
        start, ratio = rng.randint(1, 5 if d == 0 else 9), rng.randint(2, 3 if d == 0 else 4)
        seq = [start * ratio ** j for j in range(4)]
        question = ("qual é o próximo número da sequência "
                    + ", ".join(map(str, seq)) + "?")
        answer = str(seq[-1] * ratio)
    elif kind == "comparacao":
        top = 9 if d == 0 else 100 * scale
        a, b = rng.sample(range(1 if d == 0 else 10, top), 2)
        question, answer = f"entre {a} e {b}, qual é o maior?", str(max(a, b))
    elif kind == "parenteses":
        top = 5 if d == 0 else 9 * scale
        a, b = rng.randint(2, top), rng.randint(2, top)
        c = rng.randint(2, 3 if d == 0 else 9)
        question, answer = f"quanto é ({a} + {b}) vezes {c}?", str((a + b) * c)
    elif kind == "silogismo":
        plural, singular, cat_plural, cat_singular = rng.choice(GROUPS)
        other = rng.choice([g[3] for g in GROUPS if g[3] != cat_singular])
        name = rng.choice(NAMES)
        question = (f"todos os {plural} são {cat_plural}. {name} é um "
                    f"dos {plural}. {name} é {cat_singular} ou {other}?")
        answer = cat_singular
    else:
        raise ValueError(f"tipo desconhecido: {kind}")
    return Task(kind, _problem(question), answer, d)


def make_task(rng: random.Random, difficulty: int = 1) -> Task:
    pool = ENTRY_KINDS if difficulty <= 0 else KINDS
    return _build(rng, rng.choice(pool), difficulty)


def make_tasks(rng: random.Random, difficulty: int = 1, count: int = 40) -> list[Task]:
    """Distribui os problemas entre os tipos disponíveis, sem viés."""
    pool = list(ENTRY_KINDS if difficulty <= 0 else KINDS)
    rng.shuffle(pool)
    return [_build(rng, pool[i % len(pool)], difficulty) for i in range(count)]


FEW_SHOT = (
    "Problema: quanto é 2 mais 3?\nResposta: 5\n"
    "Problema: entre 4 e 7, qual é o maior?\nResposta: 7\n"
    "Problema: qual é o próximo número da sequência 1, 3, 5, 7?\n"
    "Resposta: 9\n"
)

DIALOGUE_FEW_SHOT = (
    "Usuário: Problema: quanto é 2 mais 3?\nMaria: 5\n"
    "Usuário: Problema: entre 4 e 7, qual é o maior?\nMaria: 7\n"
    "Usuário: Problema: qual é o próximo número da sequência "
    "1, 3, 5, 7?\nMaria: 9\n"
)


def few_shot(style: str = "direto") -> str:
    if style == "dialogo":
        return DIALOGUE_FEW_SHOT
    if style == "direto":
        return FEW_SHOT
    raise ValueError(f"formato desconhecido: {style}")


def task_prompt(task: Task, style: str = "direto") -> str:
    if style == "direto":
        return task.prompt
    if style == "dialogo":
        question = task.prompt
        if question.startswith("Problema: "):
            question = question[len("Problema: "):]
        if question.endswith("\nResposta:"):
            question = question[:-len("\nResposta:")]
        return f"Usuário: Problema: {question}\nMaria:"
    raise ValueError(f"formato desconhecido: {style}")


def trace_text(task: Task, answer_line: str, style: str = "direto") -> str:
    prompt = few_shot(style) + task_prompt(task, style)
    return prompt + " " + answer_line.strip() + "\n"


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in folded if not unicodedata.combining(ch)).lower()


def extract_answer(text: str) -> str | None:
    """Resposta direta na primeira linha: número ou primeira palavra útil."""
    first_line = text.strip().split("\n")[0]
    first_line = re.sub(r"^\s*(?:Resposta|Maria|Usuário)\s*:\s*", "",
                        first_line, flags=re.IGNORECASE)
    numbers = re.findall(r"-?\d+", first_line)
    if numbers:
        return numbers[0]
    words = re.findall(r"[A-Za-zÀ-ÿ]+", first_line)
    ignored = {"o", "a", "os", "as", "um", "uma", "ele", "ela", "e", "é",
               "sao", "são", "de", "do", "da", "que", "portanto", "logo",
               "resposta", "maria", "entao", "então"}
    for word in words:
        if _normalize(word) not in ignored:
            return word
    return None


def verify(task: Task, attempt: str) -> bool:
    found = extract_answer(attempt)
    if found is None:
        return False
    return _normalize(found) == _normalize(task.answer)


def adapt_difficulty(difficulty: int, success_rate: float) -> int:
    """Zona de desenvolvimento proximal: sobe quando acerta muito,
    desce quando quase nunca acerta. Aprende na fronteira do que sabe."""
    if success_rate > 0.7 and difficulty < MAX_DIFFICULTY:
        return difficulty + 1
    if success_rate < 0.2 and difficulty > 0:
        return difficulty - 1
    return difficulty
