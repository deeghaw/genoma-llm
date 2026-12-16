"""Currículo de raciocínio: aula, não prova.

Exercícios gerados por regra com gabarito e passo a passo, em formatos
diferentes dos da prova (reasoning.py). A prova nunca entra no treino;
o currículo é o material de estudo que ensina as operações que a
prova depois mede em questões novas.

O currículo cobre aritmética (soma, subtração, multiplicação, divisão),
ordem de operações com parênteses, problemas de duas e três etapas,
sequências aritméticas e geométricas, comparação, porcentagem simples e
silogismos — com explicação passo a passo em linguagem natural.
"""
from __future__ import annotations

import random

NAMES = ["Ana", "Bruno", "Clara", "Diego", "Elisa", "Fábio", "Gabi",
         "Heitor", "Iara", "João", "Lia", "Mateus", "Nina", "Otávio",
         "Paula", "Rui", "Sofia", "Téo", "Vitória", "Caio"]
OBJECTS = ["maçãs", "livros", "bolinhas", "figurinhas", "lápis",
           "moedas", "pedras", "sementes", "conchas", "cartas", "botões",
           "canetas", "figos", "selos", "tampinhas"]
# (plural, singular, categoria plural, categoria singular)
GROUPS = [
    ("gatos", "gato", "mamíferos", "mamífero"),
    ("cachorros", "cachorro", "mamíferos", "mamífero"),
    ("pardais", "pardal", "aves", "ave"),
    ("corujas", "coruja", "aves", "ave"),
    ("salmões", "salmão", "peixes", "peixe"),
    ("tubarões", "tubarão", "peixes", "peixe"),
    ("carvalhos", "carvalho", "plantas", "planta"),
    ("roseiras", "roseira", "plantas", "planta"),
    ("formigas", "formiga", "insetos", "inseto"),
    ("borboletas", "borboleta", "insetos", "inseto"),
]

KINDS = (
    "adicao_decomposicao",
    "subtracao_decomposicao",
    "multiplicacao_distributiva",
    "divisao_verificacao",
    "parenteses_ordem",
    "duas_etapas_historia",
    "tres_etapas_historia",
    "sequencia_aritmetica",
    "sequencia_geometrica",
    "comparacao_justificada",
    "porcentagem_simples",
    "silogismo",
)


def exercise_kinds() -> tuple[str, ...]:
    return KINDS


def _adicao(rng: random.Random) -> str:
    a, b = rng.randint(11, 989), rng.randint(11, 989)
    dezena = b - b % 10
    unidade = b % 10
    return (f"Exercício: {a} + {b} = ? Pensando: {a} + {dezena} = "
            f"{a + dezena}, depois + {unidade} = {a + b}. "
            f"Resposta: {a + b}.")


def _subtracao(rng: random.Random) -> str:
    a = rng.randint(20, 999)
    b = rng.randint(11, a - 1)
    dezena = b - b % 10
    unidade = b % 10
    parcial = a - dezena
    return (f"Exercício: {a} - {b} = ? Pensando: {a} - {dezena} = "
            f"{parcial}, depois {parcial} - {unidade} = {a - b}. "
            f"Resposta: {a - b}.")


def _multiplicacao(rng: random.Random) -> str:
    a, b = rng.randint(2, 99), rng.randint(11, 99)
    dezena = b - b % 10
    unidade = b % 10
    parte_dezena = a * dezena
    parte_unidade = a * unidade
    return (f"Exercício: {a} x {b} = ? Pensando: {b} = {dezena} + "
            f"{unidade}; {a} x {dezena} = {parte_dezena} e {a} x "
            f"{unidade} = {parte_unidade}; somando, {parte_dezena} + "
            f"{parte_unidade} = {a * b}. Resposta: {a * b}.")


def _divisao(rng: random.Random) -> str:
    d = rng.randint(2, 12)
    q = rng.randint(2, 60)
    n = d * q
    return (f"Exercício: quanto é {n} dividido por {d}? Pensando: "
            f"procuramos o número que multiplicado por {d} dá {n}; "
            f"{q} x {d} = {n}, então {n} ÷ {d} = {q}. "
            f"Resposta: {q}.")


def _parenteses(rng: random.Random) -> str:
    a, b, c = rng.randint(2, 40), rng.randint(2, 40), rng.randint(2, 9)
    soma = a + b
    return (f"Exercício: quanto é ({a} + {b}) x {c}? Pensando: primeiro "
            f"resolvemos os parênteses: {a} + {b} = {soma}; depois "
            f"multiplicamos: {soma} x {c} = {soma * c}. "
            f"Resposta: {soma * c}.")


def _duas_etapas(rng: random.Random) -> str:
    name, obj = rng.choice(NAMES), rng.choice(OBJECTS)
    a, b, c = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 9)
    total = a + b
    return (f"{name} tinha {a} {obj} e ganhou {b}. Depois multiplicou "
            f"tudo por {c} numa troca. Primeiro somamos: {a} + {b} = "
            f"{total}. Depois multiplicamos: {total} x {c} = "
            f"{total * c}. {name} ficou com {total * c} {obj}. "
            f"Resposta: {total * c}.")


def _tres_etapas(rng: random.Random) -> str:
    name, obj = rng.choice(NAMES), rng.choice(OBJECTS)
    a, b = rng.randint(2, 12), rng.randint(2, 15)
    produto = a * b
    c = rng.randint(1, max(1, produto - 1))
    return (f"{name} comprou {a} caixas com {b} {obj} em cada uma e "
            f"deu {c} {obj} para um amigo. Primeiro multiplicamos: "
            f"{a} x {b} = {produto}. Depois subtraímos: {produto} - "
            f"{c} = {produto - c}. {name} ficou com {produto - c} "
            f"{obj}. Resposta: {produto - c}.")


def _sequencia_aritmetica(rng: random.Random) -> str:
    start, step = rng.randint(1, 60), rng.randint(2, 15)
    seq = [start + step * j for j in range(5)]
    return ("Sequência: " + ", ".join(map(str, seq)) +
            f". Cada termo soma {step} ao anterior, então o próximo é "
            f"{seq[-1]} + {step} = {seq[-1] + step}. "
            f"Resposta: {seq[-1] + step}.")


def _sequencia_geometrica(rng: random.Random) -> str:
    start, ratio = rng.randint(1, 6), rng.randint(2, 4)
    seq = [start * ratio ** j for j in range(4)]
    return ("Sequência: " + ", ".join(map(str, seq)) +
            f". Cada termo é multiplicado por {ratio}; assim o próximo "
            f"é {seq[-1]} x {ratio} = {seq[-1] * ratio}. "
            f"Resposta: {seq[-1] * ratio}.")


def _comparacao(rng: random.Random) -> str:
    a, b = rng.sample(range(10, 1000), 2)
    bigger, smaller = max(a, b), min(a, b)
    return (f"Comparando {a} e {b}: o maior é {bigger}, porque "
            f"{bigger} - {smaller} = {bigger - smaller}, um número "
            f"positivo. Resposta: {bigger}.")


def _porcentagem(rng: random.Random) -> str:
    dezena = rng.randint(2, 99)
    n = dezena * 10
    return (f"Exercício: quanto é 10% de {n}? Pensando: 10% é o mesmo "
            f"que dividir por 10; {n} ÷ 10 = {dezena}. "
            f"Resposta: {dezena}.")


def _silogismo(rng: random.Random) -> str:
    plural, singular, cat_plural, cat_singular = rng.choice(GROUPS)
    name = rng.choice(NAMES)
    return (f"Todos os {plural} são {cat_plural}. {name} é um dos "
            f"{plural}. Portanto, {name} é {cat_singular}. A conclusão "
            f"segue das premissas: se todo {singular} é {cat_singular} "
            f"e {name} é um {singular}, então {name} é {cat_singular}. "
            f"Resposta: {cat_singular}.")


_GENERATORS = {
    "adicao_decomposicao": _adicao,
    "subtracao_decomposicao": _subtracao,
    "multiplicacao_distributiva": _multiplicacao,
    "divisao_verificacao": _divisao,
    "parenteses_ordem": _parenteses,
    "duas_etapas_historia": _duas_etapas,
    "tres_etapas_historia": _tres_etapas,
    "sequencia_aritmetica": _sequencia_aritmetica,
    "sequencia_geometrica": _sequencia_geometrica,
    "comparacao_justificada": _comparacao,
    "porcentagem_simples": _porcentagem,
    "silogismo": _silogismo,
}


def make_exercise(rng: random.Random, kind: str) -> str:
    return _GENERATORS[kind](rng)


def make_exercises(seed: int = 99, count: int = 20000) -> str:
    rng = random.Random(seed)
    lines: list[str] = []
    for i in range(count):
        kind = KINDS[i % len(KINDS)]
        lines.append(make_exercise(rng, kind))
    rng.shuffle(lines)
    return "\n".join(lines) + "\n"
