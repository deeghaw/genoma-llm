"""Currículo de raciocínio: aula, não prova.

Exercícios gerados por regra com gabarito e passo a passo, em formatos
diferentes dos da prova (reasoning.py). A prova nunca entra no treino;
o currículo é o material de estudo que ensina as operações que a
prova depois mede em questões novas.
"""
from __future__ import annotations

import random

NAMES = ["Ana", "Bruno", "Clara", "Diego", "Elisa", "Fabio", "Gabi", "Heitor"]
OBJECTS = ["maçãs", "livros", "bolinhas", "figurinhas", "lápis", "moedas"]
GROUPS = [("gatos", "mamíferos"), ("pardais", "aves"), ("salmões", "peixes"),
          ("carvalhos", "plantas"), ("formigas", "insetos"),
          ("cachorros", "mamíferos"), ("tubarões", "peixes"),
          ("borboletas", "insetos")]


def make_exercises(seed: int = 99, count: int = 20000) -> str:
    rng = random.Random(seed)
    lines: list[str] = []
    for i in range(count):
        kind = i % 5
        if kind == 0:  # soma com decomposição
            a, b = rng.randint(11, 989), rng.randint(11, 989)
            lines.append(
                f"Exercício: {a} + {b} = ? Pensando: {a} + {b - b % 10} = "
                f"{a + b - b % 10}, depois + {b % 10} = {a + b}. "
                f"Resposta: {a + b}.")
        elif kind == 1:  # problema de duas etapas em história
            name, obj = rng.choice(NAMES), rng.choice(OBJECTS)
            a, b, c = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 9)
            lines.append(
                f"{name} tinha {a} {obj} e ganhou {b}. Depois multiplicou "
                f"tudo por {c} numa troca. Primeiro somamos: {a} + {b} = "
                f"{a + b}. Depois multiplicamos: {a + b} x {c} = "
                f"{(a + b) * c}. {name} ficou com {(a + b) * c} {obj}.")
        elif kind == 2:  # sequência explicada
            start, step = rng.randint(1, 50), rng.randint(2, 12)
            seq = [start + step * j for j in range(5)]
            lines.append(
                "Sequência: " + ", ".join(map(str, seq)) +
                f". Cada termo soma {step} ao anterior, então o próximo é "
                f"{seq[-1]} + {step} = {seq[-1] + step}.")
        elif kind == 3:  # comparação com justificativa
            a, b = rng.sample(range(10, 1000), 2)
            bigger = max(a, b)
            lines.append(
                f"Comparando {a} e {b}: o maior é {bigger}, porque "
                f"{bigger} - {min(a, b)} = {abs(a - b)}, um número positivo.")
        else:  # silogismo em texto corrido
            group, category = rng.choice(GROUPS)
            name = rng.choice(NAMES)
            singular = category[:-1] if category.endswith("s") else category
            lines.append(
                f"Todos os {group} são {category}. {name} é um dos {group}. "
                f"Portanto, {name} é {singular}. A conclusão segue das "
                f"premissas: se todo {group[:-1]} é {singular} e {name} é "
                f"{group[:-1]}, então {name} é {singular}.")
    rng.shuffle(lines)
    return "\n".join(lines) + "\n"
