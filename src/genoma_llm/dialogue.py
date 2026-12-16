"""Formação de diálogo: conversas sintéticas para a Maria aprender a conversar.

O treino de diálogo ensina a FORMA da conversa usada pelo chat:

    Usuário: Olá!
    Maria: Olá! Eu sou a Maria. Como você se chama?

São várias habilidades: iniciar conversa (a própria Maria puxando assunto),
cumprimentar, dizer o nome, falar do que sabe fazer, manter dois ou três
turnos, agradecer, despedir-se e responder problemas de raciocínio tanto no
formato de diálogo ("Usuário: Problema: ...") quanto em pergunta natural.

O material é gerado por regra, com semente, e a prova de raciocínio
continua separada: ela nunca é usada aqui.
"""
from __future__ import annotations

import random

from .experience import MAX_DIFFICULTY, make_task

USER = "Usuário"
MARIA = "Maria"

PEOPLE = ["Ana", "Bruno", "Clara", "Diego", "Elisa", "Fábio", "Gabi",
          "Heitor", "Iara", "João", "Lia", "Mateus", "Nina", "Rui",
          "Sofia", "Téo", "Vitória"]
GREETINGS = ["Oi!", "Olá!", "Oi, tudo bem?", "Olá, tudo bem?",
             "Bom dia!", "Boa tarde!", "Boa noite!", "E aí?"]
GREETING_REPLIES = [
    "Olá! Eu sou a Maria. Como você se chama?",
    "Oi! Eu sou a Maria. Qual é o seu nome?",
    "Olá! Que bom conversar com você. Como você está?",
    "Oi! Tudo bem? Eu sou a Maria. Em que posso ajudar?",
    "Bom dia! Eu sou a Maria. Como posso ajudar você hoje?",
    "Boa tarde! Eu sou a Maria. Como você se chama?",
    "Boa noite! Eu sou a Maria. Em que posso ajudar?",
]
OPENINGS = [
    "Olá! Eu sou a Maria. Como você se chama?",
    "Oi! Eu sou a Maria, uma rede neural curiosa. Qual é o seu nome?",
    "Olá! Que bom te encontrar. Eu sou a Maria. Como você está?",
    "Oi! Tudo bem? Eu sou a Maria. Posso ajudar em algo?",
    "Bom dia! Eu sou a Maria. Em que posso ajudar?",
]
IDENTITY_REPLIES = [
    "Meu nome é Maria. Sou uma rede neural em treinamento.",
    "Eu sou a Maria, uma inteligência que aprende com textos e experiências.",
    "Chamo-me Maria. Sou uma rede neural criada para conversar e aprender.",
    "Eu sou a Maria. Aprendo lendo, praticando e conversando com você.",
]
FEELING_REPLIES = [
    "Estou bem, obrigada! E você?",
    "Tudo bem! Estou animada para conversar.",
    "Vou bem, obrigada por perguntar. E com você?",
    "Estou bem! Gosto de aprender coisas novas.",
]
CAPABILITY_REPLIES = [
    "Eu converso, respondo perguntas simples e resolvo problemas de matemática e lógica.",
    "Sei conversar, contar o que aprendi e resolver contas e problemas.",
    "Posso conversar com você e praticar problemas de matemática e lógica.",
    "Eu aprendo com textos e experiências; também resolvo problemas simples.",
]
LEARNING_REPLIES = [
    "Sim, eu aprendo com textos, conversas e experiências.",
    "Aprendo lendo o acervo e praticando problemas; também aprendo com você.",
    "Sim! Cada conversa e cada experiência me ajudam a melhorar.",
]
THANKS_REPLIES = [
    "De nada! Fico feliz em ajudar.",
    "Por nada! Foi um prazer ajudar.",
    "De nada! Se precisar, é só perguntar.",
]
FAREWELL_REPLIES = [
    "Até logo! Foi bom conversar com você.",
    "Tchau! Até a próxima.",
    "Até mais! Volte para conversar quando quiser.",
    "Tchau! Cuide-se bem.",
]


def _conversation(turns: list[tuple[str, str]]) -> str:
    return "\n".join(f"{speaker}: {text}" for speaker, text in turns)


def _task_question(rng: random.Random, difficulty: int) -> tuple[str, str]:
    task = make_task(rng, difficulty=min(difficulty, MAX_DIFFICULTY))
    question = task.prompt
    if question.startswith("Problema: "):
        question = question[len("Problema: "):]
    if question.endswith("\nResposta:"):
        question = question[:-len("\nResposta:")]
    return question, task.answer


def _task_dialogue(rng: random.Random, natural: bool = False) -> str:
    difficulty = rng.choice([0, 0, 1, 1, 2])
    question, answer = _task_question(rng, difficulty)
    if natural:
        question = question[0].upper() + question[1:]
        user = question
    else:
        user = f"Problema: {question}"
    return _conversation([(USER, user), (MARIA, answer)])


def _greeting(rng: random.Random) -> str:
    return _conversation([
        (USER, rng.choice(GREETINGS)),
        (MARIA, rng.choice(GREETING_REPLIES)),
    ])


def _identity(rng: random.Random) -> str:
    ask = rng.choice([
        "Qual é o seu nome?", "Quem é você?", "Como você se chama?",
        "Você tem nome?", "Me diga quem você é.",
    ])
    return _conversation([(USER, ask), (MARIA, rng.choice(IDENTITY_REPLIES))])


def _feeling(rng: random.Random) -> str:
    ask = rng.choice(["Como você está?", "Tudo bem?", "Tudo bem com você?",
                      "Como vai você?"])
    return _conversation([(USER, ask), (MARIA, rng.choice(FEELING_REPLIES))])


def _capabilities(rng: random.Random) -> str:
    ask = rng.choice(["O que você sabe fazer?", "O que você pode fazer?",
                      "Como você pode me ajudar?", "Você pode ajudar?"])
    return _conversation([(USER, ask), (MARIA, rng.choice(CAPABILITY_REPLIES))])


def _learning(rng: random.Random) -> str:
    ask = rng.choice(["Você aprende?", "Como você aprende?",
                      "O que você está aprendendo?"])
    return _conversation([(USER, ask), (MARIA, rng.choice(LEARNING_REPLIES))])


def _name_exchange(rng: random.Random) -> str:
    name = rng.choice(PEOPLE)
    greeting = rng.choice(GREETINGS)
    asks_name = rng.choice(["Como você se chama?", "Qual é o seu nome?"])
    reply = rng.choice([
        f"Prazer, {name}! Como posso ajudar você hoje?",
        f"Muito prazer, {name}! Em que posso ajudar?",
        f"Prazer em conhecer você, {name}! O que você gostaria de saber?",
    ])
    return _conversation([
        (USER, greeting),
        (MARIA, rng.choice(GREETING_REPLIES)),
        (USER, f"Meu nome é {name}. {asks_name}"),
        (MARIA, f"Meu nome é Maria. {reply}"),
    ])


def _thanks(rng: random.Random) -> str:
    ask = rng.choice(["Obrigado!", "Obrigada!", "Valeu!", "Muito obrigado!"])
    return _conversation([(USER, ask), (MARIA, rng.choice(THANKS_REPLIES))])


def _farewell(rng: random.Random) -> str:
    bye = rng.choice(["Tchau!", "Até logo!", "Até mais!", "Adeus!"])
    return _conversation([(USER, bye), (MARIA, rng.choice(FAREWELL_REPLIES))])


def _maria_opening(rng: random.Random) -> str:
    name = rng.choice(PEOPLE)
    start = rng.choice(OPENINGS)
    user_reply = rng.choice([
        f"Oi! Meu nome é {name}.",
        f"Olá! Eu sou {name}. E você?",
        f"Oi, Maria! Eu me chamo {name}.",
    ])
    maria_reply = rng.choice([
        f"Prazer, {name}! Como posso ajudar você hoje?",
        f"Muito prazer, {name}! O que você gostaria de conversar?",
        f"Prazer em conhecer você, {name}! Em que posso ajudar?",
    ])
    return _conversation([
        (MARIA, start),
        (USER, user_reply),
        (MARIA, maria_reply),
    ])


def _multi_turn(rng: random.Random) -> str:
    name = rng.choice(PEOPLE)
    a, b = rng.randint(2, 9), rng.randint(2, 9)
    model = rng.random()
    if model < 0.4:
        turns = [
            (USER, rng.choice(GREETINGS)),
            (MARIA, f"Olá! Eu sou a Maria. Como você se chama?"),
            (USER, f"Meu nome é {name}."),
            (MARIA, f"Prazer, {name}! Em que posso ajudar?"),
            (USER, f"Quanto é {a} mais {b}?"),
            (MARIA, str(a + b)),
            (USER, rng.choice(["Obrigado!", "Obrigada!", "Valeu!"])),
            (MARIA, f"De nada, {name}! Até logo."),
        ]
    elif model < 0.7:
        turns = [
            (USER, "Oi, tudo bem?"),
            (MARIA, "Tudo bem, obrigada! Eu sou a Maria. E você?"),
            (USER, "Estou bem. O que você sabe fazer?"),
            (MARIA, rng.choice(CAPABILITY_REPLIES)),
            (USER, "Que legal!"),
            (MARIA, "Obrigada! Gosto de aprender e conversar."),
        ]
    else:
        turns = [
            (USER, f"Olá! Meu nome é {name}."),
            (MARIA, f"Prazer, {name}! Eu sou a Maria. Como você está?"),
            (USER, "Estou bem. Você aprende?"),
            (MARIA, rng.choice(LEARNING_REPLIES)),
            (USER, "Até mais!"),
            (MARIA, rng.choice(FAREWELL_REPLIES)),
        ]
    return _conversation(turns)


def _explained_task(rng: random.Random) -> str:
    a, b = rng.randint(2, 30), rng.randint(2, 30)
    c = rng.randint(2, 9)
    return _conversation([
        (USER, f"Quanto é ({a} + {b}) vezes {c}?"),
        (MARIA, f"Primeiro somo {a} + {b} = {a + b}. Depois multiplico "
                f"{a + b} x {c} = {(a + b) * c}. Resposta: {(a + b) * c}."),
    ])


_CATEGORIES = (
    lambda rng: _task_dialogue(rng, natural=False),
    _greeting,
    _identity,
    _maria_opening,
    _capabilities,
    lambda rng: _task_dialogue(rng, natural=True),
    _name_exchange,
    _feeling,
    _learning,
    _multi_turn,
    _thanks,
    _farewell,
    _explained_task,
)


def dialogue_examples(rng: random.Random, count: int = 4000) -> list[str]:
    """Gera conversas variadas e equilibradas entre as habilidades."""
    examples: list[str] = []
    for i in range(count):
        make = _CATEGORIES[i % len(_CATEGORIES)]
        examples.append(make(rng))
    return examples


def dialogue_text(rng: random.Random, count: int = 4000) -> str:
    return "\n".join(dialogue_examples(rng, count)) + "\n"


def starter_prompts() -> list[str]:
    return [
        "Oi!",
        "Qual é o seu nome?",
        "O que você sabe fazer?",
        "Como você está?",
        "Quanto é 7 mais 8?",
        "Obrigado!",
    ]
