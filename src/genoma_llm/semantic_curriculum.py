"""Currículo semântico grounded para SFT do transformer da Maria.

Gera diálogos no formato usado pelo chat (`Usuário: ... / Maria: ...`)
diretamente a partir da ontologia e do agente semântico. O objetivo é ensinar a superfície linguística (perguntas, respostas,
negação, correção, memória) sem adicionar parâmetros ao transformer.
Treino e validação têm exemplos de diálogo distintos e conceitos fictícios
separados. O SFT também remove turnos reservados do benchmark, que usa
conceitos fictícios e paráfrases inéditos.
"""
from __future__ import annotations

import random
import re

from .semantic_agent import SemanticAgent
from .semantic_memory import build_seed_memory
from .semantic_text import cap_first, fold

USER = "Usuário"
MARIA = "Maria"

CURRICULUM_INVENTED = {
    "train": [
        ("zorbo", "mamífero"),
        ("flingo", "ave"),
        ("blico", "peixe"),
        ("tropo", "inseto"),
    ],
    "val": [
        ("vruno", "réptil"),
        ("dralgo", "anfíbio"),
        ("plimo", "árvore"),
        ("sombro", "veículo"),
    ],
}

TEMPLATES = {
    "train": {
        "definition": [
            "O que é {s}?",
            "O que é um {s}?",
            "O que é uma {s}?",
            "Me fale sobre {s}.",
            "Explique o que é {s}.",
        ],
        "is_a_pos": [
            "{s} é um {o}?",
            "{s} é {o}?",
            "O {s} é um {o}?",
            "A {s} é uma {o}?",
            "Todo {s} é um {o}?",
            "{s} pertence ao grupo dos {o}?",
        ],
        "is_a_neg": [
            "{s} é um {o}?",
            "{s} é {o}?",
            "O {s} é um tipo de {o}?",
            "A {s} é uma {o}?",
            "Todo {s} é {o}?",
        ],
        "trait_pos": [
            "{s} tem {o}?",
            "O {s} tem {o}?",
            "{s} possui {o}?",
            "{s} pode {v}?",
            "{s} consegue {v}?",
            "{s} vive em {o}?",
            "{s} come {o}?",
            "{s} produz {o}?",
            "{s} {v}?",
        ],
        "trait_neg": [
            "{s} tem {o}?",
            "{s} possui {o}?",
            "{s} pode {v}?",
            "{s} consegue {v}?",
            "{s} vive em {o}?",
            "{s} {v}?",
        ],
        "trait_list": [
            "O que {s} tem?",
            "O que {s} possui?",
            "O que {s} pode fazer?",
            "O que {s} consegue fazer?",
            "Onde {s} vive?",
            "O que {s} come?",
            "O que {s} produz?",
        ],
        "opposite": [
            "O que é o oposto de {s}?",
            "Qual é o oposto de {s}?",
        ],
        "opposite_check": [
            "{s} é o oposto de {o}?",
            "A {s} é o oposto de {o}?",
            "{s} é o contrário de {o}?",
        ],
        "common": [
            "O que {a} e {b} têm em comum?",
            "O que {a} e {b} possuem em comum?",
            "Em que {a} e {b} se parecem?",
        ],
        "which": [
            "Qual destes é um {o}: {items}?",
            "Qual destes tem {o}: {items}?",
            "Qual destes pode {v}: {items}?",
            "Quais destes têm {o}: {items}?",
        ],
        "identify": [
            "Qual {kind} tem {o1} e pode {o2}?",
            "Que {kind} possui {o1} e {o2}?",
            "Qual {kind} tem {o1} e {o2}?",
        ],
        "analogy": [
            "{a} está para {b} assim como {c} está para o quê?",
            "{a} está para {b} assim como {c} está para quê?",
        ],
        "relation_between": [
            "Qual a relação entre {a} e {b}?",
            "Como {a} se relaciona com {b}?",
        ],
        "both": [
            "O {a} e o {b} são {o}?",
            "{a} e {b} têm {o}?",
            "{a} e {b} podem {o}?",
            "O {a} e {b} são ambos {o}?",
        ],
        "context_name_set": [
            "Meu nome é {name}.",
            "Oi, meu nome é {name}.",
            "Eu me chamo {name}.",
            "Pode me chamar de {name}.",
        ],
        "context_name_ask": [
            "Qual é o meu nome?",
            "Como eu me chamo?",
            "Qual nome eu falei?",
            "Você lembra o meu nome?",
        ],
        "context_prev_ask": [
            "O que eu perguntei antes?",
            "Qual foi minha última pergunta?",
            "O que eu acabei de falar?",
        ],
        "context_topic_ask": [
            "Do que estávamos falando?",
            "Sobre o que conversamos?",
            "Qual era o assunto?",
        ],
        "challenge": [
            "Tem certeza?",
            "Você tem certeza?",
            "Confirma isso?",
            "É mesmo?",
        ],
        "autocorrect_repeat": [
            "Repita sua resposta.",
            "Pode repetir?",
        ],
        "autocorrect_review": [
            "Corrija sua resposta.",
            "Revise o que você disse.",
            "Verifique sua resposta.",
            "Reformule isso.",
        ],
        "correction_prefix": [
            "Na verdade, {fact}",
            "Corrigindo: {fact}",
            "Não, {fact}",
            "Na verdade {fact}",
        ],
        "assert": [
            "{fact}",
            "Considere que {fact}",
            "Saiba que {fact}",
        ],
        "invented_q": [
            "{s} tem {t}?",
            "{s} é um {o}?",
            "{s} pode {v}?",
            "{s} é um animal?",
            "O que {s} tem?",
        ],
        "abstain": [
            "O que é {s}?",
            "{s} voa?",
            "O {s} tem penas?",
        ],
        "social_greeting": [
            "Olá!", "Oi!", "Bom dia!", "Boa tarde!", "E aí?",
        ],
        "social_identity": [
            "Quem é você?", "Qual é o seu nome?", "Como você se chama?",
        ],
        "social_caps": [
            "O que você pode fazer?", "O que você sabe fazer?",
            "Quais são suas capacidades?",
        ],
        "social_state": [
            "Como você está?", "Tudo bem?", "Como vai?",
        ],
        "social_thanks": [
            "Obrigado!", "Obrigada!", "Valeu!", "Muito obrigado!",
        ],
        "social_bye": [
            "Tchau!", "Até logo!", "Até mais!", "Adeus!",
        ],
    },
    "val": {
        "definition": [
            "Defina {s}.",
            "Descreva {s}.",
            "Qual é o significado de {s}?",
            "O que significa {s}?",
            "O que quer dizer {s}?",
        ],
        "is_a_pos": [
            "É verdade que {s} é um {o}?",
            "Confirma que {s} é {o}?",
            "Posso dizer que {s} é um {o}?",
            "{s} faz parte dos {o}?",
        ],
        "is_a_neg": [
            "É verdade que {s} é um {o}?",
            "{s} faz parte dos {o}?",
            "Posso dizer que {s} é {o}?",
        ],
        "trait_pos": [
            "É verdade que {s} tem {o}?",
            "{s} costuma ter {o}?",
            "Confirma que {s} {v}?",
            "Me diga se {s} pode {v}.",
            "É verdade que {s} vive em {o}?",
        ],
        "trait_neg": [
            "É verdade que {s} tem {o}?",
            "Confirma que {s} {v}?",
            "{s} vive em {o}?",
        ],
        "trait_list": [
            "Quais são os {o} de {s}?",
            "Me diga o que {s} tem.",
            "Me diga o que {s} pode fazer.",
            "Onde é que {s} vive?",
        ],
        "opposite": [
            "Qual é o contrário de {s}?",
            "Me diga o oposto de {s}.",
        ],
        "opposite_check": [
            "É verdade que {s} é o oposto de {o}?",
            "Confirma que {s} é o contrário de {o}?",
        ],
        "common": [
            "Cite o que {a} e {b} têm em comum.",
            "Quais características {a} e {b} compartilham?",
        ],
        "which": [
            "Entre {items}, qual é um {o}?",
            "Entre {items}, qual tem {o}?",
            "Entre {items}, quais podem {v}?",
            "Entre {items}, qual possui {o}?",
        ],
        "identify": [
            "Que tipo de {kind} possui {o1} e {o2}?",
            "Qual é o {kind} que tem {o1} e pode {o2}?",
            "Me diga um {kind} que tem {o1} e {o2}.",
        ],
        "analogy": [
            "Complete: {a} está para {b} assim como {c} está para o quê?",
            "Se {a} está para {b}, {c} está para o quê?",
        ],
        "relation_between": [
            "O que {a} tem a ver com {b}?",
            "Explique a relação entre {a} e {b}.",
        ],
        "both": [
            "É verdade que {a} e {b} são {o}?",
            "Confirma que {a} e {b} têm {o}?",
            "Tanto {a} quanto {b} podem {o}?",
        ],
        "context_name_set": [
            "Chame-me de {name}.",
            "Meu nome é {name}, prazer.",
            "Sou {name}, pode me chamar assim.",
        ],
        "context_name_ask": [
            "Lembra do meu nome?",
            "Qual era o meu nome mesmo?",
            "Você guardou o meu nome?",
        ],
        "context_prev_ask": [
            "O que foi que eu perguntei?",
            "Qual pergunta eu fiz por último?",
            "Repete o que eu falei.",
        ],
        "context_topic_ask": [
            "Qual é o assunto da conversa?",
            "O que estávamos discutindo?",
            "Sobre o que a gente estava falando?",
        ],
        "challenge": [
            "Você está seguro disso?",
            "Tem certeza absoluta?",
            "Dá para confirmar?",
            "Isso procede?",
        ],
        "autocorrect_repeat": [
            "Repita, por favor.",
            "Pode falar de novo?",
        ],
        "autocorrect_review": [
            "Reveja sua resposta.",
            "Confira o que você respondeu.",
            "Refaça sua resposta.",
            "Pode revisar?",
        ],
        "correction_prefix": [
            "Bom, na verdade {fact}",
            "Desculpe, mas {fact}",
            "Na realidade, {fact}",
        ],
        "assert": [
            "Tenho certeza de que {fact}",
            "Acho que {fact}",
            "E verdade que {fact}",
        ],
        "invented_q": [
            "Me diga se {s} tem {t}.",
            "Confirma que {s} é um {o}?",
            "O {s} consegue {v}?",
            "O {s} é um animal?",
            "Me diga o que {s} tem.",
        ],
        "abstain": [
            "Defina {s}.",
            "O {s} consegue voar?",
            "Me fale sobre {s}.",
        ],
        "social_greeting": [
            "Eae!", "Olá, Maria!", "Bom dia, tudo bem?",
        ],
        "social_identity": [
            "Você é quem?", "Me diga quem você é.", "Qual o seu nome?",
        ],
        "social_caps": [
            "O que você consegue fazer?", "Me diga suas habilidades.",
            "Quais recursos você tem?",
        ],
        "social_state": [
            "Como está se sentindo?", "Você está bem?", "Como vai a vida?",
        ],
        "social_thanks": [
            "Agradeço pela ajuda!", "Muito obrigada!", "Foi muito útil.",
        ],
        "social_bye": [
            "Até a próxima!", "Fique bem!", "Falou!",
        ],
    },
}


def _conversation(turns: list[tuple[str, str]]) -> str:
    return "\n".join(f"{speaker}: {text}" for speaker, text in turns)


def _format_dialogue(pairs: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    for user_text, assistant_text in pairs:
        lines.append(f"{USER}: {user_text}")
        lines.append(f"{MARIA}: {assistant_text}")
    return "\n".join(lines)


def _agent_turns(turns: list[tuple[str, str]]) -> list[tuple[str, str]] | None:
    """Executa os turnos do usuário num agente limpo e coleta as respostas."""
    agent = SemanticAgent()
    history: list[dict] = []
    result: list[tuple[str, str]] = []
    for user_text, _ in turns:
        reply = agent.chat(user_text)
        if not reply.text:
            return None
        result.append((user_text, reply.text))
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply.text})
    return result


def _single_turn(agent: SemanticAgent, question: str) -> str | None:
    reply = agent.chat(question)
    if reply.route == "abstencao":
        return None
    return reply.text


def _display(memory, key: str) -> str:
    return memory.display(key)


def _concept_indef(name: str) -> str:
    from .semantic_agent import _article_indef
    return _article_indef(name)


def _concept_article(name: str) -> str:
    from .semantic_agent import _article_def
    return _article_def(name)


def _fill(template: str, memory, **fields) -> str:
    """Preenche a moldura e concorda artigos definidos/indefinidos."""
    for key, value in list(fields.items()):
        if isinstance(value, str):
            art = _concept_article(value)
            if f"O {{{key}}}" in template and art == "a":
                template = template.replace(f"O {{{key}}}", f"A {{{key}}}")
            elif f"A {{{key}}}" in template and art == "o":
                template = template.replace(f"A {{{key}}}", f"O {{{key}}}")
    text = template.format(**fields)
    for key, value in fields.items():
        if not isinstance(value, str):
            continue
        indef = _concept_indef(value)
        wrong = "uma" if indef == "um" else "um"
        text = re.sub(
            rf"\b{wrong}\s+{re.escape(value)}\b", f"{indef} {value}", text,
            flags=re.IGNORECASE,
        )
    return text


def _invented_dialogues(rng: random.Random, split: str) -> list[str]:
    """Diálogos com conceitos fictícios (introduzidos no contexto)."""
    memory = build_seed_memory()
    dialogues: list[list[tuple[str, str]]] = []
    for name, parent in CURRICULUM_INVENTED[split]:
        parent_display = _display(memory, parent)
        parent_article = _concept_indef(parent_display)
        traits = {
            "mamífero": ("pelo", "penas"),
            "ave": ("penas", "pelo"),
            "peixe": ("escamas", "pelo"),
            "inseto": ("antenas", "pelo"),
            "réptil": ("escamas", "pelo"),
            "anfíbio": ("pele úmida", "pelo"),
            "árvore": ("folhas", "pelo"),
            "veículo": ("rodas", "asas"),
        }[parent]
        positive_trait, negative_trait = traits
        fact = f"{cap_first(name)} é {parent_article} {parent_display}."
        # 1) aprender e perguntar (herança)
        turns = [
            (fact, ""),
            (f"O {name} tem {positive_trait}?", ""),
            (f"O {name} tem {negative_trait}?", ""),
            (f"O {name} é um animal?", ""),
            (f"O que {name} tem?", ""),
        ]
        dialogues.append(turns)
        # 2) correção de crença episódica
        other_parent = "ave" if parent != "ave" else "mamífero"
        other_display = _display(memory, other_parent)
        other_article = _concept_indef(other_display)
        correction_turns = [
            (fact, ""),
            (f"O {name} tem {positive_trait}?", ""),
            (f"Na verdade, {name} é {other_article} {other_display}.", ""),
            (f"O {name} tem {positive_trait}?", ""),
        ]
        dialogues.append(correction_turns)
    # Frases de abstinência com nomes que não existem.
    unknown_names = {
        "train": ["blorpt", "grunfo", "xilofe", "vando"],
        "val": ["trupe", "quimbo", "narfes", "jolpo"],
    }[split]
    templates = TEMPLATES[split]["abstain"]
    for name in unknown_names:
        question = rng.choice(templates).format(s=name)
        dialogues.append([(question, "")])
    output: list[str] = []
    for turns in dialogues:
        resolved = _agent_turns(turns)
        if resolved:
            output.append(_format_dialogue(resolved))
    return output


def _multi_turn_dialogues(rng: random.Random, split: str,
                          people: list[str]) -> list[str]:
    tpl = TEMPLATES[split]
    memory = build_seed_memory()
    dialogues: list[list[tuple[str, str]]] = []

    # Nome + pergunta sobre nome
    for name in people:
        set_line = rng.choice(tpl["context_name_set"]).format(name=name)
        ask_line = rng.choice(tpl["context_name_ask"])
        dialogues.append([(set_line, ""), (ask_line, "")])
        dialogues.append([
            (rng.choice(tpl["social_greeting"]), ""),
            (set_line, ""),
            (ask_line, ""),
        ])

    # Aprender conceito inventado + pronome
    for name, parent in CURRICULUM_INVENTED[split]:
        parent_display = _display(memory, parent)
        article = "um" if parent in {
            "mamífero", "peixe", "inseto", "réptil", "anfíbio", "veículo",
        } else "uma"
        fact = f"{name} é {article} {parent_display}."
        dialogues.append([
            (fact, ""),
            ("Ele é um animal?", ""),
            ("O que ele tem?", ""),
            (f"O {name} tem pelo?", "") if parent != "ave" else
            (f"O {name} tem penas?", ""),
        ])
        dialogues.append([
            (fact, ""),
            ("O que ele tem?", ""),
        ])

    # Perguntas de contexto sobre pergunta anterior e assunto
    seeds = [
        [("O pardal voa?", ""), (rng.choice(tpl["context_prev_ask"]), "")],
        [("O gato é um mamífero?", ""), (rng.choice(tpl["context_topic_ask"]), "")],
        [("O que é uma ave?", ""), (rng.choice(tpl["context_prev_ask"]), "")],
        [("O pinguim voa?", ""), (rng.choice(tpl["context_topic_ask"]), "")],
    ]
    dialogues.extend(seeds)

    # Desafio e autocorreção
    challenges = [
        [("O pinguim voa?", ""), (rng.choice(tpl["challenge"]), "")],
        [("O morcego voa?", ""), (rng.choice(tpl["challenge"]), "")],
        [("O gato é um réptil?", ""), (rng.choice(tpl["challenge"]), "")],
    ]
    dialogues.extend(challenges)
    autocorrect = [
        [("O pardal tem penas?", ""), (rng.choice(tpl["autocorrect_repeat"]), "")],
        [("O gato é um mamífero?", ""), (rng.choice(tpl["autocorrect_review"]), "")],
        [("O sapo vive na água?", ""), (rng.choice(tpl["autocorrect_review"]), "")],
    ]
    dialogues.extend(autocorrect)

    # Elipse: pergunta anterior + "E o X?"
    followup_pairs = [
        ("O pardal voa?", "E o pinguim?"),
        ("O pinguim voa?", "E o pardal?"),
        ("O gato tem penas?", "E o cachorro?"),
        ("O sapo vive na água?", "E o peixe?"),
        ("O que é uma ave?", "E o gato?"),
    ]
    if split == "val":
        followup_pairs = [
            ("O morcego voa?", "E o pinguim?"),
            ("O cachorro late?", "E o gato?"),
            ("O peixe vive na água?", "E o sapo?"),
            ("O que é uma ferramenta?", "E o martelo?"),
        ]
    for first, follow in followup_pairs:
        dialogues.append([(first, ""), (follow, "")])

    # Correção de fato episódico em dois turnos
    for name, parent in CURRICULUM_INVENTED[split]:
        if parent == "ave":
            continue
        dialogues.append([
            (f"{cap_first(name)} é um mamífero.", ""),
            (f"Na verdade, {name} é uma ave.", ""),
            (f"O {name} tem penas?", ""),
        ])

    output: list[str] = []
    for turns in dialogues:
        filled = [(user, answer) for user, answer in turns]
        resolved = _agent_turns(filled)
        if resolved:
            output.append(_format_dialogue(resolved))
    return output


def build_curriculum_pool(split: str = "train", seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    if split not in TEMPLATES:
        raise ValueError("split precisa ser 'train' ou 'val'")
    tpl = TEMPLATES[split]
    memory = build_seed_memory()
    agent = SemanticAgent(memory=memory.clone())
    examples: list[str] = []

    def add_single(question: str, answer: str | None) -> None:
        if answer:
            examples.append(_conversation([(USER, question), (MARIA, answer)]))

    concepts = list(memory.concepts)
    animal_kinds = [
        c for c in memory.list_concepts("animal")
        if c in {"mamifero", "ave", "peixe", "inseto", "reptil", "anfibio"}
    ]

    # Definições
    for key in concepts:
        display = _display(memory, key)
        for template in tpl["definition"]:
            if "{s}" not in template:
                continue
            query = _fill(template, memory, s=display)
            reply = agent.chat(query)
            if reply.route != "abstencao":
                add_single(query, reply.text)
            break

    # Relações is_a positivas (diretas e ancestrais)
    for key in concepts:
        display = _display(memory, key)
        for ancestor in memory.ancestors(key)[1:]:
            obj_display = _display(memory, ancestor)
            if ancestor in {"ser vivo", "objeto", "alimento", "ferramenta"}:
                continue
            for template in tpl["is_a_pos"][:2]:
                if "{s}" not in template:
                    continue
                query = _fill(template, memory, s=display, o=obj_display)
                reply = agent.chat(query)
                if reply.route != "abstencao":
                    add_single(query, reply.text)
                    break

    # Relações is_a negativas (categorias animais erradas)
    for key in concepts:
        kinds = memory.direct_kinds(key)
        if not kinds:
            continue
        display = _display(memory, key)
        for wrong in animal_kinds:
            if memory.is_a(key, wrong) is False:
                for template in tpl["is_a_neg"][:1]:
                    query = _fill(
                        template, memory, s=display, o=_display(memory, wrong))
                    reply = agent.chat(query)
                    if reply.route != "abstencao":
                        add_single(query, reply.text)
                break

    # Traços positivos e negativos herdados
    relation_question = {
        "has": "tem", "does_not_have": "tem", "can": "pode",
        "cannot": "pode", "lives_in": "vive em", "eats": "come",
        "produces": "produz",
    }
    for key in concepts:
        display = _display(memory, key)
        for relation in (
            "has", "does_not_have", "can", "cannot", "lives_in", "eats",
            "produces",
        ):
            for obj in memory.inherited_traits(key, relation):
                obj_display = _display(memory, obj)
                if relation == "can":
                    templates = tpl["trait_pos"]
                    query = None
                    present = {
                        "voar": "voa", "nadar": "nada", "correr": "corre",
                        "latir": "late", "miar": "mia", "cantar": "canta",
                        "pular": "pula", "rastejar": "rasteja",
                        "amamentar": "amamenta", "respirar": "respira",
                    }.get(obj_display)
                    for template in templates:
                        if "{v}" in template:
                            query = _fill(
                                template, memory, s=display, o=obj_display,
                                v=present or obj_display)
                        elif "{o}" in template:
                            query = _fill(
                                template, memory, s=display, o=obj_display)
                        else:
                            continue
                        reply = agent.chat(query)
                        if reply.route != "abstencao":
                            add_single(query, reply.text)
                            break
                elif relation == "cannot":
                    # pergunta positiva que deve ser negada
                    present = {"voar": "voa"}.get(obj_display, obj_display)
                    for template in tpl["trait_neg"]:
                        if "{v}" in template and present:
                            query = _fill(
                                template, memory, s=display, o=obj_display,
                                v=present)
                        elif "{o}" in template:
                            query = _fill(
                                template, memory, s=display, o=obj_display)
                        else:
                            continue
                        reply = agent.chat(query)
                        if reply.route != "abstencao":
                            add_single(query, reply.text)
                            break
                elif relation in {"does_not_have", "does_not_live_in"}:
                    positive = "has" if relation == "does_not_have" else "lives_in"
                    for template in tpl["trait_neg"]:
                        if "{o}" in template:
                            query = _fill(
                                template, memory, s=display, o=obj_display)
                        else:
                            continue
                        reply = agent.chat(query)
                        if reply.route != "abstencao":
                            add_single(query, reply.text)
                            break
                else:
                    for template in tpl["trait_pos"]:
                        if "{v}" in template and relation != "can":
                            continue
                        if "{o}" in template:
                            query = _fill(
                                template, memory, s=display, o=obj_display)
                        else:
                            continue
                        reply = agent.chat(query)
                        if reply.route != "abstencao":
                            add_single(query, reply.text)
                            break

    # Listas de traços
    list_templates = {
        "has": [t for t in tpl["trait_list"] if "tem" in fold(t) or "possui" in fold(t)],
        "can": [t for t in tpl["trait_list"] if "pode" in fold(t) or "consegue" in fold(t)],
        "lives_in": [t for t in tpl["trait_list"] if "onde" in fold(t)],
        "eats": [t for t in tpl["trait_list"] if "come" in fold(t)],
        "produces": [t for t in tpl["trait_list"] if "produz" in fold(t)],
    }
    for key in concepts:
        display = _display(memory, key)
        for relation, templates in list_templates.items():
            if not memory.all_objects(key, relation):
                continue
            for template in templates[:1]:
                query = _fill(template, memory, s=display)
                reply = agent.chat(query)
                if reply.route != "abstencao":
                    add_single(query, reply.text)

    # Opostos
    for key in concepts:
        if not memory.all_objects(key, "opposite_of"):
            continue
        display = _display(memory, key)
        for template in tpl["opposite"]:
            query = _fill(template, memory, s=display)
            reply = agent.chat(query)
            if reply.route != "abstencao":
                add_single(query, reply.text)
                break
        for other in memory.all_objects(key, "opposite_of"):
            for template in tpl["opposite_check"][:1]:
                query = _fill(
                    template, memory, s=display, o=_display(memory, other))
                reply = agent.chat(query)
                if reply.route != "abstencao":
                    add_single(query, reply.text)

    # Composição: em comum
    composition_pairs = [
        ("gato", "cachorro"), ("gato", "leão"), ("pardal", "coruja"),
        ("baleia", "morcego"), ("peixe", "tubarão"), ("sapo", "cobra"),
        ("carro", "bicicleta"), ("martelo", "serrote"),
        ("maçã", "banana"), ("laranja", "maçã"), ("carvalho", "pinheiro"),
        ("gato", "pardal"), ("ave", "peixe"),
    ]
    for a, b in composition_pairs:
        for template in tpl["common"][:1]:
            query = _fill(
                template, memory, a=_display(memory, a), b=_display(memory, b))
            reply = agent.chat(query)
            if reply.route != "abstencao":
                add_single(query, reply.text)
                break
    # val usa segunda moldura para variar
    if split == "val":
        for a, b in composition_pairs[:6]:
            template = tpl["common"][1]
            query = _fill(
                template, memory, a=_display(memory, a), b=_display(memory, b))
            reply = agent.chat(query)
            if reply.route != "abstencao":
                add_single(query, reply.text)

    # Composição: qual destes / entre
    which_sets = [
        ("gato", "pardal", "sapo", "mamifero", "is_a"),
        ("gato", "cachorro", "sapo", "mamifero", "is_a"),
        ("pardal", "sapo", "carro", "asa", "has"),
        ("carro", "bicicleta", "peixe", "roda", "has"),
        ("morcego", "sapo", "carro", "voar", "can"),
        ("pinguim", "sapo", "bicicleta", "voar", "can"),
    ]
    for c1, c2, c3, obj, relation in which_sets:
        items = f"{_display(memory, c1)}, {_display(memory, c2)} ou {_display(memory, c3)}"
        items_alt = f"{_display(memory, c1)}, {_display(memory, c2)} e {_display(memory, c3)}"
        obj_display = _display(memory, obj)
        if split == "val":
            if relation == "is_a":
                template = tpl["which"][0]
                query = _fill(
                    template, memory, items=items_alt, o=obj_display, v="")
            elif relation == "has":
                template = tpl["which"][3]
                query = _fill(
                    template, memory, items=items_alt, o=obj_display, v="")
            else:
                template = tpl["which"][2]
                query = _fill(
                    template, memory, items=items_alt, o=obj_display,
                    v=obj_display)
        else:
            if relation == "is_a":
                template = tpl["which"][0]
                query = _fill(
                    template, memory, items=items, o=obj_display, v="")
            elif relation == "has":
                template = tpl["which"][1]
                query = _fill(
                    template, memory, items=items, o=obj_display, v="")
            else:
                template = tpl["which"][2]
                query = _fill(
                    template, memory, items=items, o=obj_display, v=obj_display)
        reply = agent.chat(query)
        if reply.route != "abstencao":
            add_single(query, reply.text)

    # Identificação por características
    identify_cases = [
        ("gato", "animal", "bigodes", "miar", "has", "can"),
        ("bicicleta", "objeto", "rodas", "pedal", "has", "has"),
        ("pinguim", "ave", "penas", "nadar", "has", "can"),
        ("morcego", "mamífero", "asas", "voar", "has", "can"),
        ("sapo", "anfíbio", "pele úmida", "pular", "has", "can"),
        ("carvalho", "árvore", "bolotas", "crescer", "has", "has"),
    ]
    for subject_key, kind, t1, t2, r1, r2 in identify_cases:
        kind_display = _display(memory, kind)
        o1 = _display(memory, memory.resolve_concept(t1) or t1)
        o2 = _display(memory, memory.resolve_concept(t2) or t2)
        for template in tpl["identify"][:1]:
            if "{o2}" in template and "pode" not in template and "{v}" not in template:
                if r2 == "can":
                    query = _fill(
                        template, memory, kind=kind_display, o1=o1,
                        o2=f"pode {o2}")
                else:
                    query = _fill(
                        template, memory, kind=kind_display, o1=o1, o2=o2)
            else:
                query = _fill(
                    template, memory, kind=kind_display, o1=o1, o2=o2)
            reply = agent.chat(query)
            if reply.route != "abstencao":
                add_single(query, reply.text)
                break

    # Analogias
    analogies = [
        ("gato", "mamífero", "pardal"),
        ("gato", "mamífero", "sapo"),
        ("bicicleta", "veículo", "martelo"),
        ("maçã", "fruta", "laranja"),
        ("carvalho", "árvore", "roseira"),
        ("sapo", "anfíbio", "peixe"),
    ]
    for a, b, c in analogies:
        for template in tpl["analogy"][:1]:
            query = _fill(
                template, memory, a=_display(memory, a),
                b=_display(memory, b), c=_display(memory, c))
            reply = agent.chat(query)
            if reply.route != "abstencao":
                add_single(query, reply.text)
                break
    for template in tpl["analogy"][:1]:
        query = _fill(
            template, memory, a="alegria", b="tristeza", c="quente")
        reply = agent.chat(query)
        if reply.route != "abstencao":
            add_single(query, reply.text)

    # Relação entre
    relations_between = [
        ("gato", "mamífero"), ("gato", "animal"), ("morcego", "mamífero"),
        ("pinguim", "ave"), ("sapo", "anfíbio"), ("carvalho", "árvore"),
        ("gato", "cachorro"), ("alegria", "tristeza"),
    ]
    for a, b in relations_between:
        for template in tpl["relation_between"][:1]:
            query = _fill(
                template, memory, a=_display(memory, a),
                b=_display(memory, b))
            reply = agent.chat(query)
            if reply.route != "abstencao":
                add_single(query, reply.text)
                break

    # Composição com dois sujeitos
    both_cases = [
        ("gato", "cachorro", "mamífero", "is_a"),
        ("pardal", "pinguim", "ave", "is_a"),
        ("gato", "pardal", "mamífero", "is_a"),
        ("gato", "cachorro", "pelo", "has"),
        ("gato", "sapo", "voar", "can"),
    ]
    for a, b, obj, relation in both_cases:
        template = tpl["both"][0] if relation == "is_a" else (
            tpl["both"][2] if relation == "can" else tpl["both"][1])
        query = _fill(
            template, memory, a=_display(memory, a),
            b=_display(memory, b), o=_display(memory, obj))
        reply = agent.chat(query)
        if reply.route != "abstencao":
            add_single(query, reply.text)

    # Social
    for key, templates in (
        ("social_greeting", tpl["social_greeting"]),
        ("social_identity", tpl["social_identity"]),
        ("social_caps", tpl["social_caps"]),
        ("social_state", tpl["social_state"]),
        ("social_thanks", tpl["social_thanks"]),
        ("social_bye", tpl["social_bye"]),
    ):
        for text in templates:
            reply = agent.chat(text)
            if reply.route != "abstencao":
                add_single(text, reply.text)

    # Matemática básica determinística
    math_problems = [
        ("Quanto é 4 mais 5?", None), ("Quanto é 7 menos 3?", None),
        ("Quanto é 6 vezes 4?", None), ("Quanto é 12 dividido por 3?", None),
        ("Qual é a soma de 8 e 7?", None), ("Calcule 10 menos 2", None),
        ("Quanto vale dois mais três?", None),
        ("Quanto é 9 menos 5?", None), ("Quanto é 3 vezes 5?", None),
    ]
    if split == "val":
        math_problems = [
            ("Quanto é 5 mais 6?", None), ("Calcule 14 menos 5", None),
            ("Quanto vale 7 vezes 3?", None),
            ("Quanto é 20 dividido por 4?", None),
            ("Qual é a soma de 9 e 6?", None), ("Calcule 18 menos 9", None),
            ("Quanto vale três mais oito?", None),
            ("Quanto é 11 menos 4?", None), ("Quanto é 4 vezes 7?", None),
        ]
    for text, _ in math_problems:
        reply = agent.chat(text)
        if reply.route == "matematica":
            add_single(text, reply.text)

    # Aprendizagem do currículo inventado (diálogos multi-turno)
    invented = _invented_dialogues(rng, split)
    multi = _multi_turn_dialogues(
        rng, split,
        people={
            "train": ["Ana", "Bruno", "Clara", "Diego"],
            "val": ["Helena", "Igor", "Lia", "Murilo"],
        }[split],
    )

    examples.extend(multi)
    examples.extend(invented)
    # remove duplicatas preservando ordem
    unique: list[str] = []
    seen: set[str] = set()
    for text in examples:
        if text not in seen:
            seen.add(text)
            unique.append(text)
    rng.shuffle(unique)
    return unique


def curriculum_examples(split: str = "train", count: int = 3000,
                        seed: int = 7,
                        exclude_user_turns: set[str] | None = None) -> list[str]:
    pool = build_curriculum_pool(split=split, seed=seed)
    if exclude_user_turns:
        excluded = {fold(turn) for turn in exclude_user_turns}
        pool = [
            example for example in pool
            if not any(
                fold(line[len(f"{USER}:"):].strip()) in excluded
                for line in example.splitlines()
                if line.startswith(f"{USER}:")
            )
        ]
    if count <= 0:
        return []
    if not pool:
        raise ValueError("nenhum exemplo resta após excluir os turnos reservados")
    if len(pool) >= count:
        return pool[:count]
    rng = random.Random(seed + (1 if split == "train" else 2))
    result = list(pool)
    while len(result) < count:
        chunk = list(pool)
        rng.shuffle(chunk)
        result.extend(chunk)
    return result[:count]


def dialogue_text(split: str = "train", count: int = 3000,
                  seed: int = 7) -> str:
    return "\n\n".join(curriculum_examples(split=split, count=count, seed=seed))
