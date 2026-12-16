"""Ontologia-base em português para a semântica da Maria.

É o "dicionário" de conceitos e relações que a Maria recebe antes de
conversar. Não é currículo nem prova: é conhecimento de fundo, pequeno e
explícito, para que a camada semântica possa definir, herdar, compor e
justificar respostas. O currículo (semantic_curriculum.py) usa esta base
para ensinar a superfície linguística; a avaliação (semantic_benchmark.py)
faz perguntas inéditas sobre ela e sobre conceitos inventados na hora.
"""
from __future__ import annotations

SEED_CONCEPTS: list[dict] = [
    {
        "name": "ser vivo",
        "definition": "Ser vivo é todo ser que nasce, cresce, se alimenta e morre.",
    },
    {
        "name": "animal",
        "kind": "ser vivo",
        "can": ["respirar", "se alimentar", "se mover"],
        "definition": "Animal é um ser vivo que se alimenta e se move.",
    },
    {
        "name": "mamífero",
        "kind": "animal",
        "has": ["pelo", "sangue quente"],
        "can": ["amamentar"],
        "produces": ["leite"],
        "does_not_have": ["penas", "escamas"],
        "definition": (
            "Mamífero é um tipo de animal que tem pelo, sangue quente e "
            "amamenta seus filhotes."
        ),
    },
    {
        "name": "gato",
        "kind": "mamífero",
        "has": ["bigodes", "garras", "cauda"],
        "can": ["miar", "caçar"],
        "cannot": ["voar"],
        "does_not_have": ["asas"],
    },
    {
        "name": "cachorro",
        "kind": "mamífero",
        "synonyms": ["cão", "cao"],
        "has": ["focinho", "cauda", "patas"],
        "can": ["latir", "correr"],
        "cannot": ["voar"],
        "does_not_have": ["asas"],
    },
    {
        "name": "morcego",
        "kind": "mamífero",
        "has": ["asas"],
        "can": ["voar"],
    },
    {
        "name": "baleia",
        "kind": "mamífero",
        "has": ["barbatanas"],
        "can": ["nadar"],
        "lives_in": ["água"],
        "does_not_have": ["patas"],
    },
    {
        "name": "leão",
        "kind": "mamífero",
        "synonyms": ["leao"],
        "has": ["juba", "garras"],
        "can": ["rugir", "caçar"],
        "cannot": ["voar"],
    },
    {
        "name": "humano",
        "kind": "mamífero",
        "has": ["cabelo", "mãos"],
        "can": ["falar", "pensar", "andar"],
        "cannot": ["voar"],
    },
    {
        "name": "ave",
        "kind": "animal",
        "synonyms": ["pássaro", "passaro"],
        "has": ["penas", "bico", "asas"],
        "can": ["botar ovos", "voar"],
        "does_not_have": ["pelo", "dentes"],
        "definition": (
            "Ave é um tipo de animal que tem penas, bico e asas e põe ovos."
        ),
    },
    {
        "name": "pardal",
        "kind": "ave",
        "can": ["voar", "cantar"],
    },
    {
        "name": "coruja",
        "kind": "ave",
        "has": ["olhos grandes", "garras"],
        "can": ["voar"],
    },
    {
        "name": "pinguim",
        "kind": "ave",
        "can": ["nadar"],
        "cannot": ["voar"],
    },
    {
        "name": "peixe",
        "kind": "animal",
        "has": ["escamas", "barbatanas", "brânquias", "sangue frio"],
        "lives_in": ["água"],
        "can": ["nadar"],
        "does_not_have": ["pelo", "penas"],
        "definition": (
            "Peixe é um tipo de animal que vive na água, tem escamas, "
            "barbatanas e brânquias."
        ),
    },
    {
        "name": "salmão",
        "kind": "peixe",
        "synonyms": ["salmao"],
    },
    {
        "name": "tubarão",
        "kind": "peixe",
        "synonyms": ["tubarao"],
        "has": ["dentes afiados"],
        "can": ["caçar"],
    },
    {
        "name": "inseto",
        "kind": "animal",
        "has": ["antenas", "exoesqueleto", "seis patas"],
        "does_not_have": ["penas", "pelo"],
        "definition": (
            "Inseto é um tipo de animal que tem antenas, exoesqueleto e "
            "seis patas."
        ),
    },
    {
        "name": "formiga",
        "kind": "inseto",
        "can": ["carregar", "trabalhar"],
        "lives_in": ["formigueiro"],
    },
    {
        "name": "borboleta",
        "kind": "inseto",
        "has": ["asas"],
        "can": ["voar"],
    },
    {
        "name": "abelha",
        "kind": "inseto",
        "has": ["asas"],
        "can": ["voar", "picar"],
        "produces": ["mel"],
        "lives_in": ["colmeia"],
    },
    {
        "name": "réptil",
        "kind": "animal",
        "synonyms": ["reptil"],
        "has": ["escamas", "sangue frio"],
        "does_not_have": ["pelo", "penas"],
        "definition": (
            "Réptil é um tipo de animal que tem escamas e sangue frio."
        ),
    },
    {
        "name": "cobra",
        "kind": "réptil",
        "does_not_have": ["patas"],
        "can": ["rastejar"],
        "cannot": ["voar", "pular"],
    },
    {
        "name": "jacaré",
        "kind": "réptil",
        "synonyms": ["jacare"],
        "has": ["dentes afiados"],
        "can": ["nadar", "rastejar"],
        "lives_in": ["água"],
    },
    {
        "name": "anfíbio",
        "kind": "animal",
        "synonyms": ["anfibio"],
        "has": ["pele úmida"],
        "lives_in": ["água"],
        "does_not_have": ["pelo", "penas"],
        "definition": (
            "Anfíbio é um tipo de animal que tem pele úmida e vive na água "
            "em parte da vida."
        ),
    },
    {
        "name": "sapo",
        "kind": "anfíbio",
        "can": ["pular", "nadar"],
        "eats": ["insetos"],
    },
    {
        "name": "planta",
        "kind": "ser vivo",
        "can": ["fazer fotossíntese"],
        "cannot": ["andar"],
        "does_not_have": ["pelo", "penas", "dentes"],
        "definition": (
            "Planta é um ser vivo que faz fotossíntese e não anda."
        ),
    },
    {
        "name": "árvore",
        "kind": "planta",
        "synonyms": ["arvore"],
        "has": ["tronco", "raízes", "folhas", "copa"],
        "produces": ["oxigênio"],
    },
    {
        "name": "carvalho",
        "kind": "árvore",
        "has": ["bolotas"],
    },
    {
        "name": "pinheiro",
        "kind": "árvore",
        "has": ["pinhas"],
    },
    {
        "name": "roseira",
        "kind": "planta",
        "has": ["espinhos", "flores", "folhas"],
    },
    {
        "name": "girassol",
        "kind": "planta",
        "has": ["flores", "sementes"],
        "can": ["girar"],
    },
    {
        "name": "alimento",
        "definition": (
            "Alimento é aquilo que os seres vivos comem para obter energia."
        ),
    },
    {
        "name": "fruta",
        "kind": "alimento",
        "has": ["vitaminas"],
        "definition": (
            "Fruta é um tipo de alimento que geralmente tem vitaminas e "
            "pode ser comida crua."
        ),
    },
    {
        "name": "banana",
        "kind": "fruta",
        "has": ["casca"],
    },
    {
        "name": "maçã",
        "kind": "fruta",
        "synonyms": ["maca"],
        "has": ["casca", "sementes"],
    },
    {
        "name": "laranja",
        "kind": "fruta",
        "has": ["casca", "gomos", "sementes"],
    },
    {
        "name": "objeto",
        "definition": "Objeto é uma coisa material, geralmente feita ou usada por pessoas.",
    },
    {
        "name": "ferramenta",
        "kind": "objeto",
        "definition": "Ferramenta é um tipo de objeto usado para realizar um trabalho.",
    },
    {
        "name": "martelo",
        "kind": "ferramenta",
        "has": ["cabo", "cabeça"],
        "can": ["martelar", "pregar"],
    },
    {
        "name": "serrote",
        "kind": "ferramenta",
        "has": ["cabo", "lâmina"],
        "can": ["serrar", "cortar"],
    },
    {
        "name": "veículo",
        "kind": "objeto",
        "synonyms": ["veiculo"],
        "can": ["transportar"],
        "definition": "Veículo é um tipo de objeto usado para transportar pessoas ou coisas.",
    },
    {
        "name": "carro",
        "kind": "veículo",
        "synonyms": ["automóvel", "automovel"],
        "has": ["rodas", "motor", "volante"],
        "can": ["andar", "transportar"],
        "cannot": ["voar"],
        "does_not_have": ["asas"],
    },
    {
        "name": "bicicleta",
        "kind": "veículo",
        "synonyms": ["bike"],
        "has": ["rodas", "pedal", "guidão"],
        "can": ["andar", "transportar"],
        "cannot": ["voar"],
        "does_not_have": ["motor", "asas"],
    },
    {
        "name": "avião",
        "kind": "veículo",
        "synonyms": ["aviao"],
        "has": ["asas", "motor"],
        "can": ["voar", "transportar"],
    },
    {
        "name": "barco",
        "kind": "veículo",
        "has": ["casco"],
        "can": ["flutuar", "transportar"],
        "does_not_have": ["rodas"],
    },
    {
        "name": "máquina",
        "kind": "objeto",
        "synonyms": ["maquina"],
        "can": ["funcionar"],
    },
    {
        "name": "computador",
        "kind": "máquina",
        "synonyms": ["pc"],
        "has": ["teclado", "tela", "memória"],
        "can": ["processar", "calcular", "aprender"],
    },
    {
        "name": "livro",
        "kind": "objeto",
        "has": ["páginas", "capa"],
        "can": ["informar", "ensinar"],
    },
    {
        "name": "instrumento",
        "kind": "objeto",
        "definition": "Instrumento é um tipo de objeto usado para produzir som ou música.",
    },
    {
        "name": "violão",
        "kind": "instrumento",
        "synonyms": ["violao"],
        "has": ["cordas", "corpo"],
        "produces": ["som"],
    },
    {
        "name": "substância",
        "synonyms": ["substancia"],
        "definition": "Substância é um tipo de matéria com propriedades próprias.",
    },
    {
        "name": "água",
        "kind": "substância",
        "synonyms": ["agua"],
        "definition": "Água é uma substância líquida essencial à vida.",
    },
    {
        "name": "emoção",
        "synonyms": ["emocao"],
        "definition": "Emoção é um sentimento ou estado afetivo.",
    },
    {
        "name": "alegria",
        "kind": "emoção",
        "opposite_of": ["tristeza"],
    },
    {
        "name": "tristeza",
        "kind": "emoção",
        "opposite_of": ["alegria"],
    },
    {
        "name": "quente",
        "opposite_of": ["frio"],
    },
    {
        "name": "frio",
        "opposite_of": ["quente"],
    },
]
