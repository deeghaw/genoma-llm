"""Catálogo curado de fontes confiáveis para alimentar o acervo.

Nada aqui é texto pronto no git: são apenas endereços e títulos de fontes
públicas e licenciadas (Wikipedia, Wikisource e Project Gutenberg). O
forrageador baixa/importa no ritmo dele e registra fonte, data e licença
no manifest local.
"""
from __future__ import annotations

# Categorias amplas de ciência e cultura na Wikipedia em português.
WIKIPEDIA_CATEGORIAS = [
    "Biologia", "Genética", "Evolução", "Ecologia", "Química",
    "Física", "Matemática", "Astronomia", "Geografia", "História",
    "Filosofia", "Computação", "Medicina", "Linguística", "Economia",
    "Literatura", "Arte", "Música", "História do Brasil",
    "História da ciência", "Meio ambiente", "Tecnologia",
]

# Artigos de qualidade reconhecida pela comunidade da Wikipedia PT.
WIKIPEDIA_CATEGORIA_DESTAQUES = "!Artigos destacados"

# Títulos fundamentais para dar base enciclopédica ao acervo.
WIKIPEDIA_TITULOS = [
    "Ciência", "Método científico", "Filosofia", "Lógica", "Ética",
    "Epistemologia", "Matemática", "Número", "Geometria", "Álgebra",
    "Cálculo", "Estatística", "Probabilidade", "Física", "Mecânica quântica",
    "Relatividade geral", "Termodinâmica", "Eletricidade", "Magnetismo",
    "Luz", "Átomo", "Molécula", "Química", "Água", "Carbono", "Energia",
    "Biologia", "Célula", "DNA", "Genética", "Evolução", "Ecologia",
    "Fotossíntese", "Vírus", "Bactéria", "Medicina", "Cérebro", "Coração",
    "Astronomia", "Sistema Solar", "Terra", "Lua", "Sol", "Estrela",
    "Via Láctea", "Buraco negro", "Computação", "Algoritmo",
    "Inteligência artificial", "Aprendizado de máquina",
    "Linguagem de programação", "Internet", "História",
    "História do Brasil", "Idade Média", "Renascimento",
    "Revolução Industrial", "Segunda Guerra Mundial", "Império Romano",
    "Grécia Antiga", "Geografia", "Brasil", "Europa", "África", "Ásia",
    "América", "Língua portuguesa", "Literatura", "Música", "Arte",
    "Pintura", "Arquitetura", "Economia", "Direito", "Política",
    "Democracia", "Antropologia", "Sociologia", "Psicologia",
]

# Livros em português no Project Gutenberg (domínio público).
# IDs verificados no catálogo público em dezembro de 2026.
GUTENBERG_LIVROS = [
    {"id": 55752, "titulo": "Dom Casmurro", "autor": "Machado de Assis"},
    {"id": 54829, "titulo": "Memórias Póstumas de Brás Cubas", "autor": "Machado de Assis"},
    {"id": 55682, "titulo": "Quincas Borba", "autor": "Machado de Assis"},
    {"id": 67162, "titulo": "Helena", "autor": "Machado de Assis"},
    {"id": 53101, "titulo": "A Mão e a Luva", "autor": "Machado de Assis"},
    {"id": 56737, "titulo": "Esaú e Jacó", "autor": "Machado de Assis"},
    {"id": 55797, "titulo": "Memorial de Aires", "autor": "Machado de Assis"},
    {"id": 33056, "titulo": "Histórias Sem Data", "autor": "Machado de Assis"},
    {"id": 57001, "titulo": "Papéis Avulsos", "autor": "Machado de Assis"},
    {"id": 67935, "titulo": "Relíquias de Casa Velha", "autor": "Machado de Assis"},
    {"id": 61653, "titulo": "Poesias Completas", "autor": "Machado de Assis"},
    {"id": 67740, "titulo": "Iracema", "autor": "José de Alencar"},
    {"id": 67724, "titulo": "O Guarani (Volume I)", "autor": "José de Alencar"},
    {"id": 67725, "titulo": "O Guarani (Volume II)", "autor": "José de Alencar"},
    {"id": 38496, "titulo": "Ubirajara", "autor": "José de Alencar"},
    {"id": 44540, "titulo": "Cinco Minutos", "autor": "José de Alencar"},
    {"id": 29040, "titulo": "Como e Por Que Sou Romancista", "autor": "José de Alencar"},
    {"id": 69187, "titulo": "O Cortiço", "autor": "Aluísio Azevedo"},
    {"id": 74475, "titulo": "A Escrava Isaura", "autor": "Bernardo Guimarães"},
    {"id": 40409, "titulo": "Os Maias", "autor": "Eça de Queirós"},
    {"id": 18220, "titulo": "A Cidade e as Serras", "autor": "Eça de Queirós"},
    {"id": 16384, "titulo": "O Mandarim", "autor": "Eça de Queirós"},
    {"id": 24401, "titulo": "Viagens na Minha Terra", "autor": "Almeida Garrett"},
]
