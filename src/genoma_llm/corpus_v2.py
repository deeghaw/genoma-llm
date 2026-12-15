"""Corpus da v2: texto gerado por gramatica, grande e reprodutivel.

A v1 tinha ~3 mil caracteres e saturou: qualquer rede, de qualquer
tamanho, parava no mesmo loss. A v2 precisa de um corpus onde memoria
extra tenha o que aprender. Em vez de baixar texto de terceiros, este
gerador produz portugues sintetico com estrutura em varios niveis:

  - vocabulario amplo (nomes, cidades, profissoes, objetos, temas)
  - paragrafos com protagonista, cidade e tema persistentes
  - fatos que voltam depois no paragrafo (idade, objeto favorito...)
  - clausulas opcionais, dialogo, listas, causa e consequencia

Treino e validacao vem de sementes diferentes: a validacao contem
combinacoes nunca vistas, da mesma gramatica. Se a rede maior nao
vencer a menor aqui, nao e falta de dado -- e a receita que nao escala.
"""

from __future__ import annotations

import random

NOMES = [
    "maria", "joao", "ana", "pedro", "lucia", "carlos", "fernanda", "rafael",
    "beatriz", "marcos", "julia", "andre", "camila", "felipe", "larissa",
    "bruno", "aline", "diego", "patricia", "rodrigo", "vanessa", "thiago",
    "renata", "gustavo", "amanda", "leandro", "tatiane", "vinicius", "debora",
    "eduardo", "mariana", "fabio", "carolina", "roberto", "silvia", "paulo",
    "cristina", "marcelo", "adriana", "fernando",
]
CIDADES = [
    "curitiba", "sao jose dos pinhais", "pinhais", "colombo", "araucaria",
    "campo largo", "fazenda rio grande", "piraquara", "quatro barras",
    "campina grande do sul", "lapa", "rio negro", "sao mateus do sul",
    "uniao da vitoria", "guarapuava", "ponta grossa", "castro", "telemaco borba",
    "irati", "prudentopolis", "palmeira", "balsa nova", "contenda", "mandirituba",
    "tijucas do sul", "agudos do sul", "quitandinha", "rio branco do sul",
    "itaperucu", "cerro azul",
]
PROFISSOES = [
    "professora", "mecanico", "enfermeira", "pedreiro", "programadora",
    "eletricista", "cozinheira", "motorista", "agricultora", "carpinteiro",
    "vendedora", "tecnico de redes", "costureira", "padeiro", "bibliotecaria",
    "soldador", "fisioterapeuta", "jardineiro", "fotografa", "torneiro",
    "atendente", "designer", "marceneira", "entregador", "cuidadora",
    "impressor", "serralheiro", "manicure", "barbeiro", "artesao",
]
OBJETOS = [
    "bicicleta", "mochila", "caderno", "violao", "relogio", "lanterna",
    "guarda chuva", "panela de ferro", "cadeira de madeira", "mesa dobravel",
    "caixa de ferramentas", "martelo", "chave de fenda", "furadeira", "serrote",
    "impressora", "computador", "teclado", "monitor", "fone de ouvido",
    "livro de receitas", "mapa antigo", "bussola", "camera fotografica",
    "telescopio", "microscopio", "globo terrestre", "xadrez", "baralho",
    "bola de futebol", "rede de pesca", "vara de pescar", "barraca", "fogareiro",
    "garrafa termica", "cantil", "rede de dormir", "cobertor", "travesseiro",
    "vaso de barro", "regador", "enxada", "foice", "machado", "carrinho de mao",
    "balde", "vassoura", "espanador", "maquina de costura", "agulha e linha",
    "botao de madeira", "fita metrica", "nivel de bolha", "esquadro", "compasso",
]
LUGARES = [
    "mercado municipal", "praca central", "biblioteca", "oficina", "escola",
    "feira livre", "rodoviaria", "parque", "museu", "teatro", "padaria",
    "farmacia", "correio", "igreja antiga", "ponte de madeira", "mirante",
    "cachoeira", "lago", "rio", "mata", "plantacao", "celeiro", "estufa",
    "quadra de esportes", "campo de futebol", "ponto de onibus", "estacao",
    "armazem", "papelaria", "loja de ferragens",
]
ANIMAIS = [
    "cachorro", "gato", "cavalo", "vaca", "galinha", "pato", "coelho",
    "cabra", "porco", "ovelha", "burro", "papagaio", "canario", "peixe",
    "tartaruga", "sapo", "abelha", "borboleta", "formiga", "grilo",
]
PLANTAS = [
    "pinheiro", "araucaria", "ipe amarelo", "jacaranda", "figueira", "laranjeira",
    "limueiro", "macieira", "pereira", "videira", "tomateiro", "alface",
    "cenoura", "batata", "milho", "feijao", "abobora", "girassol", "rosa",
    "orquidea", "samambaia", "manjericao", "hortela", "alecrim", "lavanda",
]
ADJETIVOS = [
    "antigo", "novo", "grande", "pequeno", "pesado", "leve", "brilhante",
    "colorido", "simples", "resistente", "delicado", "raro", "comum",
    "barato", "caro", "util", "bonito", "estranho", "familiar", "silencioso",
    "barulhento", "rapido", "lento", "quente", "frio", "seco", "molhado",
    "macio", "duro", "flexivel", "transparente", "opaco", "dourado", "prateado",
]
CORES = [
    "azul", "verde", "vermelho", "amarelo", "branco", "preto", "cinza",
    "marrom", "laranja", "roxo", "rosa", "bege", "turquesa", "vinho",
]
TEMPOS = [
    "ontem", "hoje cedo", "amanha", "na semana passada", "no mes que vem",
    "toda manha", "toda tarde", "aos sabados", "aos domingos", "no inverno",
    "no verao", "durante a chuva", "depois do almoco", "antes do jantar",
    "ao entardecer", "de madrugada", "no comeco do ano", "no fim do mes",
]
NUMEROS = [
    "dois", "tres", "quatro", "cinco", "seis", "sete", "oito", "nove",
    "dez", "doze", "quinze", "vinte", "trinta", "cinquenta", "cem",
]
TEMAS = {
    "rio": ["margem", "correnteza", "pedras", "ponte", "peixes", "canoa", "remanso", "nascente"],
    "oficina": ["bancada", "ferramentas", "parafusos", "engrenagens", "oleo", "lima", "torno", "pecas"],
    "jardim": ["canteiros", "sementes", "mudas", "terra", "adubo", "cerca", "sombra", "flores"],
    "escola": ["quadro", "carteiras", "livros", "recreio", "provas", "merenda", "corredor", "biblioteca"],
    "feira": ["barracas", "frutas", "verduras", "queijos", "doces", "flores", "artesanato", "musica"],
    "montanha": ["trilha", "neblina", "pedras", "vento", "cume", "vale", "pinheiros", "nascente"],
    "cidade": ["ruas", "onibus", "predios", "semaforos", "calcadas", "lojas", "praca", "movimento"],
    "fazenda": ["curral", "celeiro", "plantacao", "cerca", "pocilga", "galinheiro", "pomar", "estrada de terra"],
}
# (presente, passado, futuro) na terceira pessoa
VERBOS = [
    ("trabalha", "trabalhou", "vai trabalhar"), ("estuda", "estudou", "vai estudar"),
    ("cozinha", "cozinhou", "vai cozinhar"), ("planta", "plantou", "vai plantar"),
    ("conserta", "consertou", "vai consertar"), ("vende", "vendeu", "vai vender"),
    ("compra", "comprou", "vai comprar"), ("ensina", "ensinou", "vai ensinar"),
    ("aprende", "aprendeu", "vai aprender"), ("desenha", "desenhou", "vai desenhar"),
    ("escreve", "escreveu", "vai escrever"), ("le", "leu", "vai ler"),
    ("canta", "cantou", "vai cantar"), ("toca", "tocou", "vai tocar"),
    ("pesca", "pescou", "vai pescar"), ("caminha", "caminhou", "vai caminhar"),
    ("corre", "correu", "vai correr"), ("nada", "nadou", "vai nadar"),
    ("viaja", "viajou", "vai viajar"), ("visita", "visitou", "vai visitar"),
    ("ajuda", "ajudou", "vai ajudar"), ("observa", "observou", "vai observar"),
    ("fotografa", "fotografou", "vai fotografar"), ("coleciona", "colecionou", "vai colecionar"),
    ("cultiva", "cultivou", "vai cultivar"), ("costura", "costurou", "vai costurar"),
    ("pinta", "pintou", "vai pintar"), ("monta", "montou", "vai montar"),
    ("desmonta", "desmontou", "vai desmontar"), ("organiza", "organizou", "vai organizar"),
]


def _artigo(palavra: str) -> str:
    return "a" if palavra.endswith("a") else "o"


def _plural(palavra: str) -> str:
    if palavra.endswith("s"):
        return palavra
    return palavra + "s" if palavra[-1] in "aeiou" else palavra + "es"


def _sentenca(rng: random.Random, ctx: dict) -> str:
    nome, cidade, profissao = ctx["nome"], ctx["cidade"], ctx["profissao"]
    tema, favorito, idade = ctx["tema"], ctx["favorito"], ctx["idade"]
    objeto = rng.choice(OBJETOS)
    lugar = rng.choice(LUGARES)
    adjetivo = rng.choice(ADJETIVOS)
    cor = rng.choice(CORES)
    tempo = rng.choice(TEMPOS)
    verbo = rng.choice(VERBOS)
    elemento = rng.choice(TEMAS[tema])
    outro = rng.choice([n for n in NOMES if n != nome])
    numero = rng.choice(NUMEROS)
    animal = rng.choice(ANIMAIS)
    planta = rng.choice(PLANTAS)

    modelos = [
        f"{tempo}, {nome} {verbo[1]} perto do {lugar} e voltou para casa antes da chuva.",
        f"{nome} mora em {cidade} e trabalha como {profissao} ha {numero} anos.",
        f"o objeto favorito de {nome} e {_artigo(favorito)} {favorito} {cor}, que ganhou da avo.",
        f"quem conhece {nome} sabe que o {favorito} nunca fica longe da mochila.",
        f"no {tema}, {nome} observa {elemento} e anota tudo num caderno {adjetivo}.",
        f"{nome} tem {idade} anos e ainda lembra do primeiro dia como {profissao}.",
        f"perguntaram a idade de {nome} na feira, e a resposta foi {idade} anos, sem hesitar.",
        f"{outro} encontrou {nome} no {lugar} e os dois conversaram sobre {elemento}.",
        f"se o tempo ajudar, {nome} {verbo[2]} no {lugar} com {outro}.",
        f"{nome} {verbo[0]} todos os dias, mas {tempo} preferiu descansar em casa.",
        f"o {animal} de {outro} fugiu para perto do {lugar} e voltou sozinho ao entardecer.",
        f"perto da casa de {nome} cresce um pe de {planta} que floresce no inverno.",
        f"{nome} comprou {numero} {_plural(objeto)} na feira de {cidade}, todos de cor {cor}.",
        f"o {objeto} {adjetivo} custava caro, entao {nome} esperou a promocao do mes seguinte.",
        f"quando o {objeto} quebrou, {nome} consertou com paciencia e uma chave de fenda.",
        f"{nome} disse: amanha eu levo o {favorito} para {_artigo(tema)} {tema}, se nao chover.",
        f"a vizinha perguntou pelo {favorito}, e {nome} respondeu que estava guardado na caixa.",
        f"em {cidade}, o {lugar} fica cheio {tempo}, principalmente quando faz sol.",
        f"{nome} atravessou {cidade} de bicicleta para chegar ao {lugar} antes das oito.",
        f"o caminho entre {cidade} e o {tema} passa por {elemento} e por uma ponte antiga.",
        f"ninguem em {cidade} conhece {_artigo(tema)} {tema} como {nome}, que visita o lugar desde crianca.",
        f"{nome} ensinou {outro} a cuidar do {animal} e da planta de {planta} do quintal.",
        f"a receita da familia leva {numero} ingredientes e um segredo que {nome} nao conta.",
        f"depois do trabalho como {profissao}, {nome} gosta de sentar perto d{_artigo(tema)} {tema} e pensar.",
        f"o sonho de {nome} e abrir uma pequena loja em {cidade} e vender {_plural(objeto)} {adjetivo}s.",
        f"se juntar dinheiro suficiente, {nome} compra um {objeto} {cor} e uma casa perto d{_artigo(tema)} {tema}.",
        f"{outro} acha que {nome} devia escrever um livro sobre {elemento} e sobre {cidade}.",
        f"na gaveta, {nome} guarda cartas, fotos antigas e o mapa d{_artigo(tema)} {tema} desenhado a mao.",
        f"o {animal} dorme embaixo da mesa enquanto {nome} {verbo[0]} e ouve musica baixa.",
        f"{tempo}, a chuva molhou o {objeto} {adjetivo} que estava esquecido no quintal.",
    ]
    sentenca = rng.choice(modelos)
    if rng.random() < 0.18:
        complemento = rng.choice([
            f" isso aconteceu porque o {objeto} estava {adjetivo} demais.",
            f" por isso, {outro} prometeu voltar {tempo}.",
            f" no fim, todo mundo riu e o {animal} latiu para a lua.",
            f" e o {favorito} continuou guardado, esperando o dia certo.",
            f" desde entao, {nome} anota cada detalhe no caderno {cor}.",
        ])
        sentenca = sentenca[:-1] + "," + complemento
    return sentenca


def generate_text(target_chars: int, seed: int) -> str:
    """Gera paragrafos ate atingir o tamanho alvo (deterministico)."""
    rng = random.Random(seed)
    paragrafos: list[str] = []
    total = 0
    while total < target_chars:
        ctx = {
            "nome": rng.choice(NOMES),
            "cidade": rng.choice(CIDADES),
            "profissao": rng.choice(PROFISSOES),
            "tema": rng.choice(list(TEMAS)),
            "favorito": rng.choice(OBJETOS),
            "idade": rng.choice(NUMEROS[3:]) + rng.choice(["", " e meio"]),
        }
        abertura = rng.choice([
            f"{ctx['nome']} vive em {ctx['cidade']}, onde trabalha como {ctx['profissao']}.",
            f"em {ctx['cidade']}, todo mundo conhece {ctx['nome']}, {ctx['profissao']} de {ctx['idade']} anos.",
            f"a historia de {ctx['nome']} comeca em {ctx['cidade']}, perto do {ctx['tema']}.",
        ])
        sentencas = [abertura] + [_sentenca(rng, ctx) for _ in range(rng.randint(4, 8))]
        paragrafo = " ".join(sentencas)
        paragrafos.append(paragrafo)
        total += len(paragrafo) + 1
    return "\n".join(paragrafos)
