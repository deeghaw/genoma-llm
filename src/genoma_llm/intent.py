"""Classificador híbrido de intenções conversacionais (pt-BR).

Combina regras estruturais (rápidas, explicáveis e determinísticas) com
um Naive Bayes multinomial treinado em exemplos sintéticos. As regras
resolvem os casos claros; o Naive Bayes entra quando nenhuma regra é
forte ou para desempatar, dando generalização para paráfrases.

Os exemplos de treino e o conjunto held-out (`HELD_OUT_EXAMPLES`) são
separados de propósito: o benchmark de intenção só usa o held-out.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .semantic_text import fold

INTENTS = [
    "saudacao",
    "despedida",
    "agradecimento",
    "identidade",
    "capacidades",
    "aprendizagem",
    "estado",
    "afirmacao",
    "correcao",
    "pergunta_definicao",
    "pergunta_relacao",
    "pergunta_contexto",
    "pergunta_composicao",
    "pedido",
    "tarefa_matematica",
    "pergunta_geral",
    "pedido_autocorrecao",
    "desafio",
]

# Exemplos de treino do Naive Bayes (não usar no benchmark).
TRAIN_EXAMPLES: list[tuple[str, str]] = [
    ("oi", "saudacao"),
    ("olá", "saudacao"),
    ("olá, Maria", "saudacao"),
    ("bom dia", "saudacao"),
    ("boa tarde", "saudacao"),
    ("boa noite", "saudacao"),
    ("e aí", "saudacao"),
    ("ei", "saudacao"),
    ("tudo bem com você", "estado"),
    ("tudo bem?", "estado"),
    ("como você está?", "estado"),
    ("como vai?", "estado"),
    ("você está bem?", "estado"),
    ("tchau", "despedida"),
    ("até logo", "despedida"),
    ("até mais", "despedida"),
    ("adeus", "despedida"),
    ("xau", "despedida"),
    ("obrigado", "agradecimento"),
    ("obrigada", "agradecimento"),
    ("muito obrigado", "agradecimento"),
    ("valeu", "agradecimento"),
    ("agradeço", "agradecimento"),
    ("quem é você?", "identidade"),
    ("qual é o seu nome?", "identidade"),
    ("como você se chama?", "identidade"),
    ("se apresente", "identidade"),
    ("você é quem?", "identidade"),
    ("o que você pode fazer?", "capacidades"),
    ("quais são suas capacidades?", "capacidades"),
    ("o que você sabe fazer?", "capacidades"),
    ("como você pode ajudar?", "capacidades"),
    ("como você aprende?", "aprendizagem"),
    ("você aprende?", "aprendizagem"),
    ("o que você está aprendendo?", "aprendizagem"),
    ("como você foi treinada?", "aprendizagem"),
    ("de onde vem o seu conhecimento?", "aprendizagem"),
    ("como você guarda o que aprende?", "aprendizagem"),
    ("o que te ensina?", "aprendizagem"),
    ("como você pensa?", "aprendizagem"),
    ("como você funciona por dentro?", "aprendizagem"),
    ("o que é um mamífero?", "pergunta_definicao"),
    ("o que é a água?", "pergunta_definicao"),
    ("o que significa ave?", "pergunta_definicao"),
    ("defina inseto", "pergunta_definicao"),
    ("explique o que é um réptil", "pergunta_definicao"),
    ("me fale sobre o gato", "pergunta_definicao"),
    ("descreva o cachorro", "pergunta_definicao"),
    ("o gato é um mamífero?", "pergunta_relacao"),
    ("o pardal tem penas?", "pergunta_relacao"),
    ("o pinguim voa?", "pergunta_relacao"),
    ("qual a relação entre o gato e o mamífero?", "pergunta_relacao"),
    ("o sapo vive na água?", "pergunta_relacao"),
    ("o carro tem rodas?", "pergunta_relacao"),
    ("qual é o meu nome?", "pergunta_contexto"),
    ("como eu me chamo?", "pergunta_contexto"),
    ("o que eu perguntei antes?", "pergunta_contexto"),
    ("do que estávamos falando?", "pergunta_contexto"),
    ("você lembra o que eu disse?", "pergunta_contexto"),
    ("qual foi minha última pergunta?", "pergunta_contexto"),
    ("qual destes é um mamífero: gato, pardal ou sapo?", "pergunta_composicao"),
    ("o que o gato e o cachorro têm em comum?", "pergunta_composicao"),
    ("o gato e o cachorro têm pelo?", "pergunta_composicao"),
    ("o gato está para o mamífero assim como o pardal está para o quê?",
     "pergunta_composicao"),
    ("quais destes têm asas: pardal, sapo e carro?", "pergunta_composicao"),
    ("quanto é 4 mais 5?", "tarefa_matematica"),
    ("quanto é dois vezes três?", "tarefa_matematica"),
    ("calcule 10 menos 3", "tarefa_matematica"),
    ("qual é a soma de 7 e 8?", "tarefa_matematica"),
    ("quanto vale 12 dividido por 4?", "tarefa_matematica"),
    ("o zorbo é um mamífero", "afirmacao"),
    ("todo flingo tem penas", "afirmacao"),
    ("o gato tem bigodes", "afirmacao"),
    ("o sapo vive na água", "afirmacao"),
    ("nenhum inseto tem pelo", "afirmacao"),
    ("na verdade, o zorbo é uma ave", "correcao"),
    ("não, o zorbo não voa", "correcao"),
    ("você errou isso", "correcao"),
    ("isso está errado", "correcao"),
    ("corrigindo: o flingo é um réptil", "correcao"),
    ("eu quis dizer gato", "correcao"),
    ("tem certeza disso?", "desafio"),
    ("você tem certeza?", "desafio"),
    ("será?", "desafio"),
    ("confirma isso", "desafio"),
    ("é mesmo?", "desafio"),
    ("repita sua resposta", "pedido_autocorrecao"),
    ("corrija sua resposta", "pedido_autocorrecao"),
    ("revise o que você disse", "pedido_autocorrecao"),
    ("verifique sua resposta", "pedido_autocorrecao"),
    ("reformule isso", "pedido_autocorrecao"),
    ("por favor, liste os mamíferos", "pedido"),
    ("mostre exemplos de aves", "pedido"),
    ("me diga uma curiosidade", "pedido"),
    ("quero que você liste os animais", "pedido"),
    ("qual é a capital do Brasil?", "pergunta_geral"),
    ("quantos planetas existem?", "pergunta_geral"),
    ("quem escreveu Dom Casmurro?", "pergunta_geral"),
    ("olá, tudo bem?", "saudacao"),
    ("bom dia, como você está?", "saudacao"),
    ("não sei, pode explicar de novo?", "pedido"),
]

# Conjunto separado para avaliação do classificador (não treina).
HELD_OUT_EXAMPLES: list[tuple[str, str]] = [
    ("eae", "saudacao"),
    ("olá Maria, bom dia!", "saudacao"),
    ("boa noite, tudo bem?", "saudacao"),
    ("falou", "despedida"),
    ("até a próxima", "despedida"),
    ("fique bem, tchau", "despedida"),
    ("muito obrigada pela ajuda", "agradecimento"),
    ("agradeço muito", "agradecimento"),
    ("quem é você no mundo?", "identidade"),
    ("qual o seu nome?", "identidade"),
    ("pode se apresentar?", "identidade"),
    ("o que você consegue fazer?", "capacidades"),
    ("me diga suas habilidades", "capacidades"),
    ("quais são seus recursos?", "capacidades"),
    ("como você adquire conhecimento?", "aprendizagem"),
    ("o que você está estudando?", "aprendizagem"),
    ("me explica como você aprende", "aprendizagem"),
    ("como está se sentindo?", "estado"),
    ("você está tranquila?", "estado"),
    ("o que é fotossíntese?", "pergunta_definicao"),
    ("o que são mamíferos?", "pergunta_definicao"),
    ("me explique o que é uma ave", "pergunta_definicao"),
    ("qual o significado de objeto?", "pergunta_definicao"),
    ("o morcego é mamífero?", "pergunta_relacao"),
    ("a baleia vive na água?", "pergunta_relacao"),
    ("o pinguim tem asas?", "pergunta_relacao"),
    ("como o gato se relaciona com o mamífero?", "pergunta_relacao"),
    ("meu nome é Ana, você lembra?", "pergunta_contexto"),
    ("qual nome eu falei?", "pergunta_contexto"),
    ("sobre o que conversamos?", "pergunta_contexto"),
    ("o que eu acabei de falar?", "pergunta_contexto"),
    ("entre gato, pardal e sapo, qual é um réptil?", "pergunta_composicao"),
    ("o que ave e peixe têm em comum?", "pergunta_composicao"),
    ("o carro e o avião podem transportar?", "pergunta_composicao"),
    ("o martelo está para a ferramenta assim como a banana está para quê?",
     "pergunta_composicao"),
    ("quanto é 8 vezes 7?", "tarefa_matematica"),
    ("some 3 e 9", "tarefa_matematica"),
    ("qual é 15 menos 6?", "tarefa_matematica"),
    ("quanto dá 6 dividido por 2?", "tarefa_matematica"),
    ("o flingo tem escamas", "afirmacao"),
    ("toda ave tem bico", "afirmacao"),
    ("o carro não voa", "afirmacao"),
    ("o zorbo é um réptil", "afirmacao"),
    ("não é isso, o flingo é um peixe", "correcao"),
    ("na verdade o flingo vive na água", "correcao"),
    ("está incorreto", "correcao"),
    ("eu disse outra coisa", "correcao"),
    ("você está seguro disso?", "desafio"),
    ("confirma para mim?", "desafio"),
    ("tem certeza absoluta?", "desafio"),
    ("refaça a resposta", "pedido_autocorrecao"),
    ("confira o que respondeu", "pedido_autocorrecao"),
    ("pode revisar?", "pedido_autocorrecao"),
    ("por gentileza, mostre os mamíferos", "pedido"),
    ("liste três aves", "pedido"),
    ("me dê um exemplo de fruta", "pedido"),
    ("qual a população do Brasil?", "pergunta_geral"),
    ("quem pintou a Mona Lisa?", "pergunta_geral"),
    ("onde fica o deserto do Saara?", "pergunta_geral"),
]

# Regras estruturais: (intenção, regex sobre texto dobrado, peso).
_RULES: list[tuple[str, re.Pattern[str], float]] = [
    ("despedida", re.compile(
        r"\b(?:tchau|adeus|xau|falou|ate logo|ate mais|ate a proxima|"
        r"fique bem)\b"), 3.0),
    ("saudacao", re.compile(
        r"^(?:oi+|ola|eae|e ai|ei|bom dia|boa tarde|boa noite|"
        r"salve)\b"), 3.0),
    ("agradecimento", re.compile(
        r"\b(?:obrigad[oa]|valeu|agradeco|grato|grata)\b"), 3.0),
    ("identidade", re.compile(
        r"\b(?:quem e voce|qual (?:e )?o seu nome|como voce se chama|"
        r"se apresente|se apresentar|qual (?:e )?teu nome|seu nome e|"
        r"como e (?:o )?(?:seu|teu) nome)\b"), 4.0),
    ("capacidades", re.compile(
        r"\b(?:o que voce (?:pode|consegue|sabe) fazer|"
        r"quais (?:sao )?(?:as |os )?(?:suas|tuas|seus|teus) "
        r"(?:capacidades|habilidades|recursos)|"
        r"me diga (?:suas|tuas|seus|teus) (?:habilidades|recursos)|"
        r"como voce pode ajudar|para que voce serve)\b"), 6.0),
    ("aprendizagem", re.compile(
        r"\b(?:como voce (?:aprende|aprendiz|foi treinad[ao]|guarda|"
        r"lembra|funciona|pensa|raciocina|adquire|adquiriu)|"
        r"o que voce (?:esta|ta|está) (?:aprendendo|estudando)|"
        r"voce (?:aprende|esta aprendendo|ta aprendendo)|"
        r"o que te ensina|de onde (?:vem|sai) (?:o )?seu conhecimento)\b"),
     4.0),
    ("estado", re.compile(
        r"\b(?:como (?:voce )?esta|como vai|tudo bem|voce esta (?:bem|tranquil[oa])|"
        r"como se sente)\b"), 2.5),
    ("tarefa_matematica", re.compile(
        r"\b(?:quanto (?:e|vale|da)|qual (?:e )?(?:a )?(?:soma|diferenca|"
        r"produto|resultado)|calcule|some|subtraia|multiplique|divida)\b"),
     3.5),
    ("tarefa_matematica", re.compile(
        r"\b(?:quanto|qual)\b.*\b(?:mais|menos|vezes|dividido|multiplicado|"
        r"soma|diferenca|produto)\b"), 3.5),
    ("pedido_autocorrecao", re.compile(
        r"\b(?:repita (?:sua|a) resposta|corrija (?:sua|a) resposta|"
        r"revise (?:o que voce disse|sua resposta|a resposta)|"
        r"verifique (?:sua|a) resposta|confira (?:o que respondeu|sua resposta)|"
        r"reformule|refaca (?:a resposta|isso)|pode revisar)\b"), 4.0),
    ("desafio", re.compile(
        r"\b(?:tem certeza|voce tem certeza|voce esta seguro|confirma|"
        r"sera\?|e mesmo|prova isso)\b"), 3.0),
    ("correcao", re.compile(
        r"^(?:nao[, ]|na verdade|corrigindo|est[ao] (?:errado|incorreto)|"
        r"voce (?:errou|se enganou)|eu quis dizer|eu disse outra coisa|"
        r"isso (?:esta|e) errado)\b"), 3.5),
    ("pergunta_contexto", re.compile(
        r"\b(?:qual (?:e )?(?:o )?meu nome|como eu me chamo|"
        r"o que eu perguntei|o que eu (?:acabei de )?(?:falei|disse)|"
        r"do que (?:estavamos|estamos) falando|sobre o que conversamos|"
        r"voce lembra (?:o que eu|do que eu|o meu nome|meu nome)|"
        r"qual (?:foi )?(?:a )?minha ultima|qual nome eu falei|"
        r"meu nome (?:e|é).*lembra)\b"), 4.0),
    ("pergunta_composicao", re.compile(
        r"\b(?:em comum|qual destes|quais destes|entre .+, qual|"
        r"assim como|esta para|estao para)\b"), 4.0),
    ("pergunta_composicao", re.compile(
        r"^(?:o |a |os |as )?[a-z]+(?:\s+[a-z]+)?\s+e\s+(?:o |a |os |as )?"
        r"[a-z]+(?:\s+[a-z]+)?\s+(?:sao|tem|possuem|podem|conseguem|"
        r"pertencem)\b.*\?$"), 3.5),
    ("pergunta_definicao", re.compile(
        r"\b(?:o que (?:e|sao|significa|quer dizer)|"
        r"qual (?:e )?o significado de|defina|definicao de|"
        r"explique|me explique|fale sobre|descreva|me diga o que e)\b"), 3.0),
    ("pergunta_relacao", re.compile(
        r"\b(?:qual (?:e )?a relacao entre|como .+ se relaciona com)\b"), 4.0),
    ("pergunta_relacao", re.compile(
        r"^(?!(?:o |a |os |as |um |uma )?(?:que|qual|quais|quem|quanto|"
        r"quantos|quantas|onde|como|quando|meu|minha|seu|sua|seus|suas)\b)"
        r"(?:o |a |os |as |um |uma )?\w[\w\s]*?\s(?:"
        r"e|sao|tem|possuem|possui|pode|podem|consegue|conseguem|"
        r"vive|vivem|mora|moram|produz|produzem|come|comem|"
        r"voa|voam|nada|nadam|late|latem|mia|miam|canta|cantam|"
        r"pula|pulam|rasteja|rastejam)\b.*\?$"), 2.8),
    ("pergunta_relacao", re.compile(
        r"^(?:o que|quais sao as habilidades|o que sabe fazer)\s+.+\s+"
        r"(?:tem|possui|pode fazer|pode|consegue|come|produz)\??$"), 2.8),
    ("pergunta_relacao", re.compile(
        r"^onde\s+.+\s+(?:vive|mora|habita)\??$"), 2.8),
    ("pedido", re.compile(
        r"^(?:por (?:favor|gentileza)|liste|mostre|me (?:de|da|diga|mostre|"
        r"liste|explique)|quero que voce|mons?tre|informe|apresente)\b"), 2.5),
    ("pergunta_geral", re.compile(r"\?$"), 0.8),
    # "Quem é o presidente...?" pergunta sobre terceiros, não sobre a Maria.
    ("pergunta_geral", re.compile(
        r"^quem\s+(?:e|eh|sao)\s+(?!voce\b|te\b)"), 3.0),
    ("afirmacao", re.compile(
        r"^(?:todo|toda|todos|todas|nenhum|nenhuma|o |a |os |as )?"
        r"[a-z][a-z\s]*?\s+(?:e|sao|tem|possuem|possui|pode|podem|"
        r"vive|vivem|mora|moram|produz|produzem|come|comem|voa|voam|"
        r"nada|nadam|late|latem|mia|miam|canta|cantam|pula|pulam|"
        r"rasteja|rastejam|nao)\b[^?]*$"), 2.6),
]


@dataclass
class IntentResult:
    intent: str
    confidence: float
    method: str  # regra | naive_bayes | hibrido


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", fold(text))
    return words


class NaiveBayesIntent:
    def __init__(self, alpha: float = 0.4) -> None:
        self.alpha = alpha
        self.class_counts: Counter[str] = Counter()
        self.word_counts: dict[str, Counter[str]] = {}
        self.total_words: Counter[str] = Counter()
        self.vocab: set[str] = set()

    def fit(self, examples: list[tuple[str, str]]) -> "NaiveBayesIntent":
        for text, label in examples:
            self.class_counts[label] += 1
            bucket = self.word_counts.setdefault(label, Counter())
            tokens = tokenize(text)
            for token in tokens:
                bucket[token] += 1
                self.vocab.add(token)
            # bigramas ajudam em frases curtas ("o que", "tem certeza")
            for a, b in zip(tokens, tokens[1:]):
                bigram = a + "_" + b
                bucket[bigram] += 1
                self.vocab.add(bigram)
            self.total_words[label] += len(tokens) * 2
        return self

    def predict_proba(self, text: str) -> dict[str, float]:
        tokens = tokenize(text)
        features = list(tokens) + [a + "_" + b for a, b in zip(tokens, tokens[1:])]
        total_docs = sum(self.class_counts.values()) or 1
        vocab_size = len(self.vocab) + 1
        log_scores: dict[str, float] = {}
        for label, count in self.class_counts.items():
            score = math.log((count + 1) / (total_docs + len(self.class_counts)))
            denom = self.total_words[label] + self.alpha * vocab_size
            bucket = self.word_counts[label]
            for feature in features:
                score += math.log((bucket.get(feature, 0) + self.alpha) / denom)
            log_scores[label] = score
        max_log = max(log_scores.values()) if log_scores else 0.0
        exp_scores = {k: math.exp(v - max_log) for k, v in log_scores.items()}
        total = sum(exp_scores.values()) or 1.0
        return {k: v / total for k, v in exp_scores.items()}

    def predict(self, text: str) -> tuple[str, float]:
        proba = self.predict_proba(text)
        label = max(proba, key=proba.get)
        return label, proba[label]


class IntentClassifier:
    def __init__(self, examples: list[tuple[str, str]] | None = None) -> None:
        self.model = NaiveBayesIntent().fit(examples or TRAIN_EXAMPLES)

    def rule_scores(self, text: str) -> dict[str, float]:
        folded = fold(text).strip()
        scores: dict[str, float] = {}
        for label, pattern, weight in _RULES:
            if pattern.search(folded):
                scores[label] = scores.get(label, 0.0) + weight
        return scores

    def classify(self, text: str) -> IntentResult:
        folded = fold(text).strip()
        if not folded:
            return IntentResult("pergunta_geral", 0.2, "regra")
        rules = self.rule_scores(folded)
        nb_proba = self.model.predict_proba(folded)
        nb_label, nb_conf = max(nb_proba.items(), key=lambda kv: kv[1])
        # Regra forte domina; regra fraca + NB pode desempatar.
        if rules:
            best_rule = max(rules, key=rules.get)
            best_score = rules[best_rule]
            if best_score >= 2.5:
                # NB concordando aumenta a confiança.
                conf = min(0.99, 0.55 + 0.1 * best_score +
                           (0.2 if nb_label == best_rule else 0.0))
                return IntentResult(best_rule, round(conf, 3), "regra")
            # score fraco: combina com o NB
            combined: dict[str, float] = {}
            for label in set(rules) | set(nb_proba):
                rule_part = rules.get(label, 0.0)
                nb_part = nb_proba.get(label, 0.0) * 4.0
                combined[label] = rule_part + nb_part
            best = max(combined, key=combined.get)
            method = "hibrido"
            conf = min(0.95, 0.5 + 0.1 * combined[best])
            return IntentResult(best, round(conf, 3), method)
        # Sem regra: NB puro, mas pergunta sem sinal vira pergunta_geral.
        label = nb_label
        if folded.endswith("?") and nb_conf < 0.45:
            label = "pergunta_geral"
            nb_conf = max(nb_conf, 0.4)
        return IntentResult(label, round(nb_conf, 3), "naive_bayes")

    def evaluate(self, examples: list[tuple[str, str]] | None = None
                 ) -> dict:
        examples = examples or HELD_OUT_EXAMPLES
        total = len(examples)
        correct = 0
        per_class: dict[str, list[int]] = {}
        errors: list[dict] = []
        for text, expected in examples:
            result = self.classify(text)
            hit = result.intent == expected
            correct += int(hit)
            stats = per_class.setdefault(expected, [0, 0])
            stats[1] += 1
            if hit:
                stats[0] += 1
            else:
                errors.append({
                    "texto": text,
                    "esperado": expected,
                    "previsto": result.intent,
                    "confianca": result.confidence,
                    "metodo": result.method,
                })
        return {
            "acuracia": round(correct / total, 4) if total else 0.0,
            "corretos": correct,
            "total": total,
            "por_intencao": {
                label: {
                    "acuracia": round(c / t, 4),
                    "corretos": c,
                    "total": t,
                }
                for label, (c, t) in sorted(per_class.items())
            },
            "erros": errors,
        }


def classify_intent(text: str) -> IntentResult:
    return _DEFAULT_CLASSIFIER.classify(text)


_DEFAULT_CLASSIFIER = IntentClassifier()
