"""Genoma que define a forma de um transformer conforme o orçamento.

Mesma filosofia da v1/v2 — poucos genes, desenvolvimento preenche a
memória disponível — mas o corpo agora é um transformer de verdade:
profundidade, cabeças de atenção, contexto e largura da FFN saem dos
genes; d_model é resolvido para caber no orçamento de parâmetros.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

GENES = ("depth", "heads", "context", "ffn_ratio", "dropout", "learning_rate")


@dataclass
class TransformerShape:
    d_model: int
    n_layer: int
    n_head: int
    context: int
    ffn_dim: int
    dropout: float
    learning_rate: float
    params: int

    def describe(self) -> str:
        return (
            f"d_model={self.d_model} camadas={self.n_layer} cabecas={self.n_head} "
            f"contexto={self.context} ffn={self.ffn_dim} params={self.params:,}"
        )


def random_genome(rng: random.Random) -> dict[str, float]:
    return {gene: rng.random() for gene in GENES}


def mutate(genome: dict[str, float], rng: random.Random, scale: float = 0.15) -> dict[str, float]:
    child = {}
    for gene, value in genome.items():
        if rng.random() < 0.7:
            value = min(1.0, max(0.0, value + rng.gauss(0, scale)))
        child[gene] = value
    return child


def _params(vocab: int, d: int, layers: int, context: int, ffn: int) -> int:
    embedding = vocab * d + context * d
    per_layer = 4 * d * d + 2 * d * ffn + 9 * d + ffn
    head = d * vocab  # sem weight tying, para a conta ser honesta
    return embedding + layers * per_layer + head + d


def develop(genome: dict[str, float], budget_kib: int, vocab_size: int) -> TransformerShape:
    """Desdobra o genoma num transformer que cabe no orçamento (float32)."""
    layers = 2 + round(genome["depth"] * 10)            # 2..12
    context = 128 * (2 ** round(genome["context"] * 3))  # 128..1024
    ffn_ratio = 2.0 + genome["ffn_ratio"] * 2.0          # 2x..4x
    dropout = genome["dropout"] * 0.2
    lr = 10 ** (-4.0 + genome["learning_rate"] * 1.3)    # 1e-4 .. 2e-3
    budget_params = budget_kib * 1024 // 4

    # Maior d_model múltiplo de 32 que cabe no orçamento.
    best = 32
    d = 32
    while d <= 2048:
        ffn = int(d * ffn_ratio)
        if _params(vocab_size, d, layers, context, ffn) <= budget_params:
            best = d
            d += 32
        else:
            break
    d = best
    ffn = int(d * ffn_ratio)
    max_heads = max(1, d // 32)
    heads = 1 + round(genome["heads"] * (max_heads - 1)) if max_heads > 1 else 1
    # n_head precisa dividir d_model.
    while d % heads != 0:
        heads -= 1
    return TransformerShape(
        d_model=d,
        n_layer=layers,
        n_head=heads,
        context=context,
        ffn_dim=ffn,
        dropout=dropout,
        learning_rate=lr,
        params=_params(vocab_size, d, layers, context, ffn),
    )


def batch_for_context(context: int, token_budget: int = 8192) -> int:
    """Batch que mantém os tokens por passo constantes entre contextos.

    Sem isto, comparar genomas após o mesmo número de passos é injusto:
    com batch fixo, um genoma de contexto 1024 lê 8x mais tokens por
    passo que um de contexto 128, e a seleção premia quem comeu mais,
    não quem aprende melhor. Com o orçamento de tokens fixo, todos
    leem a mesma quantidade; o que muda é só a forma do corpo.
    """
    return max(2, token_budget // max(1, context))


def crossover(a: dict[str, float], b: dict[str, float],
              rng: random.Random) -> dict[str, float]:
    """Filho herda cada gene de um dos pais, com média ocasional."""
    child = {}
    for gene in GENES:
        r = rng.random()
        child[gene] = a[gene] if r < 0.4 else b[gene] if r < 0.8 else (a[gene] + b[gene]) / 2
    return child
