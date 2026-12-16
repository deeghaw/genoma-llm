"""Genoma V5: genética reguladora que desenvolve organismos modulares.

Diferença em relação à V4 (6 genes -> um transformer denso uniforme):

  - mais genes, com papéis separados: estrutura (profundidade, cabeças,
    contexto, FFN), especialização (mistura de Experts / top-k), e
    regulação (dropout, init, lr, weight decay, plasticidade de
    embedding/cabeça, padrão de inicialização);
  - o genoma não diz "quantas camadas" só — diz que FRAÇÃO dos blocos
    pode ser MoE e quantos experts cada um pode ter. Um organismo pode
    ter centenas de milhões de parâmetros totais e poucos ativos por
    token, o que é o caminho para escalar além da VRAM;
  - `develop()` devolve um OrganismSpec com contagem honesta de
    parâmetros totais E ativos (por token), não só um shape.

Tudo continua determinístico: mesmo genoma + mesmo vocabulário +
mesmo orçamento -> mesmo organismo, bit a bit na forma.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass

GENE_NAMES = [
    # estrutura
    "depth",        # blocos: 2..24
    "heads",        # preferência de cabeças: 1..8
    "context",      # janela de contexto: 128..2048
    "ffn_ratio",    # largura da FFN em múltiplos de d_model: 1.5..4.0
    "experts",      # experts por bloco FFN: 1, 2, 4, 8 ou 16
    "topk",         # experts ativos por token: 1 ou 2
    "moe_frac",     # fração dos blocos que usam MoE (0..1)
    # regulação
    "dropout",      # 0..0.3
    "init_scale",   # escala dos pesos ao nascer: 0.5..2.0
    "learning_rate",  # log10: 1e-4 .. 1e-2
    "weight_decay",   # log10: 1e-5 .. 1e-2
    "plasticity",     # multiplicador de lr de tok/head: 0.25..2.0
    "pattern",        # estilo de init: <0.5 aleatório, >=0.5 padrão hash
]

EXPERT_CHOICES = (1, 2, 4, 8, 16)

DEFAULT_GENES = [
    0.35,  # depth -> ~10 blocos
    0.45,  # heads -> ~4
    0.55,  # context -> ~724? resolve abaixo (128*2^2=512..1024)
    0.50,  # ffn_ratio -> 2.75
    0.15,  # experts -> 2 (quase denso; MoE é opção, não obrigação)
    0.30,  # topk -> 1
    0.20,  # moe_frac -> ~20% dos blocos MoE
    0.50,  # dropout -> 0.15
    0.50,  # init_scale -> 1.25
    0.55,  # learning_rate -> ~1.8e-3
    0.40,  # weight_decay -> ~1e-3.8
    0.50,  # plasticity -> 1.125
    0.40,  # pattern -> aleatório
]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def _hash01(*parts: int) -> float:
    """Uniforme determinístico em [0,1) a partir de inteiros."""
    x = 0
    for k, p in enumerate(parts):
        x = (x * 1000003 + (p + 1) * (2654435761 + k * 97)) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 33
    return (x & 0xFFFFFF) / 0x1000000


@dataclass(frozen=True)
class GenomeV5:
    """Genes normalizados em [0,1]. A decodificação mora em develop()."""

    genes: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.genes) != len(GENE_NAMES):
            raise ValueError(
                f"genoma V5 precisa de {len(GENE_NAMES)} genes, "
                f"veio {len(self.genes)}"
            )
        object.__setattr__(self, "genes", tuple(_clamp01(g) for g in self.genes))

    @classmethod
    def default(cls) -> "GenomeV5":
        return cls(tuple(DEFAULT_GENES))

    @classmethod
    def random(cls, rng: random.Random) -> "GenomeV5":
        return cls(tuple(rng.random() for _ in GENE_NAMES))

    @property
    def size_bytes(self) -> int:
        return len(self.genes) * 4

    def _g(self, name: str) -> float:
        return self.genes[GENE_NAMES.index(name)]

    # -- decodificação ----------------------------------------------------
    @property
    def n_layer(self) -> int:
        return 2 + round(self._g("depth") * 22)          # 2..24

    @property
    def n_head_pref(self) -> int:
        return 1 + round(self._g("heads") * 7)           # 1..8

    @property
    def context(self) -> int:
        return 128 * (2 ** round(self._g("context") * 4))  # 128..2048

    @property
    def ffn_ratio(self) -> float:
        return 1.5 + self._g("ffn_ratio") * 2.5          # 1.5..4.0

    @property
    def n_experts(self) -> int:
        return EXPERT_CHOICES[min(len(EXPERT_CHOICES) - 1,
                                   int(self._g("experts") * len(EXPERT_CHOICES)))]

    @property
    def top_k(self) -> int:
        k = 1 + (1 if self._g("topk") > 0.5 else 0)
        return max(1, min(k, self.n_experts))

    @property
    def moe_fraction(self) -> float:
        return self._g("moe_frac")

    @property
    def dropout(self) -> float:
        return self._g("dropout") * 0.3                  # 0..0.3

    @property
    def init_scale(self) -> float:
        return 0.5 + 1.5 * self._g("init_scale")        # 0.5..2.0

    @property
    def learning_rate(self) -> float:
        return 10 ** (-4.0 + 2.0 * self._g("learning_rate"))  # 1e-4..1e-2

    @property
    def weight_decay(self) -> float:
        return 10 ** (-5.0 + 3.0 * self._g("weight_decay"))   # 1e-5..1e-2

    @property
    def embed_lr_mult(self) -> float:
        """Plasticidade diferenciada: embeddings/cabeça podem aprender
        numa velocidade diferente do corpo (gene 'plasticity')."""
        return 0.25 + 1.75 * self._g("plasticity")       # 0.25..2.0

    @property
    def pattern_init(self) -> bool:
        return self._g("pattern") >= 0.5

    def moe_mask(self) -> tuple[bool, ...]:
        """Quais blocos nascem MoE. Determinístico por genoma: o sal
        vem do gene 'heads', então genomas diferentes distribuem a
        especialização em posições diferentes."""
        n = self.n_layer
        if self.n_experts <= 1:
            return (False,) * n
        salt = round(self._g("heads") * 1000)
        return tuple(
            _hash01(i + 1, salt, round(self.moe_fraction * 100))
            < self.moe_fraction
            for i in range(n)
        )

    # -- variação ---------------------------------------------------------
    def mutate(self, rng: random.Random, sigma: float = 0.12,
               rate: float = 0.30) -> "GenomeV5":
        genes = [
            _clamp01(g + rng.gauss(0.0, sigma)) if rng.random() < rate else g
            for g in self.genes
        ]
        return GenomeV5(tuple(genes))

    def crossover(self, other: "GenomeV5", rng: random.Random) -> "GenomeV5":
        """Uniforme por gene, com média ocasional — herança de blocos
        regulatórios inteiros em vez de média de tudo."""
        genes = []
        for a, b in zip(self.genes, other.genes):
            r = rng.random()
            genes.append(a if r < 0.4 else b if r < 0.8 else (a + b) / 2)
        return GenomeV5(tuple(genes))

    def genome_id(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    # -- serialização -----------------------------------------------------
    def to_dict(self) -> dict[str, float]:
        return {name: round(g, 6) for name, g in zip(GENE_NAMES, self.genes)}

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "GenomeV5":
        return cls(tuple(float(data[name]) for name in GENE_NAMES))
