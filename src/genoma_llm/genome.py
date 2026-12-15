"""O genoma: um conjunto pequeno de genes que descreve COMO a rede cresce.

Analogia central do experimento:
  - genoma (genotipo)  -> dezenas de bytes, regras de desenvolvimento
  - rede   (fenotipo)  -> milhares/milhoes de parametros, gerada a partir
                          do genoma + orcamento de memoria disponivel

Nenhum gene diz "o neuronio 417 conecta no 902". Os genes dizem coisas
como "conecte com densidade X, prefira vizinhos proximos, diferencie
Y% das celulas em tanh". A estrutura concreta emerge do desenvolvimento.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

GENE_NAMES = [
    "depth",            # quantas camadas ocultas nascem (1..3)
    "context",          # quantos caracteres de contexto a rede enxerga (3..6)
    "embedding_share",  # fracao do orcamento gasta em embeddings
    "width_ratio",      # como a largura muda de camada para camada
    "density",          # densidade das conexoes (esparsidade)
    "locality",         # preferencia por conectar vizinhos proximos
    "act_tanh",         # proporcao de celulas que viram tanh
    "act_relu",         # proporcao de celulas que viram relu
    "act_sigmoid",      # proporcao de celulas que viram sigmoid
    "init_scale",       # escala inicial dos pesos ao "nascer"
    "learning_rate",    # velocidade de aprendizado (escala log)
    "weight_decay",     # "apoptose" suave: pesos inuteis encolhem (escala log)
]

# Genoma inicial sensato, desenhado a mao. A evolucao parte daqui e de
# genomas aleatorios, e pode afastar-se dele o quanto quiser.
DEFAULT_GENES = [
    0.40,  # depth -> 2 camadas
    0.30,  # context -> 4 caracteres
    0.45,  # embedding_share
    0.55,  # width_ratio
    0.75,  # density
    0.35,  # locality
    0.70,  # act_tanh
    0.30,  # act_relu
    0.10,  # act_sigmoid
    0.35,  # init_scale
    0.65,  # learning_rate
    0.30,  # weight_decay
]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


@dataclass(frozen=True)
class Genome:
    """Genes normalizados em [0, 1]. A decodificacao mora nas propriedades."""

    genes: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.genes) != len(GENE_NAMES):
            raise ValueError(
                f"genoma precisa de {len(GENE_NAMES)} genes, veio {len(self.genes)}"
            )
        object.__setattr__(self, "genes", tuple(_clamp01(g) for g in self.genes))

    # -- construtores -----------------------------------------------------
    @classmethod
    def default(cls) -> "Genome":
        return cls(tuple(DEFAULT_GENES))

    @classmethod
    def random(cls, rng: random.Random) -> "Genome":
        return cls(tuple(rng.random() for _ in GENE_NAMES))

    # -- tamanho ----------------------------------------------------------
    @property
    def size_bytes(self) -> int:
        """Tamanho do genoma se guardado como float32."""
        return len(self.genes) * 4

    # -- decodificacao (genotipo -> regras de desenvolvimento) ------------
    def _g(self, name: str) -> float:
        return self.genes[GENE_NAMES.index(name)]

    @property
    def depth(self) -> int:
        return 1 + int(self._g("depth") * 2.999)

    @property
    def context(self) -> int:
        return 3 + int(self._g("context") * 3.999)

    @property
    def embedding_share(self) -> float:
        return 0.05 + 0.35 * self._g("embedding_share")

    @property
    def width_ratio(self) -> float:
        return 0.5 + 0.8 * self._g("width_ratio")

    @property
    def density(self) -> float:
        return 0.15 + 0.85 * self._g("density")

    @property
    def locality(self) -> float:
        return self._g("locality")

    @property
    def activation_mix(self) -> dict[str, float]:
        raw = {
            "tanh": self._g("act_tanh") + 0.05,
            "relu": self._g("act_relu") + 0.05,
            "sigmoid": self._g("act_sigmoid") + 0.05,
        }
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}

    @property
    def init_scale(self) -> float:
        return 0.5 + 1.5 * self._g("init_scale")

    @property
    def learning_rate(self) -> float:
        return 10 ** (-2.3 + 1.3 * self._g("learning_rate"))

    @property
    def weight_decay(self) -> float:
        return 10 ** (-5.0 + 3.0 * self._g("weight_decay"))

    # -- variacao (mutacao e recombinacao) --------------------------------
    def mutate(
        self, rng: random.Random, sigma: float = 0.15, rate: float = 0.35
    ) -> "Genome":
        genes = [
            _clamp01(g + rng.gauss(0.0, sigma)) if rng.random() < rate else g
            for g in self.genes
        ]
        return Genome(tuple(genes))

    def crossover(self, other: "Genome", rng: random.Random) -> "Genome":
        genes = [
            a if rng.random() < 0.5 else b
            for a, b in zip(self.genes, other.genes)
        ]
        return Genome(tuple(genes))

    # -- serializacao -----------------------------------------------------
    def to_dict(self) -> dict[str, float]:
        return {name: round(g, 6) for name, g in zip(GENE_NAMES, self.genes)}

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "Genome":
        return cls(tuple(float(data[name]) for name in GENE_NAMES))
