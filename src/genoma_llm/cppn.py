"""CPPN: o genoma que gera os pesos (v3).

Nas v1/v2, o genoma definia a FORMA da rede e os pesos nasciam
aleatorios, aprendidos por gradiente. Aqui o genoma e uma redezinha
(CPPN, Compositional Pattern Producing Network, estilo HyperNEAT) que
recebe as coordenadas de uma conexao -- posicao do neuronio de origem,
posicao do destino, camada -- e devolve o peso daquela conexao.

O fenotipo inteiro (embeddings, pesos, vieses, saida) nasce do genoma,
em qualquer orcamento: a mesma CPPN gera a rede de 64 KiB e a de
16 MiB, so muda quantas coordenadas a gente pergunta.

Dois usos sao testados na v3:
  - CPPN puro: nenhum treino por gradiente, so evolucao do genoma.
  - CPPN-init: pesos gerados como ponto de partida, depois treino normal.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from .develop import Architecture

# Entradas da CPPN: pos_origem, pos_destino, diferenca, camada, vies, tipo
# (tipo: 0 = peso oculto, 1 = embedding, 2 = saida, 3 = vies)
INPUT_DIM = 6
HIDDEN_DIM = 12
# 6->12, 12->12, 12->1 (pesos + vieses)
GENOME_LENGTH = (
    INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM
    + HIDDEN_DIM * HIDDEN_DIM + HIDDEN_DIM
    + HIDDEN_DIM + 1
)


@dataclass(frozen=True)
class CPPNGenome:
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.weights) != GENOME_LENGTH:
            raise ValueError(
                f"genoma CPPN precisa de {GENOME_LENGTH} pesos, veio {len(self.weights)}"
            )

    @classmethod
    def random(cls, rng: random.Random, scale: float = 1.0) -> "CPPNGenome":
        return cls(tuple(rng.gauss(0.0, scale) for _ in range(GENOME_LENGTH)))

    @property
    def size_bytes(self) -> int:
        return len(self.weights) * 4  # float32

    def mutate(
        self, rng: random.Random, sigma: float = 0.25, rate: float = 0.25
    ) -> "CPPNGenome":
        return CPPNGenome(
            tuple(
                w + rng.gauss(0.0, sigma) if rng.random() < rate else w
                for w in self.weights
            )
        )

    def crossover(self, other: "CPPNGenome", rng: random.Random) -> "CPPNGenome":
        return CPPNGenome(
            tuple(a if rng.random() < 0.5 else b
                  for a, b in zip(self.weights, other.weights))
        )

    def _matrices(self):
        w = np.array(self.weights, dtype=np.float32)
        pos = 0

        def take(shape):
            nonlocal pos
            size = int(np.prod(shape))
            matrix = w[pos : pos + size].reshape(shape)
            pos += size
            return matrix

        w1 = take((HIDDEN_DIM, INPUT_DIM)); b1 = take((HIDDEN_DIM,))
        w2 = take((HIDDEN_DIM, HIDDEN_DIM)); b2 = take((HIDDEN_DIM,))
        w3 = take((1, HIDDEN_DIM)); b3 = take((1,))
        return (w1, b1), (w2, b2), (w3, b3)

    def query(self, coords: np.ndarray) -> np.ndarray:
        """coords: (N, 6) -> pesos brutos (N,), em [-1, 1] via tanh."""
        (w1, b1), (w2, b2), (w3, b3) = self._matrices()
        out = np.empty(len(coords), dtype=np.float32)
        chunk = 262_144
        for start in range(0, len(coords), chunk):
            x = coords[start : start + chunk].astype(np.float32)
            h = np.sin(x @ w1.T + b1)          # seno: padroes periodicos
            h = np.tanh(h @ w2.T + b2)
            out[start : start + chunk] = np.tanh(h @ w3.T + b3)[:, 0]
        return out


def _coords(n_out: int, n_in: int, layer_frac: float, kind: float) -> np.ndarray:
    pos_out = (np.arange(n_out) / max(1, n_out - 1)).astype(np.float32)
    pos_in = (np.arange(n_in) / max(1, n_in - 1)).astype(np.float32)
    grid_out, grid_in = np.meshgrid(pos_out, pos_in, indexing="ij")
    coords = np.stack(
        [
            grid_in.ravel(),
            grid_out.ravel(),
            (grid_out - grid_in).ravel(),
            np.full(n_out * n_in, layer_frac, dtype=np.float32),
            np.ones(n_out * n_in, dtype=np.float32),
            np.full(n_out * n_in, kind, dtype=np.float32),
        ],
        axis=1,
    )
    return coords


def _hash_noise(shape: tuple[int, int], salt: int) -> np.ndarray:
    """Ruido deterministico ~N(0,1) a partir das coordenadas (sem guardar nada)."""
    n_out, n_in = shape
    i = np.arange(n_out, dtype=np.uint32)[:, None]
    j = np.arange(n_in, dtype=np.uint32)[None, :]
    total = np.zeros(shape, dtype=np.float32)
    for k in range(2):
        x = (i + 1 + salt * 7919 + k * 104729) * np.uint32(374761393) \
            + (j + 1) * np.uint32(668265263)
        x = (x ^ (x >> np.uint32(13))) * np.uint32(1274126177)
        total += (x & np.uint32(0xFFFFFF)).astype(np.float32) / np.float32(0x1000000)
    return (total - 1.0) * np.float32(math.sqrt(6.0))


def _mix_noise(weights: np.ndarray, noise: float, salt: int) -> np.ndarray:
    """Mistura ruido de desenvolvimento: quebra a simetria da CPPN.

    Sem ruido, pesos de neuronios vizinhos sao quase identicos (funcao
    suave das coordenadas) e a rede nasce com posto efetivo baixo --
    na rodada leve da v3, CPPN puro perdeu ate para o acaso e CPPN-init
    perdeu para init aleatorio. Biologia tambem tem ruido de
    desenvolvimento; aqui ele e deterministico, derivado das
    coordenadas, sem informacao extra guardada no genoma.
    """
    if noise <= 0:
        return weights
    std = float(weights[weights != 0].std()) if np.any(weights != 0) else 0.1
    mixed = (1.0 - noise * 0.5) * weights + noise * std * _hash_noise(weights.shape, salt)
    return mixed.astype(np.float32)


def generate_weights(
    genome: CPPNGenome, arch: Architecture, noise: float = 0.7
) -> dict:
    """Desdobra a CPPN em todos os pesos da rede desenvolvida."""
    depth = len(arch.hidden_dims)
    sizes = [arch.input_dim, *arch.hidden_dims]

    # Embeddings (tipo 1): token x dimensao
    emb_coords = _coords(arch.vocab_size, arch.embedding_dim, 0.0, 1.0)
    embedding = _mix_noise(
        genome.query(emb_coords).reshape(arch.vocab_size, arch.embedding_dim) * 0.5,
        noise, salt=11,
    )

    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for layer in range(depth):
        n_in, n_out = sizes[layer], sizes[layer + 1]
        layer_frac = (layer + 1) / (depth + 1)
        coords = _coords(n_out, n_in, layer_frac, 0.0)
        scale = arch.init_scale * math.sqrt(2.0 / (n_in + n_out)) * 2.0
        w = genome.query(coords).reshape(n_out, n_in) * scale
        w = _mix_noise(w, noise, salt=100 + layer)
        w = w * np.array(arch.masks[layer], dtype=np.float32)
        weights.append(w.astype(np.float32))
        bias_coords = _coords(n_out, 1, layer_frac, 3.0)
        biases.append((genome.query(bias_coords) * 0.1).astype(np.float32))

    last = arch.hidden_dims[-1]
    out_coords = _coords(arch.vocab_size, last, 1.0, 2.0)
    out_w = genome.query(out_coords).reshape(arch.vocab_size, last)
    out_w = _mix_noise(
        (out_w * math.sqrt(1.0 / last) * 2.0).astype(np.float32), noise, salt=999
    )
    out_b = (genome.query(_coords(arch.vocab_size, 1, 1.0, 3.0)) * 0.1).astype(
        np.float32
    )
    return {
        "embedding": embedding.astype(np.float32),
        "weights": weights,
        "biases": biases,
        "out_w": out_w,
        "out_b": out_b,
    }
