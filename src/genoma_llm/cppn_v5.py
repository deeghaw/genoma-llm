"""CPPN V5: inicialização indireta de pesos para organismos modulares.

A V3 já tinha uma CPPN que gerava os pesos de uma MLP esparsa. Aqui a
mesma ideia é levada ao organismo V5: uma rede pequena e determinística
recebe coordenadas de um tensor (posição de entrada, posição de saída,
diferença, profundidade do bloco, tipo do tensor e fatia do expert) e
devolve o padrão inicial daquele tensor.

O genoma continua sendo pequeno: o que a CPPN guarda é um programa de
desenvolvimento (os pesos da própria CPPN), não os milhões de pesos do
fenótipo. O uso é opcional (`cppn_seed` em `OrganismV5` / `--cppn-init`
no trainer) para não mudar o comportamento dos checkpoints existentes:
sem CPPN o organismo nasce com a inicialização aleatória/pattern de
sempre; com CPPN os tensores 2-D+ nascem de um padrão espacial
reproduzível cuja variância é normalizada para a do init original.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random

import numpy as np

INPUT_DIM = 6
HIDDEN_DIM = 12
# 6->12, 12->12, 12->1 (mesma topologia enxuta da CPPN v3)
GENOME_LENGTH = (
    INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM
    + HIDDEN_DIM * HIDDEN_DIM + HIDDEN_DIM
    + HIDDEN_DIM + 1
)


def cppn_seed_from_genome(genome) -> int:
    """Semente estável derivada do genoma V5 (mesmo genoma -> mesma CPPN)."""
    digest = hashlib.sha256(genome.genome_id().encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


@dataclass(frozen=True)
class CPPNV5:
    """Rede de padrões pequena: coordenadas -> valor em [-1, 1]."""

    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.weights) != GENOME_LENGTH:
            raise ValueError(
                f"genoma CPPN V5 precisa de {GENOME_LENGTH} pesos, "
                f"veio {len(self.weights)}"
            )

    @classmethod
    def from_seed(cls, seed: int) -> "CPPNV5":
        rng = random.Random(int(seed))
        return cls(tuple(rng.gauss(0.0, 0.9)
                         for _ in range(GENOME_LENGTH)))

    @classmethod
    def from_genome(cls, genome) -> "CPPNV5":
        return cls.from_seed(cppn_seed_from_genome(genome))

    def _matrices(self):
        w = np.array(self.weights, dtype=np.float32)
        pos = 0

        def take(shape):
            nonlocal pos
            size = int(np.prod(shape))
            matrix = w[pos:pos + size].reshape(shape)
            pos += size
            return matrix

        w1 = take((HIDDEN_DIM, INPUT_DIM))
        b1 = take((HIDDEN_DIM,))
        w2 = take((HIDDEN_DIM, HIDDEN_DIM))
        b2 = take((HIDDEN_DIM,))
        w3 = take((1, HIDDEN_DIM))
        b3 = take((1,))
        return (w1, b1), (w2, b2), (w3, b3)

    def query(self, coords: np.ndarray) -> np.ndarray:
        """coords: (N, 6) -> (N,), em [-1, 1] via tanh."""
        (w1, b1), (w2, b2), (w3, b3) = self._matrices()
        out = np.empty(len(coords), dtype=np.float32)
        chunk = 262_144
        for start in range(0, len(coords), chunk):
            x = coords[start:start + chunk].astype(np.float32, copy=False)
            h = np.sin(x @ w1.T + b1)
            h = np.tanh(h @ w2.T + b2)
            out[start:start + chunk] = np.tanh(h @ w3.T + b3)[:, 0]
        return out

    def generate(self, shape: tuple[int, ...], layer_frac: float = 0.0,
                 kind: float = 0.0) -> np.ndarray:
        """Gera um tensor com `shape` (2-D ou 3-D com experts no eixo 0)."""
        if len(shape) == 2:
            n_out, n_in = shape
            coords = _coords(n_out, n_in, layer_frac, kind, 0.0)
            return self.query(coords).reshape(shape).astype(np.float32)
        if len(shape) == 3:
            n_experts, n_out, n_in = shape
            slices = []
            for expert in range(n_experts):
                expert_frac = (expert / max(1, n_experts - 1)
                               if n_experts > 1 else 0.0)
                coords = _coords(n_out, n_in, layer_frac, kind,
                                 expert_frac)
                slices.append(
                    self.query(coords).reshape(n_out, n_in))
            return np.stack(slices, axis=0).astype(np.float32)
        raise ValueError(
            f"CPPN V5 só inicializa tensores 2-D/3-D; veio {shape}")


def _coords(n_out: int, n_in: int, layer_frac: float, kind: float,
            expert_frac: float) -> np.ndarray:
    pos_out = (np.arange(n_out) / max(1, n_out - 1)).astype(np.float32)
    pos_in = (np.arange(n_in) / max(1, n_in - 1)).astype(np.float32)
    grid_out, grid_in = np.meshgrid(pos_out, pos_in, indexing="ij")
    count = n_out * n_in
    return np.stack(
        [
            grid_in.ravel(),
            grid_out.ravel(),
            (grid_in - grid_out).ravel(),
            np.full(count, layer_frac, dtype=np.float32),
            np.full(count, kind, dtype=np.float32),
            np.full(count, expert_frac, dtype=np.float32),
        ],
        axis=1,
    )


def _classify_parameter(name: str, shape: tuple[int, ...],
                        n_layer: int) -> tuple[float, float]:
    """(kind, layer_frac) determinísticos a partir do nome do tensor."""
    if name in ("tok.weight", "pos.weight"):
        return 1.0, 0.0
    if name == "head.weight":
        return 2.0, 1.0
    if name.startswith("blocks."):
        parts = name.split(".")
        try:
            index = int(parts[1])
        except (IndexError, ValueError):
            return 0.0, 0.5
        frac = (index + 1.0) / (n_layer + 1.0)
        if ".ffn.router." in name:
            return 5.0, frac
        if ".ffn." in name:
            if len(shape) == 3:
                return 4.0, frac + 0.5 / (n_layer + 1.0)
            return 0.0, frac + 0.5 / (n_layer + 1.0)
        return 0.0, frac
    if name.startswith("ln."):
        return 0.0, 1.0
    return 0.0, 0.5


def apply_cppn_init(model, cppn: CPPNV5, strength: float = 1.0) -> int:
    """Mistura o padrão da CPPN nos tensores 2-D+ do organismo.

    `strength` em [0, 1]: 1 substitui o tensor pelo padrão normalizado
    para a variância atual; valores intermediários interpolam com a
    inicialização original. A escala fan-in do init existente (e o gene
    `init_scale`) é preservada porque cada tensor mantém seu desvio-padrão.
    Retorna o número de tensores inicializados.
    """
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("strength da CPPN precisa estar em [0, 1]")
    import torch

    n_layer = len(getattr(model, "blocks", []))
    touched = 0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.ndim < 2:
                continue
            kind, layer_frac = _classify_parameter(
                name, tuple(parameter.shape), n_layer)
            values = cppn.generate(
                tuple(parameter.shape), layer_frac=layer_frac, kind=kind)
            pattern = torch.from_numpy(values).to(
                device=parameter.device, dtype=parameter.dtype)
            pattern_std = pattern.float().std()
            current_std = parameter.detach().float().std()
            if float(pattern_std) > 1e-6:
                pattern = pattern * (current_std / pattern_std)
            if strength >= 1.0:
                parameter.copy_(pattern)
            else:
                parameter.mul_(1.0 - strength).add_(pattern, alpha=strength)
            touched += 1
    return touched
