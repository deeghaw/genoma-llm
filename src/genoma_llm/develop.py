"""Desenvolvimento: genoma + orcamento de memoria -> arquitetura concreta.

Este e o coracao da ideia. O mesmo genoma, dado um orcamento maior,
"desdobra-se" numa rede maior: mais neuronios, mesma receita. O orcamento
conta parametros em float32 (4 bytes cada), incluindo embeddings, pesos
nao-nulos, vieses e a camada de saida. A mascara de conexoes nao ocupa
memoria no modelo teorico porque ela e regeneravel a partir do genoma e
das posicoes das celulas -- igual ao corpo, que nao guarda a planta de
cada celula, so as regras que a geraram.
"""

from __future__ import annotations

from dataclasses import dataclass

from .genome import Genome

BYTES_PER_PARAM = 4  # float32


def _hash01(layer: int, i: int, j: int) -> float:
    """Uniforme deterministico em [0, 1) a partir das posicoes das celulas."""
    x = (i + 1) * 374761393 + (j + 1) * 668265263 + (layer + 1) * 2246822519
    x &= 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return (x & 0xFFFFFF) / 0x1000000


@dataclass
class Architecture:
    vocab_size: int
    context: int
    embedding_dim: int
    hidden_dims: tuple[int, ...]
    masks: tuple[list[list[bool]], ...]        # por camada: [saida][entrada]
    activations: tuple[list[str], ...]         # por camada, por neuronio
    param_count: int
    budget_params: int
    learning_rate: float
    weight_decay: float
    init_scale: float

    @property
    def input_dim(self) -> int:
        return self.context * self.embedding_dim

    @property
    def budget_bytes(self) -> int:
        return self.budget_params * BYTES_PER_PARAM

    @property
    def size_bytes(self) -> int:
        return self.param_count * BYTES_PER_PARAM

    def describe(self) -> str:
        layers = " -> ".join(str(d) for d in self.hidden_dims)
        return (
            f"contexto={self.context} emb={self.embedding_dim} "
            f"ocultas=[{layers}] params={self.param_count} "
            f"({self.size_bytes / 1024:.1f} KiB de {self.budget_bytes / 1024:.0f} KiB)"
        )


def _make_mask(
    layer: int, n_out: int, n_in: int, density: float, locality: float
) -> list[list[bool]]:
    if n_out * n_in > 100_000:
        try:
            import numpy as np
        except ImportError:
            pass
        else:
            i = np.arange(n_out, dtype=np.uint32)[:, None]
            j = np.arange(n_in, dtype=np.uint32)[None, :]
            x = (i + 1) * np.uint32(374761393) + (j + 1) * np.uint32(668265263) \
                + np.uint32((layer + 1) * 2246822519 & 0xFFFFFFFF)
            x = (x ^ (x >> np.uint32(13))) * np.uint32(1274126177)
            u = (x & np.uint32(0xFFFFFF)).astype(np.float32) / np.float32(0x1000000)
            pos_i = (np.arange(n_out) / max(1, n_out - 1))[:, None]
            pos_j = (np.arange(n_in) / max(1, n_in - 1))[None, :]
            prob = np.maximum(0.02, density * (1.0 - locality * 0.85 * np.abs(pos_i - pos_j)))
            mask_np = u < prob
            empty = ~mask_np.any(axis=1)
            if empty.any():
                nearest = np.argmin(np.abs(pos_j - pos_i), axis=1)
                mask_np[np.arange(n_out)[empty], nearest[empty]] = True
            return mask_np.tolist()
    mask: list[list[bool]] = []
    for i in range(n_out):
        pos_i = i / max(1, n_out - 1)
        row = []
        for j in range(n_in):
            pos_j = j / max(1, n_in - 1)
            p = density * (1.0 - locality * 0.85 * abs(pos_i - pos_j))
            row.append(_hash01(layer, i, j) < max(0.02, p))
        if not any(row):
            # Nenhuma celula nasce isolada: conecta no vizinho mais proximo.
            nearest = min(range(n_in), key=lambda j: abs(j / max(1, n_in - 1) - pos_i))
            row[nearest] = True
        mask.append(row)
    return mask


def _make_activations(layer: int, n: int, mix: dict[str, float]) -> list[str]:
    acts = []
    cut_tanh = mix["tanh"]
    cut_relu = cut_tanh + mix["relu"]
    for i in range(n):
        u = _hash01(100 + layer, i, 7)
        acts.append("tanh" if u < cut_tanh else "relu" if u < cut_relu else "sigmoid")
    return acts


def _build(
    *,
    vocab_size: int,
    budget_params: int,
    context: int,
    embedding_dim: int,
    depth: int,
    width_ratio: float,
    density: float,
    locality: float,
    activation_mix: dict[str, float],
    learning_rate: float,
    weight_decay: float,
    init_scale: float,
) -> Architecture:
    def dims_for(width: int) -> tuple[int, ...]:
        dims = []
        w = float(width)
        for _ in range(depth):
            dims.append(max(4, int(round(w))))
            w *= width_ratio
        return tuple(dims)

    def count_and_masks(width: int):
        dims = dims_for(width)
        sizes = [context * embedding_dim, *dims]
        masks = tuple(
            _make_mask(layer, sizes[layer + 1], sizes[layer], density, locality)
            for layer in range(depth)
        )
        nonzero = sum(sum(row) for mask in masks for row in mask)
        params = (
            vocab_size * embedding_dim          # embeddings
            + nonzero                            # pesos ocultos nao-nulos
            + sum(dims)                          # vieses ocultos
            + dims[-1] * vocab_size + vocab_size  # camada de saida
        )
        return dims, masks, params

    # Maior largura que ainda cabe no orcamento. A busca usa a contagem
    # esperada de conexoes (rapida); a mascara exata so e gerada no fim,
    # com ajuste fino de +- poucos neuronios.
    def approx_params(width: int) -> float:
        dims = dims_for(width)
        sizes = [context * embedding_dim, *dims]
        density_eff = max(0.02, density * (1.0 - locality * 0.85 / 3.0))
        nonzero = sum(
            max(sizes[layer + 1], density_eff * sizes[layer + 1] * sizes[layer])
            for layer in range(depth)
        )
        return (
            vocab_size * embedding_dim
            + nonzero
            + sum(dims)
            + dims[-1] * vocab_size
            + vocab_size
        )

    if approx_params(4) > budget_params and count_and_masks(4)[2] > budget_params:
        raise ValueError(
            f"orcamento de {budget_params} parametros e pequeno demais "
            "para esta arquitetura minima"
        )
    lo, hi = 4, 8192
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if approx_params(mid) <= budget_params:
            lo = mid
        else:
            hi = mid - 1
    # Busca binaria exata ao redor da estimativa: a rede tem que ocupar
    # (quase) todo o orcamento, em qualquer escala.
    lo_exact, hi_exact = 4, max(8, lo * 2)
    while approx_params(hi_exact) <= budget_params:
        hi_exact *= 2
    while lo_exact < hi_exact:
        mid = (lo_exact + hi_exact + 1) // 2
        if count_and_masks(mid)[2] <= budget_params:
            lo_exact = mid
        else:
            hi_exact = mid - 1
    dims, masks, params = count_and_masks(lo_exact)
    activations = tuple(
        _make_activations(layer, dims[layer], activation_mix)
        for layer in range(depth)
    )
    return Architecture(
        vocab_size=vocab_size,
        context=context,
        embedding_dim=embedding_dim,
        hidden_dims=dims,
        masks=masks,
        activations=activations,
        param_count=params,
        budget_params=budget_params,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        init_scale=init_scale,
    )


def develop(
    genome: Genome, budget_bytes: int, vocab_size: int, profile: str = "v1"
) -> Architecture:
    """Desdobra o genoma numa rede que ocupa (quase) todo o orcamento.

    profile="v1": contexto curto (3-6 caracteres), SGD, orcamentos de KiB.
    profile="v2": contexto longo (16-64 caracteres), Adam, orcamentos
    maiores. Os mesmos 12 genes, decodificados para outra escala -- a
    licao da v1 foi que contexto de 6 caracteres limita qualquer rede,
    por maior que ela seja.
    """
    budget_params = budget_bytes // BYTES_PER_PARAM
    embedding_dim = int(round(genome.embedding_share * budget_params / vocab_size))
    if profile == "v2":
        genes = genome.to_dict()
        embedding_dim = max(4, min(24, embedding_dim))
        return _build(
            vocab_size=vocab_size,
            budget_params=budget_params,
            context=16 + int(genes["context"] * 48.999),
            embedding_dim=embedding_dim,
            depth=1 + int(genes["depth"] * 3.999),
            width_ratio=genome.width_ratio,
            density=genome.density,
            locality=genome.locality,
            activation_mix=genome.activation_mix,
            learning_rate=10 ** (-3.7 + 1.7 * genes["learning_rate"]),
            weight_decay=10 ** (-4.0 + 3.0 * genes["weight_decay"]),
            init_scale=genome.init_scale,
        )
    embedding_dim = max(4, min(16, embedding_dim))
    return _build(
        vocab_size=vocab_size,
        budget_params=budget_params,
        context=genome.context,
        embedding_dim=embedding_dim,
        depth=genome.depth,
        width_ratio=genome.width_ratio,
        density=genome.density,
        locality=genome.locality,
        activation_mix=genome.activation_mix,
        learning_rate=genome.learning_rate,
        weight_decay=genome.weight_decay,
        init_scale=genome.init_scale,
    )


def develop_baseline(
    budget_bytes: int, vocab_size: int, profile: str = "v1"
) -> Architecture:
    """Rede fixa desenhada a mao, mesmo orcamento: o controle do experimento.

    v1: contexto 4, embedding 8, uma camada oculta densa de tanh.
    v2: baseline mais forte -- contexto 24, embedding 16, duas camadas
    densas de tanh, Adam. So a largura cresce com o orcamento, que e o
    que uma arquitetura 'configurada' faz.
    """
    if profile == "v2":
        return _build(
            vocab_size=vocab_size,
            budget_params=budget_bytes // BYTES_PER_PARAM,
            context=24,
            embedding_dim=16,
            depth=2,
            width_ratio=1.0,
            density=1.0,
            locality=0.0,
            activation_mix={"tanh": 1.0, "relu": 0.0, "sigmoid": 0.0},
            learning_rate=0.003,
            weight_decay=1e-3,
            init_scale=1.0,
        )
    return _build(
        vocab_size=vocab_size,
        budget_params=budget_bytes // BYTES_PER_PARAM,
        context=4,
        embedding_dim=8,
        depth=1,
        width_ratio=1.0,
        density=1.0,
        locality=0.0,
        activation_mix={"tanh": 1.0, "relu": 0.0, "sigmoid": 0.0},
        learning_rate=0.05,
        weight_decay=1e-4,
        init_scale=1.0,
    )
