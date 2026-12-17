"""Apoptose V5: poda de experts ociosos e blocos do organismo.

A carga de roteamento de cada bloco MoE é medida no forward
(`MoEFFN.last_load`) e acumulada por `collect_expert_loads`. Experts com
carga abaixo de `min_share` da carga total do bloco são candidatos a
apoptose; o organismo encolhe para um número uniforme menor de experts
por bloco (mantendo `top_k` intacto), levando os experts mais usados de
cada bloco — o router também é recortado nas mesmas posições.

Blocos podem ser removidos explicitamente por `keep_blocks`, mantendo
os demais em ordem. O modelo novo é construído do zero e recebe os
pesos por transplante; o checkpoint de origem nunca é alterado.
"""
from __future__ import annotations

from dataclasses import replace

from .organism import OrganismSpec, _counts


def collect_expert_loads(model, batches, device=None) -> dict[int, list[float]]:
    """Acumula a carga normalizada de cada expert ao longo de `batches`.

    `batches` é um iterável/gerador de tensores de entrada (ids). Devolve
    {índice_do_bloco: [carga_do_expert_0, ...]} só para blocos MoE.
    """
    import torch

    from .organism_torch import MoEFFN

    was_training = model.training
    model.eval()
    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    try:
        with torch.no_grad():
            for x in batches:
                if device is not None:
                    x = x.to(device)
                model(x)
                for index, block in enumerate(model.blocks):
                    ffn = block.ffn
                    if not isinstance(ffn, MoEFFN) or ffn.last_load is None:
                        continue
                    load = ffn.last_load.detach().float().cpu()
                    if index in sums:
                        sums[index] += load
                        counts[index] += 1
                    else:
                        sums[index] = load.clone()
                        counts[index] = 1
    finally:
        if was_training:
            model.train()
    return {
        index: (sums[index] / max(1, counts[index])).tolist()
        for index in sorted(sums)
    }


def plan_expert_pruning(
    spec: OrganismSpec,
    loads: dict[int, list[float]] | None = None,
    *,
    target_experts: int | None = None,
    min_share: float = 0.01,
) -> tuple[OrganismSpec, dict[int, list[int]]]:
    """Calcula o novo spec e o mapa de experts mantidos por bloco.

    - target_experts: força um total uniforme (limitado a [top_k, E]).
    - sem target: mantém o maior número de experts ativos (carga >=
      min_share da carga total) observado entre os blocos MoE, nunca
      abaixo de top_k.
    Retorna (spec_novo, keep_por_bloco). Se não há poda possível/o
    organismo é denso, devolve o próprio spec e mapa vazio.
    """
    if spec.moe_layers == 0 or spec.n_experts <= 1:
        return spec, {}
    loads = loads or {}
    n_experts = spec.n_experts
    if target_experts is not None:
        target_experts = int(target_experts)
        if not spec.top_k <= target_experts <= n_experts:
            raise ValueError(
                f"target_experts precisa estar entre top_k={spec.top_k} "
                f"e n_experts={n_experts}")
        new_n = target_experts
    else:
        if not 0.0 <= min_share < 1.0:
            raise ValueError("min_share precisa estar em [0, 1)")
        needed = spec.top_k
        for index, moe in enumerate(spec.moe_mask):
            if not moe:
                continue
            weights = loads.get(index)
            if weights is None:
                weights = [1.0 / n_experts] * n_experts
            if len(weights) != n_experts:
                raise ValueError(
                    f"bloco {index}: esperava {n_experts} cargas, "
                    f"veio {len(weights)}")
            total = sum(max(0.0, float(w)) for w in weights) or 1.0
            active = sum(
                1 for w in weights
                if max(0.0, float(w)) / total >= min_share)
            needed = max(needed, active)
        new_n = min(n_experts, max(spec.top_k, needed))
    if new_n >= n_experts:
        return spec, {}

    keep_by_block: dict[int, list[int]] = {}
    for index, moe in enumerate(spec.moe_mask):
        if not moe:
            continue
        weights = loads.get(index)
        if weights is None:
            weights = [1.0 / n_experts] * n_experts
        if len(weights) != n_experts:
            raise ValueError(
                f"bloco {index}: esperava {n_experts} cargas, "
                f"veio {len(weights)}")
        order = sorted(
            range(n_experts),
            key=lambda expert: (-max(0.0, float(weights[expert])), expert))
        keep_by_block[index] = order[:new_n]

    total, active = _counts(
        spec.vocab_size, spec.d_model, spec.n_layer, spec.context,
        spec.ffn_dim, new_n, spec.top_k, spec.moe_mask)
    new_spec = replace(
        spec, n_experts=new_n, params_total=total, params_active=active)
    return new_spec, keep_by_block


def prune_experts_model(
    model,
    spec: OrganismSpec,
    keep_by_block: dict[int, list[int]],
    *,
    keep_blocks: list[int] | None = None,
    new_spec: OrganismSpec | None = None,
):
    """Constrói o organismo podado (novo modelo CPU + spec novo).

    `keep_by_block` usa índices de bloco do organismo ANTIGO e listas de
    experts antigos na ordem dos novos. `keep_blocks` permite remover
    blocos inteiros (índices antigos, em ordem); `new_spec` normalmente
    vem de `plan_expert_pruning`.
    """
    import torch

    from .organism_torch import OrganismV5

    keep_blocks = (list(range(spec.n_layer)) if keep_blocks is None
                   else list(keep_blocks))
    if not keep_blocks or any(not 0 <= b < spec.n_layer for b in keep_blocks):
        raise ValueError("keep_blocks inválido")
    if len(set(keep_blocks)) != len(keep_blocks):
        raise ValueError("keep_blocks não pode repetir blocos")

    if new_spec is None:
        if keep_by_block:
            new_n = max(len(v) for v in keep_by_block.values())
        else:
            new_n = spec.n_experts
        new_n = max(spec.top_k, min(spec.n_experts, new_n))
        moe_mask = tuple(spec.moe_mask[index] for index in keep_blocks)
        total, active = _counts(
            spec.vocab_size, spec.d_model, len(keep_blocks), spec.context,
            spec.ffn_dim, new_n, spec.top_k, moe_mask)
        new_spec = replace(
            spec, n_layer=len(keep_blocks), moe_mask=moe_mask,
            n_experts=new_n, params_total=total, params_active=active)

    # normaliza cada lista de experts para exatamente new_spec.n_experts
    normalized: dict[int, list[int]] = {}
    for old_index in keep_blocks:
        if not spec.moe_mask[old_index]:
            continue
        keep = list(keep_by_block.get(
            old_index, range(spec.n_experts)))
        if not keep:
            raise ValueError(f"bloco {old_index}: lista de experts vazia")
        if any(not 0 <= e < spec.n_experts for e in keep):
            raise ValueError(f"bloco {old_index}: expert fora do intervalo")
        if len(keep) < new_spec.n_experts:
            keep = [keep[j % len(keep)]
                    for j in range(new_spec.n_experts)]
        normalized[old_index] = keep[:new_spec.n_experts]

    new_model = OrganismV5(new_spec, seed=0)
    old_state = model.state_dict()
    new_state = new_model.state_dict()
    block_map = {new_index: old_index
                 for new_index, old_index in enumerate(keep_blocks)}
    with torch.no_grad():
        for key, target in new_state.items():
            old_key = key
            old_block = None
            rest = ""
            if key.startswith("blocks."):
                parts = key.split(".")
                new_index = int(parts[1])
                old_block = block_map[new_index]
                rest = ".".join(parts[2:])
                old_key = f"blocks.{old_block}.{rest}"
            source = old_state.get(old_key)
            if source is None:
                raise ValueError(
                    f"peso {key} não encontrado no organismo de origem")
            is_moe_expert = (
                old_block is not None
                and old_block in normalized
                and (rest.startswith("ffn.router.")
                     or rest in {"ffn.w1", "ffn.b1", "ffn.w2", "ffn.b2"}))
            if is_moe_expert and source.shape[0] == spec.n_experts:
                index = torch.tensor(
                    normalized[old_block], device=source.device,
                    dtype=torch.long)
                target.copy_(source.index_select(0, index).to(target.device))
            elif tuple(source.shape) == tuple(target.shape):
                target.copy_(source.to(target.device))
            else:
                raise ValueError(
                    f"forma incompatível em {key}: {tuple(source.shape)} "
                    f"vs {tuple(target.shape)}")
    return new_model, new_spec
