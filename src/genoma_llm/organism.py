"""Organismo V5: do genoma regulador ao corpo neural modular.

O OrganismSpec é o fenótipo: a forma concreta que o genoma V5
desenvolveu para um orçamento de parâmetros. Duas contagens honestas:

  - params_total:   tudo que existe na rede (inclui experts ociosos);
  - params_active:  o que um token realmente atravessa (top_k experts
                    por bloco MoE). É o número que importa para a VRAM
                    de ativação e para o custo por token.

`develop_v5` resolve d_model para preencher o orçamento dado
params_total (pesos em float32). `grow_spec` expande o fenótipo —
mais blocos, mais experts, mais contexto — e `inherit_weights`
transplanta o que é compatível do organismo-pai, que é como a
linhagem acumula conhecimento enquanto cresce.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from .genome_v5 import GenomeV5

BYTES_PER_PARAM = 4  # float32 (pesos e gradientes mestres)


@dataclass(frozen=True)
class OrganismSpec:
    vocab_size: int
    d_model: int
    n_layer: int
    n_head: int
    context: int
    ffn_dim: int
    n_experts: int
    top_k: int
    moe_mask: tuple[bool, ...]
    dropout: float
    learning_rate: float
    weight_decay: float
    init_scale: float
    embed_lr_mult: float
    pattern_init: bool
    pattern_salt: int
    params_total: int
    params_active: int

    @property
    def moe_layers(self) -> int:
        return sum(self.moe_mask)

    def describe(self) -> str:
        return (
            f"d={self.d_model} L={self.n_layer} H={self.n_head} "
            f"ctx={self.context} ffn={self.ffn_dim} "
            f"experts={self.n_experts} topk={self.top_k} "
            f"moe={self.moe_layers}/{self.n_layer} "
            f"total={self.params_total:,} ativos={self.params_active:,}"
        )

    def to_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "context": self.context,
            "ffn_dim": self.ffn_dim,
            "n_experts": self.n_experts,
            "top_k": self.top_k,
            "moe_mask": list(self.moe_mask),
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "init_scale": self.init_scale,
            "embed_lr_mult": self.embed_lr_mult,
            "pattern_init": self.pattern_init,
            "pattern_salt": self.pattern_salt,
            "params_total": self.params_total,
            "params_active": self.params_active,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "OrganismSpec":
        fields = {k: v for k, v in data.items()
                  if k in cls.__dataclass_fields__}
        fields["moe_mask"] = tuple(fields["moe_mask"])
        return cls(**fields)


# -- contagem de parâmetros ----------------------------------------------

def _layer_params(d: int, ffn: int, moe: bool, n_experts: int,
                  top_k: int) -> tuple[int, int]:
    """(total, ativo) de um bloco: atenção + FFN."""
    attn = 4 * d * d + 4 * d          # qkv+proj pesos e vieses
    ln = 4 * d                        # duas LayerNorms (peso+viés)
    base = attn + ln
    if not moe:
        dense = 2 * d * ffn + ffn + d
        return base + dense, base + dense
    router = d * n_experts + n_experts
    expert = 2 * d * ffn + ffn + d
    total = base + router + n_experts * expert
    active = base + router + top_k * expert
    return total, active


def _counts(vocab: int, d: int, layers: int, context: int, ffn: int,
            n_experts: int, top_k: int, moe_mask: tuple[bool, ...]
            ) -> tuple[int, int]:
    total = vocab * d + context * d + d * vocab + vocab + 2 * d  # tok+pos+head+ln
    active = total
    for i, moe in enumerate(moe_mask):
        t, a = _layer_params(d, ffn, moe, n_experts, top_k)
        total += t
        active += a
    return total, active


def develop_v5(genome: GenomeV5, budget_bytes: int,
               vocab_size: int) -> OrganismSpec:
    """Desdobra o genoma V5 num fenótipo que cabe no orçamento.

    O orçamento limita params_total * 4 bytes (float32). d_model é o
    maior múltiplo de 32 que cabe; n_head é ajustado para dividir
    d_model. O resultado é determinístico.
    """
    budget_params = budget_bytes // BYTES_PER_PARAM
    n_layer = genome.n_layer
    context = genome.context
    ffn_ratio = genome.ffn_ratio
    n_experts = genome.n_experts
    top_k = genome.top_k
    moe_mask = genome.moe_mask()
    salt = round(genome._g("heads") * 1000) + round(genome._g("depth") * 977)

    def dims_for(d: int) -> int:
        return int(d * ffn_ratio)

    def counts(d: int) -> tuple[int, int]:
        return _counts(vocab_size, d, n_layer, context, dims_for(d),
                       n_experts, top_k, moe_mask)

    # Menor d que ainda é válido; depois busca binária do maior.
    def fits(d: int) -> bool:
        return counts(d)[0] <= budget_params

    # Genética pode pedir um corpo grande demais para o orçamento
    # (ex.: 24 blocos MoE16 em orçamento de 2M parâmetros). Em vez de
    # estourar o orçamento ou morrer, o desenvolvimento encolhe a
    # janela e depois a profundidade até o fenótipo mínimo caber —
    # a seleção aprende que genes extremos têm custo.
    while not fits(32) and context > 128:
        context //= 2
    while not fits(32) and n_layer > 2:
        n_layer -= 1
        moe_mask = moe_mask[:n_layer]
    if not fits(32):
        raise ValueError(
            f"orçamento de {budget_params:,} parâmetros é pequeno "
            "demais para esta genética (nem d_model=32, L=2 cabe)")

    lo, hi = 32, 4096
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    d = lo
    ffn = dims_for(d)

    # n_head: preferência do gene, ajustada para dividir d_model.
    heads = genome.n_head_pref
    while heads > 1 and d % heads != 0:
        heads -= 1
    if heads > 1 and d // heads < 16:
        heads = max(1, d // 16)
        while d % heads != 0:
            heads -= 1

    total, active = counts(d)
    return OrganismSpec(
        vocab_size=vocab_size,
        d_model=d,
        n_layer=n_layer,
        n_head=heads,
        context=context,
        ffn_dim=ffn,
        n_experts=n_experts,
        top_k=top_k,
        moe_mask=moe_mask,
        dropout=genome.dropout,
        learning_rate=genome.learning_rate,
        weight_decay=genome.weight_decay,
        init_scale=genome.init_scale,
        embed_lr_mult=genome.embed_lr_mult,
        pattern_init=genome.pattern_init,
        pattern_salt=salt,
        params_total=total,
        params_active=active,
    )


# -- crescimento -----------------------------------------------------------

def grow_spec(spec: OrganismSpec, add_layers: int = 0,
              add_experts: int = 0, add_context: int = 0,
              rng: random.Random | None = None) -> OrganismSpec:
    """Expande o fenótipo sem redesenhar o que já existe.

    - add_layers:   novos blocos no fim (mesmo d_model/ffn; MoE segue
                    o padrão do último bloco);
    - add_experts:  cada bloco MoE ganha experts extras (o router é
                    refeito — o conhecimento dos experts antigos é
                    preservado por inherit_weights);
    - add_context:  janela maior em múltiplos de 128 (pos embedding
                    cresce copiando as linhas antigas).

    Retorna um novo spec; o antigo continua válido. A herança de pesos
    é feita por inherit_weights() no modelo torch.
    """
    rng = rng or random.Random(0)
    n_layer = spec.n_layer + max(0, add_layers)
    context = spec.context + max(0, add_context)
    # contexto precisa continuar múltiplo de 128
    context = max(128, (context // 128) * 128)
    n_experts = spec.n_experts
    moe_mask = list(spec.moe_mask)
    if add_experts > 0:
        # dobra-ish: novo total de experts por bloco MoE
        choices = [1, 2, 4, 8, 16, 32]
        target = spec.n_experts * 2 if add_experts == 1 else spec.n_experts + add_experts
        n_experts = min(32, max(spec.n_experts, target))
        if n_experts not in choices:
            n_experts = max(c for c in choices if c <= n_experts)
        # blocos que eram densos assim que experts>1 continuam densos?
        # Não: MoE é propriedade do bloco. Mantém a máscara; blocos
        # densos seguem densos (FFN esparsa só existe em bloco MoE).
    while len(moe_mask) < n_layer:
        # novos blocos: 50% de chance de MoE se o genoma usa MoE
        moe_mask.append(bool(rng.random() < 0.5) if n_experts > 1 else False)
    moe_mask = tuple(moe_mask[:n_layer])
    top_k = min(spec.top_k, n_experts)

    total, active = _counts(spec.vocab_size, spec.d_model, n_layer, context,
                            spec.ffn_dim, n_experts, top_k, moe_mask)
    return OrganismSpec(
        vocab_size=spec.vocab_size,
        d_model=spec.d_model,
        n_layer=n_layer,
        n_head=spec.n_head,
        context=context,
        ffn_dim=spec.ffn_dim,
        n_experts=n_experts,
        top_k=top_k,
        moe_mask=moe_mask,
        dropout=spec.dropout,
        learning_rate=spec.learning_rate,
        weight_decay=spec.weight_decay,
        init_scale=spec.init_scale,
        embed_lr_mult=spec.embed_lr_mult,
        pattern_init=spec.pattern_init,
        pattern_salt=spec.pattern_salt,
        params_total=total,
        params_active=active,
    )


# -- conversão denso -> MoE -------------------------------------------------

def moeify_spec(spec: OrganismSpec, n_experts: int,
                top_k: int | None = None) -> OrganismSpec:
    """Converte todos os blocos em MoE sem mudar d_model/contexto.

    É o caminho de crescimento acumulativo quando o corpo nasceu
    denso: cada FFN vira uma banca de `n_experts` experts e só
    `top_k` são atravessados por token — os parâmetros totais
    multiplicam pelo fator de experts enquanto os ativos quase não
    mudam. O transplante de pesos (inherit_weights) copia a FFN
    densa para TODOS os experts, então o filho nasce funcionalmente
    idêntico ao pai e com capacidade ociosa para divergir no treino.
    """
    n_experts = max(2, int(n_experts))
    top_k = min(int(top_k or 1), n_experts)
    moe_mask = tuple(True for _ in range(spec.n_layer))
    total, active = _counts(spec.vocab_size, spec.d_model, spec.n_layer,
                            spec.context, spec.ffn_dim, n_experts,
                            top_k, moe_mask)
    return replace(spec, n_experts=n_experts, top_k=top_k,
                   moe_mask=moe_mask, params_total=total,
                   params_active=active)


# nn.Linear guarda peso como (out, in); o expert MoE espera
# (in, out) porque o forward faz `x @ w`. Pesos precisam de
# transposta; vieses têm a mesma forma.
_DENSE_FFN_TO_MOE = {
    "w1": ("0.weight", True), "b1": ("0.bias", False),
    "w2": ("2.weight", True), "b2": ("2.bias", False),
}


def _dense_ffn_alias(key: str) -> tuple[str, bool] | None:
    """Mapeia `blocks.i.ffn.w1` -> (`blocks.i.ffn.0.weight`, transpose).

    Permite que inherit_weights transplante uma FFN densa para dentro
    de um bloco MoE: os pesos são copostos (broadcast) para todos os
    experts, preservando o comportamento do pai.
    """
    import re
    match = re.match(r"(blocks\.\d+)\.ffn\.(w1|w2|b1|b2)$", key)
    if not match:
        return None
    block, which = match.groups()
    dense_key, transpose = _DENSE_FFN_TO_MOE[which]
    return f"{block}.ffn.{dense_key}", transpose


def inherit_weights(old_model, new_model) -> list[str]:
    """Transplanta pesos compatíveis do organismo-pai para o filho.

    Copia o que tem a mesma forma; para tensores cuja primeira
    dimensão é o eixo de experts (cresceu), copia fatia a fatia e
    repete o último expert nas posições novas — o filho nasce sabendo
    o que o pai sabia e com capacidade ociosa para aprender mais.
    Retorna a lista de chaves transplantadas (para log/relatório).
    """
    old_state = old_model.state_dict()
    new_state = new_model.state_dict()
    copied = []
    import torch
    with torch.no_grad():
        for key, new_tensor in new_state.items():
            transpose = False
            old_tensor = old_state.get(key)
            if old_tensor is None:
                alias = _dense_ffn_alias(key)
                if alias is not None:
                    alias_key, transpose = alias
                    old_tensor = old_state.get(alias_key)
            if old_tensor is None:
                continue
            if transpose:
                old_tensor = old_tensor.t()
            if old_tensor.shape == new_tensor.shape:
                new_tensor.copy_(old_tensor.to(new_tensor.device))
                copied.append(key)
            elif (old_tensor.ndim == new_tensor.ndim - 1
                  and tuple(new_tensor.shape[1:]) == tuple(old_tensor.shape)):
                # FFN densa -> expert MoE: copia os pesos para todos
                # os experts (broadcast na dimensão de experts).
                new_tensor.copy_(old_tensor.to(new_tensor.device))
                copied.append(key + " (denso->moe)")
            elif (old_tensor.ndim == new_tensor.ndim
                  and old_tensor.shape[1:] == new_tensor.shape[1:]
                  and old_tensor.shape[0] < new_tensor.shape[0]
                  and key.startswith("blocks.")
                  and ("experts" in key or "router" in key or "ffn" in key)):
                n_old = old_tensor.shape[0]
                n_new = new_tensor.shape[0]
                new_tensor[:n_old].copy_(old_tensor.to(new_tensor.device))
                for j in range(n_old, n_new):
                    new_tensor[j].copy_(new_tensor[j % n_old])
                copied.append(key + " (parcial)")
            elif (old_tensor.ndim == new_tensor.ndim
                  and old_tensor.shape[1] == new_tensor.shape[1]
                  and old_tensor.shape[0] < new_tensor.shape[0]
                  and key == "pos.weight"):
                n_old = old_tensor.shape[0]
                new_tensor[:n_old].copy_(old_tensor.to(new_tensor.device))
                new_tensor[n_old:].copy_(new_tensor[n_old - 1:n_old])
                copied.append(key + " (parcial)")
    return copied


def estimate_training_bytes(spec: OrganismSpec, token_budget: int,
                            dtype_bytes: int = 2,
                            grad_checkpoint: bool = False) -> dict:
    """Estimativa de VRAM por passo com BF16 autocast.

    - pesos fp32 mestre: params_total * 4
    - gradientes fp32:      params_total * 4
    - AdamW (m+v fp32):     params_total * 8
    - ativações bf16:       aprox. token_budget * n_layer * d_model *
                            (~20 bytes por posição por camada: atenção
                            SDPA + FFN intermediária)
    Retorna o dicionário para o relatório do trainer.
    """
    weights = spec.params_total * BYTES_PER_PARAM
    grads = spec.params_total * BYTES_PER_PARAM
    optim = spec.params_total * 8
    if grad_checkpoint:
        # Guarda só a entrada bf16 de cada bloco + o pico de um bloco
        # na recomputação: reduz ~n_layer vezes a parte dominante.
        activations = (token_budget * spec.d_model
                       * (2 * spec.n_layer + 20))
    else:
        activations = token_budget * spec.n_layer * spec.d_model * 20
    return {
        "pesos": weights,
        "gradientes": grads,
        "otimizador": optim,
        "ativacoes": activations,
        "total": weights + grads + optim + activations,
    }


def batch_for_context(context: int, token_budget: int) -> int:
    """Batch que mantém tokens por passo constantes (mesma regra V4:
    comparação justa entre contextos diferentes)."""
    return max(2, token_budget // max(1, context))
