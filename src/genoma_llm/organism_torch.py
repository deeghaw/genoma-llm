"""Backend PyTorch do organismo V5.

Constrói o fenótipo (OrganismSpec) como um transformer modular:

  - cada bloco tem atenção SDPA causal + FFN que pode ser densa ou
    MoE top-k, conforme moe_mask do spec;
  - experts são tensores únicos (E, d, ffn): um matmul agrupado por
    token selecionado, não E cópias do bloco inteiro — o custo de
    atenção continua uma vez por token, só a FFN é esparsa;
  - pattern_init liga um gerador com semente derivada do genoma:
    dois genomas com o mesmo fenótipo mas 'pattern' diferente nascem
    com corpos diferentes, e o padrão é reproduzível;
  - offload opcional dos experts para a CPU (só os experts eleitos por
    token são trazidos para o dispositivo de compute);
  - cache KV (`forward_kv`) para geração incremental com o mesmo logits
    do forward completo;
  - ferramentas de treino por módulos (congelar corpo, treinar só
    experts novos, etc.) e inicialização indireta por CPPN V5.
"""
from __future__ import annotations

import fnmatch
import math

import torch
from torch import nn

from .organism import OrganismSpec


class MoEFFN(nn.Module):
    """FFN esparsa: router escolhe top_k experts por token.

    Parâmetros totais = E experts completos; ativos por token =
    router + top_k experts. A perda auxiliar de balanceamento evita
    que um único expert colapse e assuma tudo.
    """

    def __init__(self, d: int, ffn: int, n_experts: int, top_k: int,
                 dropout: float):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        self.router = nn.Linear(d, n_experts, bias=True)
        self.w1 = nn.Parameter(torch.empty(n_experts, d, ffn))
        self.b1 = nn.Parameter(torch.empty(n_experts, ffn))
        self.w2 = nn.Parameter(torch.empty(n_experts, ffn, d))
        self.b2 = nn.Parameter(torch.empty(n_experts, d))
        self.drop = nn.Dropout(dropout)
        # offload_cpu: mantém w1/b1/w2/b2 na CPU e traz só o expert
        # selecionado para o dispositivo de x a cada forward.
        self.offload_cpu = False
        # última carga normalizada por expert (detached), usada pela
        # poda/apoptose para saber quem está ocioso.
        self.last_load = None
        nn.init.normal_(self.w1, std=math.sqrt(2.0 / (d + ffn)))
        nn.init.normal_(self.w2, std=math.sqrt(2.0 / (ffn + d)))
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

    def forward(self, x: torch.Tensor):
        b, t, d = x.shape
        flat = x.reshape(-1, d)                       # (N, d)
        logits = self.router(flat)                    # (N, E)
        probs = torch.softmax(logits, dim=-1)
        topv, topi = probs.topk(self.top_k, dim=-1)   # (N, K)
        topv = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        out = torch.zeros_like(flat)
        # Um expert por vez sobre os tokens que o escolheram: com
        # E pequeno e batch moderado, o laço é mais barato que
        # materializar (N, E, ffn).
        for e in range(self.n_experts):
            sel = (topi == e).any(dim=-1)             # (N,)
            if not sel.any():
                continue
            tok = flat[sel]                           # (M, d)
            # peso do expert = soma das probs dos slots top-k que o
            # escolheram (um token pode ter o mesmo expert 2x? não —
            # topk retorna índices distintos)
            w = torch.zeros(sel.sum(), device=x.device)
            for k in range(self.top_k):
                w = w + torch.where(topi[:, k] == e, topv[:, k],
                                    torch.zeros_like(topv[:, k]))[sel]
            if self.offload_cpu and self.w1.device != x.device:
                w1 = self.w1[e].to(x.device)
                b1 = self.b1[e].to(x.device)
                w2 = self.w2[e].to(x.device)
                b2 = self.b2[e].to(x.device)
            else:
                w1, b1, w2, b2 = (self.w1[e], self.b1[e],
                                  self.w2[e], self.b2[e])
            h = torch.nn.functional.gelu(tok @ w1 + b1)
            res = h @ w2 + b2
            out[sel] += w.unsqueeze(-1) * res

        # Balanceamento: aux = E * sum(mean_prob * mean_carga)
        importance = probs.mean(dim=0)
        load = torch.nn.functional.one_hot(
            topi.reshape(-1), self.n_experts).float().mean(dim=0)
        self.last_load = load.detach()
        aux = self.n_experts * (importance * load).sum()
        return self.drop(out).reshape(b, t, d), aux


class BlockV5(nn.Module):
    def __init__(self, spec: OrganismSpec, moe: bool):
        super().__init__()
        self.n_head = spec.n_head
        d = spec.d_model
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.attn_drop = nn.Dropout(spec.dropout)
        self.ln2 = nn.LayerNorm(d)
        if moe:
            self.ffn = MoEFFN(d, spec.ffn_dim, spec.n_experts, spec.top_k,
                              spec.dropout)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(d, spec.ffn_dim),
                nn.GELU(),
                nn.Linear(spec.ffn_dim, d),
                nn.Dropout(spec.dropout),
            )

    def forward_kv(self, x: torch.Tensor, past_kv=None,
                   use_cache: bool = False):
        """Forward com cache KV opcional: devolve (saída, aux, presente)."""
        b, s, dim = x.shape
        n_head = self.n_head
        head_dim = dim // n_head
        qkv = self.qkv(self.ln1(x)).view(b, s, 3, n_head, head_dim)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present = (k, v) if use_cache else None
        # dropout_p=0 de propósito: o dropout já é aplicado após a
        # projeção (attn_drop). Dropout dentro do SDPA desativa o
        # backend flash e materializa a matriz de atenção — com
        # contextos longos isso estoura a VRAM.
        if past_kv is None:
            attn = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=0.0)
        elif s == 1:
            # Decode incremental: o token novo pode olhar todo o passado.
            attn = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=False, dropout_p=0.0)
        else:
            total = k.size(2)
            mask = torch.zeros((s, total), device=x.device, dtype=q.dtype)
            future = torch.ones((s, total), device=x.device, dtype=torch.bool)
            future = future.triu(diagonal=total - s + 1)
            mask = mask.masked_fill(future, float("-inf"))
            attn = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=False, dropout_p=0.0)
        attn = attn.transpose(1, 2).reshape(b, s, dim)
        x = x + self.attn_drop(self.proj(attn))
        if isinstance(self.ffn, MoEFFN):
            f, aux = self.ffn(self.ln2(x))
            return x + f, aux, present
        return x + self.ffn(self.ln2(x)), None, present

    def forward(self, x: torch.Tensor):
        out, aux, _ = self.forward_kv(x)
        return out, aux


class OrganismV5(nn.Module):
    """O corpo desenvolvido: embedding + pos + blocos + cabeça."""

    def __init__(self, spec: OrganismSpec, seed: int = 0,
                 grad_checkpoint: bool = False,
                 cppn_seed: int | None = None,
                 cppn_strength: float = 1.0):
        super().__init__()
        self.spec = spec
        self.grad_checkpoint = grad_checkpoint
        self.cppn_seed = cppn_seed
        torch.manual_seed(seed)
        d = spec.d_model
        self.tok = nn.Embedding(spec.vocab_size, d)
        self.pos = nn.Embedding(spec.context, d)
        blocks = []
        for moe in spec.moe_mask:
            blocks.append(BlockV5(spec, moe))
        self.blocks = nn.ModuleList(blocks)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, spec.vocab_size)
        self._apply_init(spec, seed)
        if cppn_seed is not None:
            from .cppn_v5 import CPPNV5, apply_cppn_init
            apply_cppn_init(self, CPPNV5.from_seed(cppn_seed),
                            strength=cppn_strength)

    def _apply_init(self, spec: OrganismSpec, seed: int) -> None:
        with torch.no_grad():
            # ndim>=2 exclui vieses e pesos de LayerNorm (1-D): só
            # matrizes de conexão recebem a escala do genoma —
            # inclusive os tensores (E,d,ffn) dos experts MoE.
            for p in self.parameters():
                if p.ndim >= 2:
                    p.mul_(spec.init_scale)
            if spec.pattern_init:
                # Ruído determinístico por peso, com semente derivada do
                # genoma: 'pattern' muda o corpo sem mudar a forma.
                gen = torch.Generator().manual_seed(spec.pattern_salt * 7919 + 13)
                for p in self.parameters():
                    if p.ndim >= 2:
                        noise = torch.randn(p.shape, generator=gen) * 0.05
                        p.add_(noise.to(p.device))

    def _forward_impl(self, idx: torch.Tensor, past_kv=None,
                      use_cache: bool = False):
        if past_kv is not None:
            offset = past_kv[0][0].size(2)
        else:
            offset = 0
        pos = torch.arange(idx.size(1), device=idx.device) + offset
        x = self.tok(idx) + self.pos(pos)
        aux = None
        presents = []
        for block_index, blk in enumerate(self.blocks):
            block_past = (past_kv[block_index]
                          if past_kv is not None else None)
            if (self.grad_checkpoint and self.training and idx.is_cuda
                    and not use_cache):
                # Recomputa cada bloco no backward: troca ~10-20%
                # de velocidade por uma fração grande da memória de
                # ativação — é o que permite contexto longo na RTX 8GB.
                x, a = torch.utils.checkpoint.checkpoint(
                    blk, x, use_reentrant=False)
                present = None
            else:
                x, a, present = blk.forward_kv(
                    x, past_kv=block_past, use_cache=use_cache)
            if use_cache:
                presents.append(present)
            if a is not None:
                aux = a if aux is None else aux + a
        logits = self.head(self.ln(x))
        present_kv = tuple(presents) if use_cache else None
        return logits, aux, present_kv

    def forward(self, idx: torch.Tensor, return_aux: bool = False):
        logits, aux, _ = self._forward_impl(idx)
        if return_aux:
            return logits, aux
        return logits

    def forward_kv(self, idx: torch.Tensor, past_kv=None,
                   use_cache: bool = True):
        """Forward incremental: devolve (logits, presente_kv)."""
        logits, _, present = self._forward_impl(
            idx, past_kv=past_kv, use_cache=use_cache)
        return logits, present

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# -- treino por módulos ----------------------------------------------------

def _selector_matches(name: str, shape: tuple[int, ...],
                      selector: str) -> bool:
    selector = selector.strip().lower()
    if not selector:
        return False
    if selector in ("all", "tudo"):
        return True
    if selector in ("body", "corpo"):
        return name.startswith("blocks.")
    if selector in ("embeddings", "embedding", "embed"):
        return name.startswith(("tok.", "pos."))
    if selector == "tok":
        return name.startswith("tok.")
    if selector == "pos":
        return name.startswith("pos.")
    if selector in ("head", "cabeca", "cabeça"):
        return name.startswith(("head.", "ln."))
    if selector in ("norms", "norm", "layernorm"):
        return (name.startswith("ln.") or ".ln1." in name
                or ".ln2." in name)
    if selector in ("attention", "atencao", "atenção"):
        return name.startswith("blocks.") and (
            ".qkv." in name or ".proj." in name or ".ln1." in name)
    if selector == "ffn":
        return name.startswith("blocks.") and ".ffn." in name
    if selector in ("router", "roteador"):
        return name.startswith("blocks.") and ".ffn.router." in name
    if selector in ("experts", "expert", "especialistas"):
        return name.startswith("blocks.") and ".ffn." in name and any(
            part in name for part in (
                ".ffn.w1", ".ffn.b1", ".ffn.w2", ".ffn.b2"))
    # seletores de bloco: block:3, block:2-5, blocks.3
    if selector.startswith(("block:", "blocks.", "layer:", "camada:")):
        prefix, _, rest = selector.partition(":")
        if not rest:
            rest = selector.split(".", 1)[-1]
        if "-" in rest:
            lo_s, hi_s = rest.split("-", 1)
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError:
                return False
            if name.startswith("blocks."):
                try:
                    index = int(name.split(".")[1])
                except (IndexError, ValueError):
                    return False
                return lo <= index <= hi
        try:
            wanted = int(rest)
        except ValueError:
            return False
        return name.startswith(f"blocks.{wanted}.")
    # padrão glob direto (ex.: blocks.*.ffn.w1)
    return fnmatch.fnmatchcase(name, selector)


def _as_selectors(selectors) -> list[str]:
    if selectors is None:
        return []
    if isinstance(selectors, str):
        return [part.strip() for part in selectors.split(",")
                if part.strip()]
    return [str(part).strip() for part in selectors if str(part).strip()]


def configure_trainable(model, include=None, exclude=None) -> dict:
    """Liga/desliga requires_grad por módulo.

    `include` e `exclude` aceitam lista ou string separada por vírgula
    com seletores: all/body/embeddings/tok/pos/head/norms/attention/
    ffn/router/experts, block:N, block:N-M ou padrão glob do nome do
    parâmetro. Sem include, tudo começa treinável; exclude sempre vence.
    """
    includes = _as_selectors(include) or ["all"]
    excludes = _as_selectors(exclude)
    trainable = 0
    frozen = 0
    trainable_tensors = 0
    frozen_tensors = 0
    for name, parameter in model.named_parameters():
        shape = tuple(parameter.shape)
        allowed = any(_selector_matches(name, shape, selector)
                      for selector in includes)
        if any(_selector_matches(name, shape, selector)
               for selector in excludes):
            allowed = False
        parameter.requires_grad_(allowed)
        if allowed:
            trainable += parameter.numel()
            trainable_tensors += 1
        else:
            frozen += parameter.numel()
            frozen_tensors += 1
    return {
        "trainable_params": trainable,
        "frozen_params": frozen,
        "trainable_tensors": trainable_tensors,
        "frozen_tensors": frozen_tensors,
    }


def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def offload_moe_experts_to_cpu(model, enabled: bool = True) -> int:
    """Move w1/b1/w2/b2 dos blocos MoE para a CPU (offload opcional).

    Com `enabled=True`, o forward de MoEFFN traz para o dispositivo de x
    apenas os experts eleitos por token; o router e o resto do corpo
    continuam no dispositivo normal. Deve ser chamado antes de criar o
    otimizador (os Parameters são substituídos por cópias na CPU).
    Retorna o número de experts colocados em offload.
    """
    moved = 0
    for module in model.modules():
        if not isinstance(module, MoEFFN):
            continue
        module.offload_cpu = bool(enabled)
        if not enabled:
            continue
        for name in ("w1", "b1", "w2", "b2"):
            parameter = getattr(module, name)
            if parameter.device.type != "cpu":
                replacement = nn.Parameter(
                    parameter.detach().cpu().clone(),
                    requires_grad=parameter.requires_grad)
                setattr(module, name, replacement)
        moved += module.n_experts
    return moved


def freeze_old_experts(model, old_experts_per_block: dict[int, int]
                       ) -> int:
    """Zera o gradiente dos experts antigos, deixando só os novos.

    Espera que os experts novos tenham sido anexados no fim (como faz
    `inherit_weights`). Também mascara as linhas antigas do router, para
    que o roteamento aprenda preferência pelos experts novos sem
    deslocar o router herdado. Retorna o número de hooks registrados.
    """
    if not hasattr(model, "_expert_mask_hooks"):
        model._expert_mask_hooks = []
    hooks = []
    for block_index, old_count in old_experts_per_block.items():
        if not 0 <= block_index < len(model.blocks):
            continue
        ffn = model.blocks[block_index].ffn
        if not isinstance(ffn, MoEFFN):
            continue
        old_count = int(old_count)
        new_count = ffn.n_experts
        if old_count <= 0 or old_count >= new_count:
            continue

        def make_hook(old=old_count, new=new_count):
            def hook(grad):
                mask = torch.zeros_like(grad)
                mask[old:new] = 1.0
                return grad * mask
            return hook

        parameters = [ffn.w1, ffn.b1, ffn.w2, ffn.b2,
                      ffn.router.weight, ffn.router.bias]
        for parameter in parameters:
            if parameter.numel() == 0 or parameter.shape[0] != new_count:
                continue
            # experts novos precisam continuar treináveis mesmo se o
            # resto do corpo foi congelado por configure_trainable
            parameter.requires_grad_(True)
            hooks.append(parameter.register_hook(make_hook()))
    model._expert_mask_hooks.extend(hooks)
    return len(hooks)
