"""Backend PyTorch do organismo V5.

Constrói o fenótipo (OrganismSpec) como um transformer modular:

  - cada bloco tem atenção SDPA causal + FFN que pode ser densa ou
    MoE top-k, conforme moe_mask do spec;
  - experts são tensores únicos (E, d, ffn): um matmul agrupado por
    token selecionado, não E cópias do bloco inteiro — o custo de
    atenção continua uma vez por token, só a FFN é esparsa;
  - pattern_init liga um gerador com semente derivada do genoma:
    dois genomas com o mesmo fenótipo mas 'pattern' diferente nascem
    com corpos diferentes, e o padrão é reproduzível.
"""
from __future__ import annotations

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
            h = torch.nn.functional.gelu(tok @ self.w1[e] + self.b1[e])
            res = h @ self.w2[e] + self.b2[e]
            out[sel] += w.unsqueeze(-1) * res

        # Balanceamento: aux = E * sum(mean_prob * mean_carga)
        importance = probs.mean(dim=0)
        load = torch.nn.functional.one_hot(
            topi.reshape(-1), self.n_experts).float().mean(dim=0)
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

    def forward(self, x: torch.Tensor):
        b, s, dim = x.shape
        n_head = self.n_head
        head_dim = dim // n_head
        qkv = self.qkv(self.ln1(x)).view(b, s, 3, n_head, head_dim)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        # dropout_p=0 de propósito: o dropout já é aplicado após a
        # projeção (attn_drop). Dropout dentro do SDPA desativa o
        # backend flash e materializa a matriz de atenção — com
        # contextos longos isso estoura a VRAM.
        attn = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=0.0)
        attn = attn.transpose(1, 2).reshape(b, s, dim)
        x = x + self.attn_drop(self.proj(attn))
        if isinstance(self.ffn, MoEFFN):
            f, aux = self.ffn(self.ln2(x))
            return x + f, aux
        return x + self.ffn(self.ln2(x)), None


class OrganismV5(nn.Module):
    """O corpo desenvolvido: embedding + pos + blocos + cabeça."""

    def __init__(self, spec: OrganismSpec, seed: int = 0,
                 grad_checkpoint: bool = False):
        super().__init__()
        self.spec = spec
        self.grad_checkpoint = grad_checkpoint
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

    def forward(self, idx: torch.Tensor, return_aux: bool = False):
        pos = torch.arange(idx.size(1), device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        aux = None
        for blk in self.blocks:
            if self.grad_checkpoint and self.training and idx.is_cuda:
                # Recomputa cada bloco no backward: troca ~10-20%
                # de velocidade por uma fração grande da memória de
                # ativação — é o que permite contexto longo na RTX 8GB.
                x, a = torch.utils.checkpoint.checkpoint(
                    blk, x, use_reentrant=False)
            else:
                x, a = blk(x)
            if a is not None:
                aux = a if aux is None else aux + a
        logits = self.head(self.ln(x))
        if return_aux:
            return logits, aux
        return logits

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
