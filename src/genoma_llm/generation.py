"""Geração autoregressiva para os organismos V4/V5.

Centraliza a decodificação usada pelo chat e pelos scripts de treino:

  - cache KV para organismos V5 (`OrganismV5.forward_kv`): cada token
    novo só passa pelo corpo uma vez, em vez de reprocessar toda a
    janela a cada passo;
  - fallback janela deslizante para organismos V4 (sem cache);
  - temperatura, temperatura 0 (greedy), top-k, top-p (núcleo) e
    penalidade de repetição;
  - parada por marcadores de turno (`\\nUsuário:`, `\\nMaria:`).

O texto devolvido já vem truncado no primeiro marcador de parada; o
dicionário também informa quantos tokens foram gerados.
"""
from __future__ import annotations

import torch

DEFAULT_STOP_STRINGS = ("\nUsuário:", "\nMaria:")


def _sample_next(logits: torch.Tensor, *, temperature: float, top_k: int,
                 top_p: float, repetition_penalty: float,
                 generated_ids: list[int],
                 generator: torch.Generator | None = None) -> int:
    logits = logits.detach().float().clone()
    if (repetition_penalty and repetition_penalty != 1.0
            and generated_ids):
        ids = torch.tensor(
            sorted(set(generated_ids)), dtype=torch.long,
            device=logits.device)
        values = logits.index_select(0, ids)
        values = torch.where(
            values > 0, values / repetition_penalty,
            values * repetition_penalty)
        logits.index_copy_(0, ids, values)
    if temperature <= 0.0:
        return int(logits.argmax().item())
    logits = logits / temperature
    if top_k and top_k > 0:
        k = min(int(top_k), logits.numel())
        threshold = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(
            logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > top_p
        # o primeiro token (mais provável) é sempre mantido
        remove = torch.cat([
            torch.zeros(1, dtype=torch.bool, device=logits.device),
            remove[:-1],
        ])
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(0, sorted_indices, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum()) <= 0.0:
        # fallback determinístico se uma máscara degenerar
        return int(logits.argmax().item())
    if generator is not None:
        return int(torch.multinomial(probs, 1, generator=generator).item())
    return int(torch.multinomial(probs, 1).item())


def _trim_stop(text: str, stop_strings) -> str:
    for marker in stop_strings or ():
        if marker and marker in text:
            text = text.split(marker, 1)[0]
    return text


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    context: int | None = None,
    stop_strings=None,
    seed: int | None = None,
    device: str | torch.device | None = None,
    use_cache: bool = True,
) -> dict:
    """Gera continuação para `prompt` (texto ou lista de ids)."""
    if temperature < 0.0:
        raise ValueError("temperature precisa ser não negativa")
    if repetition_penalty <= 0.0:
        raise ValueError("repetition_penalty precisa ser positiva")
    if top_k < 0:
        raise ValueError("top_k precisa ser não negativo")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p precisa estar em (0, 1]")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens precisa ser não negativo")

    if context is None:
        spec = getattr(model, "spec", None)
        shape = getattr(model, "shape", None)
        context = (getattr(spec, "context", None)
                   or getattr(shape, "context", None) or 512)
    context = int(context)

    if isinstance(prompt, str):
        prompt_ids = list(tokenizer.encode(prompt))
    else:
        prompt_ids = [int(token) for token in prompt]
    if not prompt_ids:
        raise ValueError("prompt vazio: não há token para iniciar a geração")
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:  # pragma: no cover - modelo sem parâmetros
            device = "cpu"

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(int(seed))

    was_training = model.training
    model.eval()
    generated: list[int] = []
    try:
        use_kv = bool(use_cache) and hasattr(model, "forward_kv")
        if use_kv:
            window = list(prompt_ids[-context:])
            ids = torch.tensor([window], dtype=torch.long, device=device)
            logits, present = model.forward_kv(
                ids, past_kv=None, use_cache=True)
            next_logits = logits[0, -1]
            cached = len(window)
            for step in range(max_new_tokens):
                token = _sample_next(
                    next_logits, temperature=temperature, top_k=top_k,
                    top_p=top_p, repetition_penalty=repetition_penalty,
                    generated_ids=generated, generator=generator)
                generated.append(token)
                text = tokenizer.decode(generated)
                if any(marker and marker in text
                       for marker in (stop_strings or ())):
                    break
                if step == max_new_tokens - 1:
                    break
                window.append(token)
                if cached < context:
                    # ainda cabe na janela: o cache KV avança um token
                    step_ids = torch.tensor(
                        [[token]], dtype=torch.long, device=device)
                    logits, present = model.forward_kv(
                        step_ids, past_kv=present, use_cache=True)
                    next_logits = logits[0, -1]
                    cached += 1
                else:
                    # janela cheia: desliza e reconstrói o cache com os
                    # últimos `context` tokens (posições reiniciam em 0)
                    window = window[-context:]
                    ids = torch.tensor(
                        [window], dtype=torch.long, device=device)
                    logits, present = model.forward_kv(
                        ids, past_kv=None, use_cache=True)
                    next_logits = logits[0, -1]
        else:
            window = list(prompt_ids[-context:])
            next_logits = None
            for _ in range(max_new_tokens):
                ids = torch.tensor(
                    [window[-context:]], dtype=torch.long, device=device)
                logits = model(ids)
                if isinstance(logits, tuple):
                    logits = logits[0]
                next_logits = logits[0, -1]
                token = _sample_next(
                    next_logits, temperature=temperature, top_k=top_k,
                    top_p=top_p, repetition_penalty=repetition_penalty,
                    generated_ids=generated, generator=generator)
                generated.append(token)
                window.append(token)
                text = tokenizer.decode(generated)
                if any(marker and marker in text
                       for marker in (stop_strings or ())):
                    break
    finally:
        if was_training:
            model.train()

    raw_text = tokenizer.decode(generated)
    return {
        "text": _trim_stop(raw_text, stop_strings),
        "raw_text": raw_text,
        "token_ids": generated,
        "generated_tokens": len(generated),
    }
