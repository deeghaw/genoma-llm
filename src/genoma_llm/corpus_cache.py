"""Tokenização em blocos com cache em disco do acervo.

Tokenizar ~650 milhões de caracteres em Python puro leva alguns minutos
e, feito em uma lista gigante, custa muita memória. Aqui o texto é
cortado em blocos respeitando quebras de linha, codificado em um buffer
compacto int32 e salvo em cache junto de um selo (tamanho do acervo +
hash do tokenizer). Enquanto o acervo e o tokenizer não mudarem, o
treino carrega o cache direto.
"""
from __future__ import annotations

from array import array
import hashlib
import json
import time
from pathlib import Path


def tokenizer_fingerprint(tokenizer) -> str:
    payload = json.dumps(tokenizer.merges, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _chunks(text: str, chunk_chars: int):
    n = len(text)
    pos = 0
    while pos < n:
        end = min(n, pos + chunk_chars)
        if end < n:
            floor = pos + chunk_chars // 2
            cut = text.rfind("\n\n", floor, end)
            if cut == -1:
                cut = text.rfind("\n", floor, end)
            if cut == -1:
                cut = text.rfind(" ", floor, end)
            if cut != -1:
                end = cut + 1
        if end <= pos:
            end = min(n, pos + chunk_chars)
        yield pos, end, text[pos:end]
        pos = end


def tokenize_corpus(
    text: str,
    tokenizer,
    cache_path: str | Path | None = None,
    chunk_chars: int = 2_000_000,
    log=None,
):
    """Devolve tensor int32 de ids; usa/atualiza cache se fornecido."""
    import torch

    cache_path = Path(cache_path) if cache_path else None
    meta_path = (cache_path.with_suffix(cache_path.suffix + ".meta.json")
                 if cache_path else None)
    fingerprint = tokenizer_fingerprint(tokenizer)
    meta = {
        "corpus_chars": len(text),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_fingerprint": fingerprint,
    }
    if cache_path and cache_path.exists() and meta_path and meta_path.exists():
        try:
            saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if saved_meta == meta:
                ids = torch.load(cache_path, map_location="cpu", weights_only=True)
                if log:
                    log(f"tokens do acervo carregados do cache: "
                        f"{len(ids):,} ids ({cache_path})")
                return ids.to(torch.int32)
        except Exception as error:  # cache corrompido: refaz
            if log:
                log(f"cache de tokens inválido ({error}); refazendo")

    started = time.time()
    buffer = array("I")
    last_report = 0
    for pos, end, chunk in _chunks(text, chunk_chars):
        buffer.extend(tokenizer.encode(chunk))
        if log and (end - last_report >= 80_000_000 or end == len(text)):
            elapsed = max(1e-6, time.time() - started)
            log(f"  tokenizando acervo: {end:,}/{len(text):,} caracteres "
                f"({end / elapsed / 1e6:.1f} M car/s, "
                f"{len(buffer):,} tokens)")
            last_report = end
    ids = torch.frombuffer(buffer, dtype=torch.int32).clone()
    if cache_path and meta_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
        torch.save(ids, tmp)
        tmp.replace(cache_path)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    if log:
        log(f"acervo tokenizado: {len(ids):,} tokens em "
            f"{time.time() - started:.0f}s")
    return ids
