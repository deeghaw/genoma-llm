"""Tokenizer BPE byte-level, Python puro.

A criatura deixa de ler letra por letra e passa a ler pedaços de
palavra aprendidos do próprio acervo forrageado. Byte-level: qualquer
texto UTF-8 é representável, sem token desconhecido.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges: list[tuple[int, int]] = merges or []
        self._rank = {pair: i for i, pair in enumerate(self.merges)}
        self._bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self._bytes[256 + i] = self._bytes[a] + self._bytes[b]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def token_bytes(self, token_id: int) -> bytes:
        return self._bytes[token_id]


    @classmethod
    def train(cls, text: str, vocab_size: int = 4096, max_chars: int = 2_000_000) -> "BPETokenizer":
        # Treino por frequência de palavras: rápido mesmo em corpus grande.
        chunks = re.findall(r" ?\S+|\s+", text[:max_chars])
        words: dict[tuple[int, ...], int] = {}
        for chunk, freq in Counter(chunks).items():
            words[tuple(chunk.encode("utf-8"))] = freq
        merges: list[tuple[int, int]] = []
        while 256 + len(merges) < vocab_size:
            counts: Counter = Counter()
            for word, freq in words.items():
                for pair in zip(word, word[1:]):
                    counts[pair] += freq
            if not counts:
                break
            (a, b), freq = counts.most_common(1)[0]
            if freq < 2:
                break
            new_id = 256 + len(merges)
            merges.append((a, b))
            new_words: dict[tuple[int, ...], int] = {}
            for word, wfreq in words.items():
                if a not in word:
                    new_words[word] = new_words.get(word, 0) + wfreq
                    continue
                merged: list[int] = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                key = tuple(merged)
                new_words[key] = new_words.get(key, 0) + wfreq
            words = new_words
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        cache: dict[str, list[int]] = {}
        for chunk in re.findall(r" ?\S+|\s+", text):
            hit = cache.get(chunk)
            if hit is None:
                hit = self._encode_chunk(chunk)
                cache[chunk] = hit
            ids.extend(hit)
        return ids

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            pairs = [(self._rank.get(pair, 10**9), pair) for pair in zip(ids, ids[1:])]
            best_rank, (a, b) = min(pairs)
            if best_rank == 10**9:
                break
            new_id = 256 + best_rank
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self._bytes[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"merges": self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(pair) for pair in data["merges"]])

def token_id_map(old: "BPETokenizer", new: "BPETokenizer") -> dict[int, int]:
    """Mapa novo_id -> velho_id para tokens com os mesmos bytes.

    Quando o acervo cresce e o BPE retreina, os ids mudam, mas muitos
    tokens (todos os bytes e os merges frequentes) continuam existindo
    com o mesmo significado. Este mapa permite transplantar as linhas
    de embedding/head do checkpoint antigo para o tokenizer novo, em
    vez de descartar a memória da criatura a cada biblioteca maior.
    """
    old_by_bytes = {old.token_bytes(i): i for i in range(old.vocab_size)}
    return {i: old_by_bytes[new.token_bytes(i)]
            for i in range(new.vocab_size)
            if new.token_bytes(i) in old_by_bytes}

