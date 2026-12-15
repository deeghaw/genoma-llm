"""Corpus minusculo e preparo dos dados (previsao do proximo caractere)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

_KEEP = re.compile(r"[^a-z .,;:!?]")


def normalize(text: str) -> str:
    """Minusculas, sem acentos, so caracteres que o vocabulario conhece."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _KEEP.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class Dataset:
    vocab: list[str]
    train_ids: list[int]
    val_ids: list[int]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def stoi(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.vocab)}

    def samples(self, context: int, split: str = "train") -> list[tuple[tuple[int, ...], int]]:
        ids = self.train_ids if split == "train" else self.val_ids
        return [
            (tuple(ids[i - context : i]), ids[i])
            for i in range(context, len(ids))
        ]


def load_dataset(path: str | Path, val_fraction: float = 0.15) -> Dataset:
    text = normalize(Path(path).read_text(encoding="utf-8"))
    vocab = sorted(set(text))
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in text]
    cut = int(len(ids) * (1.0 - val_fraction))
    return Dataset(vocab=vocab, train_ids=ids[:cut], val_ids=ids[cut:])
