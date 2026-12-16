import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.transformer_genome import (batch_for_context, develop,
                                           mutate, random_genome)


def test_bpe_roundtrip_portugues():
    text = "A fotossíntese é o processo pelo qual as plantas produzem energia. " * 50
    tok = BPETokenizer.train(text, vocab_size=512)
    assert tok.vocab_size > 256
    assert tok.decode(tok.encode(text)) == text
    # Compressão real: menos tokens que caracteres.
    assert len(tok.encode(text)) < len(text) // 2


def test_bpe_save_load(tmp_path):
    tok = BPETokenizer.train("biologia biologia biologia " * 100, vocab_size=400)
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode("biologia") == tok.encode("biologia")


def test_develop_respects_budget_and_scales():
    rng = random.Random(1)
    genome = random_genome(rng)
    small = develop(genome, budget_kib=4096, vocab_size=4096)
    big = develop(genome, budget_kib=65536, vocab_size=4096)
    assert small.params * 4 <= 4096 * 1024
    assert big.params * 4 <= 65536 * 1024
    assert big.d_model > small.d_model
    assert big.d_model % big.n_head == 0


def test_batch_for_context_equaliza_tokens_por_passo():
    # Na evolução, todos os genomas leem os mesmos tokens por passo,
    # qualquer que seja o contexto que o gene escolheu.
    for context in (128, 256, 512, 1024):
        assert batch_for_context(context) * context == 8192


def test_mutate_stays_in_range():
    rng = random.Random(2)
    genome = random_genome(rng)
    for _ in range(50):
        genome = mutate(genome, rng, scale=0.5)
        assert all(0.0 <= v <= 1.0 for v in genome.values())


def test_token_id_map_preserva_tokens_iguais():
    from genoma_llm.bpe import token_id_map
    old = BPETokenizer.train("biologia dna evolucao " * 100, vocab_size=400)
    new = BPETokenizer.train("biologia dna quimica fisica " * 100, vocab_size=400)
    mapping = token_id_map(old, new)
    # Todos os 256 bytes sempre transplantam; merges comuns também.
    assert len(mapping) >= 256
    for new_id, old_id in mapping.items():
        assert new.token_bytes(new_id) == old.token_bytes(old_id)
