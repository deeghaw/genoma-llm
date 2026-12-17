import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.genome_v5 import GenomeV5, GENE_NAMES
from genoma_llm.organism import (batch_for_context, develop_v5,
                                 estimate_training_bytes, grow_spec,
                                 inherit_weights, moeify_spec)

VOCAB = 512
BUDGET = 8 * 1024 * 1024  # 8 MiB -> ~2M parâmetros


def _spec(genome):
    return develop_v5(genome, BUDGET, VOCAB)


def test_genome_bounds_and_mutate():
    rng = random.Random(0)
    genome = GenomeV5.random(rng)
    for _ in range(50):
        genome = genome.mutate(rng, sigma=0.5, rate=0.8)
        assert len(genome.genes) == len(GENE_NAMES)
        assert all(0.0 <= g <= 1.0 for g in genome.genes)


def test_genome_serialization_roundtrip():
    rng = random.Random(1)
    genome = GenomeV5.random(rng)
    data = genome.to_dict()
    assert set(data) == set(GENE_NAMES)
    restored = GenomeV5.from_dict(data)
    assert all(abs(a - b) < 1e-6 for a, b in zip(restored.genes, genome.genes))
    assert restored.genome_id() == genome.genome_id()


def test_develop_respects_budget_and_is_deterministic():
    rng = random.Random(2)
    genome = GenomeV5.random(rng)
    spec_a = _spec(genome)
    spec_b = _spec(genome)
    assert spec_a == spec_b
    assert spec_a.params_total * 4 <= BUDGET
    assert spec_a.params_active <= spec_a.params_total
    assert spec_a.d_model % spec_a.n_head == 0
    assert len(spec_a.moe_mask) == spec_a.n_layer


def test_oversized_genome_shrinks_to_fit():
    # Genoma com todos os genes no máximo pede um corpo gigante;
    # o desenvolvimento deve encolher contexto/profundidade até
    # caber no orçamento em vez de estourar ou morrer.
    genome = GenomeV5(tuple([0.99] * len(GENE_NAMES)))
    spec = develop_v5(genome, 2 * 1024 * 1024, VOCAB)
    assert spec.params_total * 4 <= 2 * 1024 * 1024
    assert spec.n_layer <= genome.n_layer
    assert spec.context <= genome.context


def test_different_genomes_different_organisms():
    rng = random.Random(3)
    specs = {_spec(GenomeV5.random(rng)).describe() for _ in range(12)}
    # Genomas aleatórios devem produzir fenótipos estruturalmente
    # diferentes — senão a genética não está expressando nada.
    assert len(specs) >= 6


def test_moe_creates_sparse_active_params():
    rng = random.Random(4)
    # genomes com moe_frac alto e experts altos -> ativos < totais
    genes = GenomeV5.default().genes
    idx_e = GENE_NAMES.index("experts")
    idx_m = GENE_NAMES.index("moe_frac")
    idx_t = GENE_NAMES.index("topk")
    genes = list(genes)
    genes[idx_e] = 0.9   # 16 experts
    genes[idx_m] = 0.95  # quase todos os blocos MoE
    genes[idx_t] = 0.0   # top_k = 1
    spec = _spec(GenomeV5(tuple(genes)))
    assert spec.n_experts == 16 and spec.top_k == 1
    assert spec.params_active < spec.params_total * 0.7


def test_param_count_matches_model():
    torch = pytest.importorskip("torch")
    from genoma_llm.organism_torch import OrganismV5

    genome = GenomeV5.default()
    spec = develop_v5(genome, 4 * 1024 * 1024, 256)
    model = OrganismV5(spec, seed=0)
    real = sum(p.numel() for p in model.parameters())
    assert real == spec.params_total


def test_forward_and_aux():
    torch = pytest.importorskip("torch")
    from genoma_llm.organism_torch import OrganismV5

    genome = GenomeV5.default()
    spec = develop_v5(genome, 4 * 1024 * 1024, 256)
    model = OrganismV5(spec, seed=0)
    x = torch.randint(0, 256, (2, min(16, spec.context)))
    logits, aux = model(x, return_aux=True)
    assert logits.shape == (2, x.shape[1], 256)
    # aux pode ser None se nenhum bloco for MoE; com default tem alguns
    if spec.moe_layers:
        assert aux is not None


def test_grow_and_inherit():
    torch = pytest.importorskip("torch")
    from genoma_llm.organism_torch import OrganismV5

    genome = GenomeV5.default()
    spec = _spec(genome)
    parent = OrganismV5(spec, seed=0)
    grown = grow_spec(spec, add_layers=2, add_experts=1,
                      add_context=128, rng=random.Random(0))
    assert grown.n_layer == spec.n_layer + 2
    assert grown.params_total > spec.params_total
    child = OrganismV5(grown, seed=1)
    copied = inherit_weights(parent, child)
    assert copied, "nenhum peso herdado"
    # tok/head e blocos antigos continuam idênticos no filho
    child_state = child.state_dict()
    parent_state = parent.state_dict()
    for key in ("tok.weight", "head.weight", "head.bias"):
        assert torch.equal(child_state[key], parent_state[key])
    # primeiro bloco antigo preservado
    for key in parent_state:
        if key.startswith("blocks.0.") and "(parcial)" not in key:
            ck = key if key in child_state else None
            if ck is not None and child_state[ck].shape == parent_state[key].shape:
                assert torch.equal(child_state[ck], parent_state[key])


def test_grow_context_keeps_old_positions():
    torch = pytest.importorskip("torch")
    from genoma_llm.organism_torch import OrganismV5

    genome = GenomeV5.default()
    spec = _spec(genome)
    parent = OrganismV5(spec, seed=0)
    grown = grow_spec(spec, add_context=256, rng=random.Random(0))
    assert grown.context == spec.context + 256
    child = OrganismV5(grown, seed=1)
    inherit_weights(parent, child)
    assert torch.equal(child.state_dict()["pos.weight"][:spec.context],
                       parent.state_dict()["pos.weight"])


def test_moeify_preserves_function_and_grows_params():
    torch = pytest.importorskip("torch")
    from genoma_llm.organism_torch import OrganismV5

    genome = GenomeV5.default()
    spec = _spec(genome)
    parent = OrganismV5(spec, seed=0).eval()

    moe_spec = moeify_spec(spec, n_experts=8, top_k=1)
    assert moe_spec.params_total > spec.params_total
    assert moe_spec.params_active < moe_spec.params_total
    child = OrganismV5(moe_spec, seed=1).eval()
    inherit_weights(parent, child)

    x = torch.randint(0, VOCAB, (2, min(16, spec.context)))
    with torch.no_grad():
        parent_logits = parent(x)
        child_logits = child(x)
    # Todos os experts nascem cópias da FFN densa: a banca MoE
    # reproduz exatamente a função do bloco denso.
    assert torch.allclose(parent_logits, child_logits, atol=1e-5)


def test_estimate_training_bytes_positive():
    genome = GenomeV5.default()
    spec = _spec(genome)
    est = estimate_training_bytes(spec, token_budget=8192)
    assert est["total"] > spec.params_total * 12
    assert est["ativacoes"] > 0


def test_batch_for_context():
    for context in (128, 512, 2048):
        assert batch_for_context(context, 8192) * context <= 8192
        assert batch_for_context(context, 8192) >= 2
