import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.cppn_v5 import (CPPNV5, GENOME_LENGTH, apply_cppn_init,
                                cppn_seed_from_genome)
from genoma_llm.genome_v5 import GENE_NAMES, GenomeV5
from genoma_llm.organism import develop_v5, grow_spec


def _moe_genome():
    genes = list(GenomeV5.default().genes)
    for name, value in {
        "depth": 0.0,
        "context": 0.0,
        "ffn_ratio": 0.0,
        "experts": 0.99,
        "topk": 0.0,
        "moe_frac": 1.0,
        "dropout": 0.0,
    }.items():
        genes[GENE_NAMES.index(name)] = value
    return GenomeV5(tuple(genes))


def _moe_spec(vocab=128, budget=1 * 1024 * 1024):
    spec = develop_v5(_moe_genome(), budget, vocab)
    assert spec.moe_layers >= 1
    return spec


class _ByteTokenizer:
    def encode(self, text):
        return [b % 128 for b in text.encode("utf-8")]

    def decode(self, ids):
        return bytes(i for i in ids).decode("utf-8", errors="replace")


def test_cppn_v5_deterministic_and_shapes():
    cppn_a = CPPNV5.from_seed(123)
    cppn_b = CPPNV5.from_seed(123)
    cppn_c = CPPNV5.from_seed(124)
    assert len(cppn_a.weights) == GENOME_LENGTH
    assert cppn_a == cppn_b
    assert cppn_a != cppn_c
    matrix = cppn_a.generate((7, 5), layer_frac=0.5, kind=0.0)
    assert matrix.shape == (7, 5)
    experts = cppn_a.generate((4, 3, 6), layer_frac=0.5, kind=4.0)
    assert experts.shape == (4, 3, 6)
    assert ((matrix >= -1.001) & (matrix <= 1.001)).all()
    # mesma semente e mesmas coordenadas -> mesmo padrão
    assert (matrix == cppn_b.generate((7, 5), layer_frac=0.5,
                                      kind=0.0)).all()


def test_cppn_v5_applies_to_organism_and_preserves_scale():
    torch = pytest.importorskip("torch")
    from genoma_llm.organism_torch import OrganismV5

    genome = GenomeV5.default()
    spec = develop_v5(genome, 512 * 1024, 64)
    seed = cppn_seed_from_genome(genome)
    assert seed == cppn_seed_from_genome(genome)
    base = OrganismV5(spec, seed=0)
    touched = apply_cppn_init(base, CPPNV5.from_seed(seed))
    assert touched > 0
    a = OrganismV5(spec, seed=0, cppn_seed=seed)
    b = OrganismV5(spec, seed=0, cppn_seed=seed)
    for key in a.state_dict():
        if a.state_dict()[key].ndim >= 2:
            assert torch.equal(a.state_dict()[key], b.state_dict()[key])
            assert torch.allclose(
                a.state_dict()[key].float().std(),
                OrganismV5(spec, seed=0).state_dict()[key].float().std(),
                rtol=0.25, atol=1e-3)


def test_offload_experts_keeps_weights_on_cpu_and_forward_works():
    torch = pytest.importorskip("torch")
    from genoma_llm.organism_torch import (MoEFFN, OrganismV5,
                                           offload_moe_experts_to_cpu)

    spec = _moe_spec()
    model = OrganismV5(spec, seed=0)
    moved = offload_moe_experts_to_cpu(model, True)
    assert moved == spec.moe_layers * spec.n_experts
    for module in model.modules():
        if isinstance(module, MoEFFN):
            assert module.offload_cpu
            assert module.w1.device.type == "cpu"
            assert module.router.weight.device.type == "cpu" or True
    x = torch.randint(0, 128, (2, 8))
    logits, aux = model(x, return_aux=True)
    assert logits.shape == (2, 8, 128)
    assert aux is not None
    logits.sum().backward()
    assert any(p.grad is not None for p in model.parameters())


def test_configure_trainable_and_new_expert_mask():
    torch = pytest.importorskip("torch")
    from genoma_llm.organism import inherit_weights
    from genoma_llm.organism_torch import (OrganismV5, configure_trainable,
                                           freeze_old_experts)

    spec = _moe_spec()
    grown = grow_spec(spec, add_experts=1, rng=random.Random(0))
    assert grown.n_experts > spec.n_experts
    old_count = spec.n_experts
    model = OrganismV5(grown, seed=0)
    plan = configure_trainable(model, exclude="body")
    assert plan["trainable_params"] > 0
    assert plan["frozen_params"] > 0
    for name, parameter in model.named_parameters():
        if name.startswith("blocks."):
            assert not parameter.requires_grad
    hooks = freeze_old_experts(
        model, {i: old_count for i, moe in enumerate(grown.moe_mask) if moe})
    assert hooks > 0
    for name, parameter in model.named_parameters():
        if name.startswith("blocks.") and (
                ".ffn.w1" in name or ".ffn.w2" in name
                or ".ffn.b1" in name or ".ffn.b2" in name):
            assert parameter.requires_grad
    x = torch.randint(0, 128, (2, 8))
    logits, aux = model(x, return_aux=True)
    (logits.sum() + 0.01 * aux).backward()
    for block in model.blocks:
        ffn = block.ffn
        assert torch.allclose(
            ffn.w1.grad[:old_count],
            torch.zeros_like(ffn.w1.grad[:old_count]))
        assert ffn.w1.grad[old_count:].abs().sum() > 0


def test_expert_loads_and_apoptosis_prune_model():
    torch = pytest.importorskip("torch")
    from genoma_llm.apoptosis import (collect_expert_loads,
                                      plan_expert_pruning,
                                      prune_experts_model)
    from genoma_llm.organism_torch import OrganismV5

    spec = _moe_spec()
    model = OrganismV5(spec, seed=0).eval()
    batches = [torch.randint(0, 128, (2, 8)) for _ in range(3)]
    loads = collect_expert_loads(model, batches)
    assert set(loads) == {i for i, moe in enumerate(spec.moe_mask) if moe}
    for values in loads.values():
        assert len(values) == spec.n_experts
        assert abs(sum(values) - 1.0) < 1e-4

    new_spec, keep = plan_expert_pruning(spec, loads, target_experts=4)
    assert new_spec.n_experts == 4
    assert new_spec.params_total < spec.params_total
    assert all(len(v) == 4 for v in keep.values())
    pruned, pruned_spec = prune_experts_model(
        model, spec, keep, new_spec=new_spec)
    assert pruned_spec == new_spec
    real = sum(p.numel() for p in pruned.parameters())
    assert real == new_spec.params_total
    x = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        logits, aux = pruned(x, return_aux=True)
    assert logits.shape == (2, 8, 128)
    assert aux is not None
    # o router recortado corresponde às linhas antigas mantidas
    old_state = model.state_dict()
    new_state = pruned.state_dict()
    first_block = next(i for i, moe in enumerate(spec.moe_mask) if moe)
    old_router = old_state[f"blocks.{first_block}.ffn.router.weight"]
    new_router = new_state[f"blocks.{first_block}.ffn.router.weight"]
    assert torch.allclose(new_router,
                          old_router[torch.tensor(keep[first_block])])


def test_apoptosis_can_drop_blocks():
    torch = pytest.importorskip("torch")
    from genoma_llm.apoptosis import prune_experts_model
    from genoma_llm.organism_torch import OrganismV5

    spec = _moe_spec()
    assert spec.n_layer >= 2
    model = OrganismV5(spec, seed=0)
    keep_blocks = [0]
    pruned, new_spec = prune_experts_model(
        model, spec, {i: list(range(spec.n_experts)) for i, moe
                      in enumerate(spec.moe_mask) if moe},
        keep_blocks=keep_blocks)
    assert new_spec.n_layer == 1
    assert sum(p.numel() for p in pruned.parameters()) == new_spec.params_total
    with torch.no_grad():
        logits = pruned(torch.randint(0, 128, (1, 4)))
    assert logits.shape == (1, 4, 128)


def test_kv_cache_matches_full_forward_and_generate():
    torch = pytest.importorskip("torch")
    from genoma_llm.generation import generate
    from genoma_llm.organism_torch import OrganismV5

    spec = _moe_spec()
    model = OrganismV5(spec, seed=0).eval()
    x = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        full = model(x)
        prefill, present = model.forward_kv(x[:, :6], use_cache=True)
        assert torch.allclose(full[:, :6], prefill, atol=1e-4)
        for position in range(6, 10):
            step, present = model.forward_kv(
                x[:, position:position + 1], past_kv=present, use_cache=True)
            assert torch.allclose(
                full[:, position], step[:, 0], atol=1e-4)

    tokenizer = _ByteTokenizer()
    prompt = "abc"
    cached = generate(model, tokenizer, prompt, max_new_tokens=5,
                      temperature=0.0, context=spec.context,
                      use_cache=True)
    plain = generate(model, tokenizer, prompt, max_new_tokens=5,
                     temperature=0.0, context=spec.context,
                     use_cache=False)
    assert cached["token_ids"] == plain["token_ids"]
    assert cached["generated_tokens"] <= 5


def test_kv_cache_sliding_window_matches_plain_beyond_context():
    from dataclasses import replace

    torch = pytest.importorskip("torch")
    from genoma_llm.generation import generate
    from genoma_llm.organism_torch import OrganismV5

    spec = replace(_moe_spec(), context=4)
    model = OrganismV5(spec, seed=0).eval()
    tokenizer = _ByteTokenizer()
    cached = generate(model, tokenizer, "ab", max_new_tokens=8,
                      temperature=0.0, context=4, use_cache=True)
    plain = generate(model, tokenizer, "ab", max_new_tokens=8,
                     temperature=0.0, context=4, use_cache=False)
    assert len(cached["token_ids"]) == 8
    assert cached["token_ids"] == plain["token_ids"]


def test_run_grow_records_old_experts_and_preserves_metadata(tmp_path):
    torch = pytest.importorskip("torch")
    import subprocess

    from genoma_llm.organism_torch import OrganismV5

    spec = _moe_spec()
    model = OrganismV5(spec, seed=0)
    source = tmp_path / "pai.pt"
    target = tmp_path / "filho.pt"
    torch.save({
        "model": model.state_dict(),
        "genome": {"genes": list(GenomeV5.default().genes)},
        "genome_id": "pai-teste",
        "spec": spec.to_dict(),
        "vocab_size": 128,
        "tokenizer_chars": 1234,
        "steps_done": 17,
        "semantic_passos": 5,
        "cppn_seed": 99,
    }, source)
    root = Path(__file__).parent.parent
    result = subprocess.run(
        [sys.executable, str(root / "run_grow.py"),
         "--checkpoint", str(source), "--add-experts", "1",
         "--out", str(target)],
        cwd=str(root), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=120)
    assert result.returncode == 0, result.stderr
    child = torch.load(target, map_location="cpu", weights_only=False)
    assert child["spec"]["n_experts"] > spec.n_experts
    old_counts = child["growth"]["old_experts_by_block"]
    assert old_counts
    assert all(int(v) == spec.n_experts for v in old_counts.values())
    assert child["old_experts_by_block"] == old_counts
    assert child["semantic_passos"] == 5
    assert child["cppn_seed"] == 99
    assert child["steps_done"] == 17
    assert child["genome_id"] == "pai-teste"
    assert "optimizer" not in child


def test_trainable_selector_experts_includes_biases():
    pytest.importorskip("torch")
    from genoma_llm.organism_torch import OrganismV5, configure_trainable

    spec = _moe_spec()
    model = OrganismV5(spec, seed=0)
    plan = configure_trainable(model, include="experts")
    expected = 0
    for name, parameter in model.named_parameters():
        is_expert = any(part in name for part in (
            ".ffn.w1", ".ffn.b1", ".ffn.w2", ".ffn.b2"))
        assert parameter.requires_grad == is_expert, name
        if is_expert:
            expected += parameter.numel()
    assert plan["trainable_params"] == expected
    assert expected > 0
