"""Evolução V5: seleção natural sobre genomas reguladores.

Cada indivíduo do genoma V5 desenvolve um organismo (OrganismSpec),
treina poucos passos no acervo e é avaliado por fitness composto:

    fitness = val_loss
              - peso_prova * nota_da_prova          (raciocínio)
              + eff_weight * log10(params_total)   (custo do corpo)

Diferenças em relação à evolução V4:

  - niching por assinatura arquitetural: a seleção de pais preserva
    diversidade — dois indivíduos com a mesma (camadas, experts,
    contexto) não podem lotar o grupo reprodutor. Sem isso a
    população converge para um único corpo e a 'evolução' vira
    hill-climbing disfarçado;
  - linhagem: cada avaliação vai para results/v5-lineage.jsonl com
    genome_id, assinatura, componentes do fitness e parâmetros
    totais/ativos — dá para reconstruir a árvore depois;
  - o campeão anterior (data/genome-v5.json) reentra na população,
    como na V4, mas agora SEM sobrescrever o genome-evoluido.json
    da V4 — são linhagens independentes.

Uso:
    py run_evolve_v5.py                      (pop 6, 3 gerações, leve)
    py run_evolve_v5.py --populacao 8 --geracoes 4 --passos 200
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.corpus_cache import tokenize_corpus
from genoma_llm.genome_v5 import GenomeV5
from genoma_llm.organism import (batch_for_context, develop_v5,
                                 estimate_training_bytes)
from genoma_llm.organism_torch import OrganismV5
from genoma_llm.reasoning import make_questions, score_questions
from genoma_llm.wiki_forager import WikiForager


def signature(spec) -> tuple:
    """Assinatura arquitetural para niching: corpos estruturalmente
    diferentes não competem pelo mesmo nicho."""
    return (spec.n_layer // 4, spec.n_experts, spec.top_k,
            spec.context // 512, spec.moe_layers)


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--populacao", type=int, default=6)
    parser.add_argument("--geracoes", type=int, default=3)
    parser.add_argument("--passos", type=int, default=120)
    parser.add_argument("--budget-mib", type=float, default=32.0,
                        help="orçamento de parâmetros por indivíduo")
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--cache", default="data/wiki")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--peso-prova", type=float, default=1.5)
    parser.add_argument("--eff-weight", type=float, default=0.02,
                        help="penalidade por log10(params_total): "
                             "corpos gigantes não são de graça")
    parser.add_argument("--mutation-sigma", type=float, default=0.12)
    parser.add_argument("--vram-frac", type=float, default=0.85,
                        help="fatia máxima de VRAM permitida")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="recomputa blocos no backward em cada "
                             "avaliação: menos VRAM, ~15% mais lento")
    parser.add_argument("--lineage", default="results/v5-lineage.jsonl")
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_frac, 0)
    print(f"backend: {device}")

    text = WikiForager(cache_dir=args.cache).corpus_text()
    tok_path = Path(f"data/tokenizer-{args.vocab}.json")
    if tok_path.exists():
        tokenizer = BPETokenizer.load(tok_path)
    else:
        tokenizer = BPETokenizer.train(text, vocab_size=args.vocab)
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(tok_path)
    ids = tokenize_corpus(
        text, tokenizer,
        cache_path=Path(f"data/corpus-tokens-{args.vocab}.pt"), log=None)
    split = int(len(ids) * 0.95)
    train_ids = ids[:split].clone()
    val_ids = ids[split:].clone()
    del ids
    print(f"acervo: {len(text)} caracteres, {len(train_ids)} tokens treino, "
          f"vocab {tokenizer.vocab_size}")

    budget_bytes = int(args.budget_mib * 1024 * 1024)
    rng = random.Random(args.seed)
    population = [GenomeV5.random(rng) for _ in range(args.populacao)]
    champ_path = Path("data/genome-v5.json")
    if champ_path.exists():
        population[0] = GenomeV5.from_dict(
            json.loads(champ_path.read_text(encoding="utf-8"))["genome"])
        print("campeão V5 anterior entra na população")

    lineage_path = Path(args.lineage)
    lineage_path.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(genome: GenomeV5, generation: int, proof_seed: int,
                 parent_ids: list[str]):
        spec = develop_v5(genome, budget_bytes, tokenizer.vocab_size)
        torch.manual_seed(args.seed + generation)
        model = OrganismV5(spec, seed=args.seed + generation,
                           grad_checkpoint=args.grad_checkpoint).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=spec.learning_rate,
            weight_decay=spec.weight_decay)
        gen = torch.Generator().manual_seed(args.seed)
        batch_size = batch_for_context(spec.context, args.token_budget)

        def batch(data):
            starts = torch.randint(0, len(data) - spec.context - 1,
                                   (batch_size,), generator=gen)
            x = torch.stack([data[s:s + spec.context] for s in starts])
            y = torch.stack([data[s + 1:s + spec.context + 1] for s in starts])
            return x.long().to(device), y.long().to(device)

        model.train()
        amp = device == "cuda"
        for _ in range(args.passos):
            x, y = batch(train_ids)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=amp):
                logits, aux = model(x, return_aux=True)
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)).float(), y.view(-1))
                if aux is not None:
                    loss = loss + 0.01 * aux
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = sum(torch.nn.functional.cross_entropy(
                model(x).view(-1, tokenizer.vocab_size).float(),
                y.view(-1)).item()
                for x, y in (batch(val_ids) for _ in range(8))) / 8

            def logprob(prompt, continuation):
                p_ids = tokenizer.encode(prompt)
                c_ids = tokenizer.encode(continuation)
                seq = (p_ids + c_ids)[-spec.context:]
                logits = model(torch.tensor([seq], device=device))[0]
                logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
                start = len(seq) - len(c_ids)
                return sum(logp[start - 1 + i, t].item()
                           for i, t in enumerate(c_ids)) / max(1, len(c_ids))

            prova = score_questions(
                make_questions(seed=proof_seed, per_kind=10), logprob)
        eff = args.eff_weight * math.log10(max(2, spec.params_total))
        fitness = val - args.peso_prova * prova["nota"] + eff
        record = {
            "gen": generation,
            "genome_id": genome.genome_id(),
            "parents": parent_ids,
            "fitness": round(fitness, 4),
            "val_loss": round(val, 4),
            "prova": round(prova["nota"], 4),
            "eff_penalty": round(eff, 4),
            "params_total": spec.params_total,
            "params_active": spec.params_active,
            "spec": spec.describe(),
            "signature": signature(spec),
        }
        with lineage_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        print(f"  {spec.describe()} | val {val:.3f} prova "
              f"{prova['nota']:.0%} fitness {fitness:.3f}")
        del model, optimizer
        if device == "cuda":
            torch.cuda.empty_cache()
        return fitness, genome, spec

    best_genome, best_fitness = None, float("inf")
    for generation in range(args.geracoes):
        proof_seed = rng.randint(0, 10**9)  # prova pareada na geração
        print(f"geração {generation} (prova seed {proof_seed}):")
        started = time.time()
        scored = []
        for g in population:
            fit, gg, ss = evaluate(g, generation, proof_seed, [])
            scored.append((fit, gg, ss))
        scored.sort(key=lambda pair: pair[0])
        print(f"  melhor fitness {scored[0][0]:.3f} "
              f"({time.time() - started:.0f}s)")
        if scored[0][0] < best_fitness:
            best_fitness, best_genome = scored[0][0], scored[0][1]

        # Pais: elite + niching — no máximo 2 por assinatura.
        elite = scored[0][1]
        parents = [elite]
        niche_count: dict[tuple, int] = {signature(scored[0][2]): 1}
        for _fit, g, spec_g in scored[1:]:
            sig = signature(spec_g)
            if niche_count.get(sig, 0) >= 2:
                continue
            niche_count[sig] = niche_count.get(sig, 0) + 1
            parents.append(g)
            if len(parents) >= max(2, args.populacao // 2):
                break
        while len(parents) < 2:
            parents.append(scored[rng.randrange(len(scored))][1])

        population = [elite]
        while len(population) < args.populacao:
            child = GenomeV5.crossover(
                rng.choice(parents), rng.choice(parents), rng)
            population.append(child.mutate(rng, sigma=args.mutation_sigma))

    champ_path.parent.mkdir(parents=True, exist_ok=True)
    champ_path.write_text(json.dumps(
        {"genome": best_genome.to_dict(), "fitness": best_fitness,
         "genome_id": best_genome.genome_id()}, indent=2),
        encoding="utf-8")
    spec = develop_v5(best_genome, budget_bytes, tokenizer.vocab_size)
    print(f"\ncampeão V5 salvo em {champ_path} (fitness {best_fitness:.3f})")
    print(spec.describe())
    print(f"linhagem completa em {lineage_path}")


if __name__ == "__main__":
    main()
