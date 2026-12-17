"""Evolução V5: seleção natural sobre genomas reguladores.

Cada indivíduo do genoma V5 desenvolve um organismo (OrganismSpec),
treina poucos passos no acervo e é avaliado por fitness composto:

    fitness = val_loss
              - peso_prova * nota_da_prova          (raciocínio)
              + peso_semantico * perda_semantica
              - bonus_semantico * acuracia_semantica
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
from genoma_llm.semantic_benchmark import CASES, run_lm_condition
from genoma_llm.semantic_curriculum import curriculum_examples
from genoma_llm.wiki_forager import WikiForager


def encode_semantic_example(tokenizer, example: str) -> tuple[list[int], list[int]]:
    text = example.rstrip("\n") + "\n"
    ids = tokenizer.encode(text)
    labels = [-100] * len(ids)
    raw_lines = text.splitlines(keepends=True)
    spans: list[tuple[int, int]] = []
    offset = 0
    for line in raw_lines:
        line_start = offset
        offset += len(line.encode("utf-8"))
        if line.startswith("Maria:"):
            spans.append((line_start + len(b"Maria:"), offset))
    token_start = 0
    for index, token in enumerate(ids):
        token_end = token_start + len(tokenizer.token_bytes(token))
        if any(token_start >= start and token_end <= end
               for start, end in spans):
            labels[index] = token
        token_start = token_end
    return ids, labels


def collate_semantic(items: list[tuple[list[int], list[int]]],
                     indices: list[int], context: int,
                     pad_id: int = 0):
    import torch

    xs, ys = [], []
    for index in indices:
        ids, labels = items[index]
        xs.append(ids[-context:])
        ys.append(labels[-context:])
    max_len = max(len(sequence) for sequence in xs)
    x = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    y = torch.full((len(ys), max_len), -100, dtype=torch.long)
    for row, (sequence, labels) in enumerate(zip(xs, ys)):
        x[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        y[row, :len(labels)] = torch.tensor(labels, dtype=torch.long)
    if not any(label != -100 for labels in ys for label in labels[1:]):
        raise ValueError(
            "o lote semântico não contém tokens de resposta treináveis")
    return x[:, :-1], y[:, 1:]


def select_semantic_cases(cases: list, count: int) -> list:
    if count <= 0:
        raise ValueError("a quantidade de casos semânticos precisa ser positiva")
    categories: dict[str, list] = {}
    for case in cases:
        categories.setdefault(case.category, []).append(case)
    selected = []
    offsets = {category: 0 for category in categories}
    while len(selected) < min(count, len(cases)):
        progressed = False
        for category, bucket in categories.items():
            index = offsets[category]
            if index < len(bucket):
                selected.append(bucket[index])
                offsets[category] += 1
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            break
    return selected


def semantic_lm_callback(model, tokenizer, device: str,
                         context: int, max_new_tokens: int = 48):
    import torch

    def generate(prompt: str) -> str:
        prompt_ids = tokenizer.encode(prompt)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            window = torch.tensor(
                [(prompt_ids + generated)[-context:]], device=device)
            with torch.no_grad():
                token = int(model(window)[0, -1].float().argmax().item())
            generated.append(token)
            text = tokenizer.decode(generated)
            if "\nUsuário:" in text or "\nMaria:" in text:
                break
        return tokenizer.decode(generated)

    return generate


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
    parser.add_argument("--peso-semantica", type=float, default=1.5,
                        help="bônus de acurácia no benchmark semântico")
    parser.add_argument("--peso-perda-semantica", type=float, default=0.25,
                        help="peso da perda de validação do currículo semântico")
    parser.add_argument("--exemplos-semanticos", type=int, default=256,
                        help="conversas SFT usadas por organismo candidato")
    parser.add_argument("--casos-semanticos", type=int, default=16,
                        help="casos balanceados do benchmark por candidato")
    parser.add_argument("--eff-weight", type=float, default=0.02,
                        help="penalidade por log10(params_total): "
                             "corpos gigantes não são de graça")
    parser.add_argument("--mutation-sigma", type=float, default=0.12)
    parser.add_argument("--vram-frac", type=float, default=0.85,
                        help="fatia máxima de VRAM permitida")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="recomputa blocos no backward em cada "
                             "avaliação: menos VRAM, ~15%% mais lento")
    parser.add_argument("--lineage", default="results/v5-lineage.jsonl")
    args = parser.parse_args()
    if args.exemplos_semanticos < 1:
        parser.error("--exemplos-semanticos precisa ser positivo")
    if not 1 <= args.casos_semanticos <= len(CASES):
        parser.error(
            f"--casos-semanticos precisa estar entre 1 e {len(CASES)}")
    if (not math.isfinite(args.peso_semantica)
            or not math.isfinite(args.peso_perda_semantica)
            or args.peso_semantica < 0
            or args.peso_perda_semantica < 0):
        parser.error("os pesos semânticos precisam ser finitos e não negativos")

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
    reserved_turns = {
        turn for case in CASES for turn in case.turns
    }
    semantic_train_items = [
        encode_semantic_example(tokenizer, example)
        for example in curriculum_examples(
            split="train", count=args.exemplos_semanticos, seed=args.seed,
            exclude_user_turns=reserved_turns)
    ]
    semantic_val_items = [
        encode_semantic_example(tokenizer, example)
        for example in curriculum_examples(
            split="val", count=max(32, args.exemplos_semanticos // 4),
            seed=args.seed, exclude_user_turns=reserved_turns)
    ]
    semantic_cases = select_semantic_cases(CASES, args.casos_semanticos)
    print(
        f"currículo semântico: {len(semantic_train_items)} conversas treino, "
        f"{len(semantic_val_items)} validação; "
        f"{len(semantic_cases)} casos reservados para benchmark"
    )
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
        semantic_context = min(spec.context, 192)
        semantic_batch_size = min(8, batch_size)
        semantic_order: list[int] = []
        semantic_cursor = 0
        semantic_rng = random.Random(
            args.seed + generation + int(genome.genome_id(), 16))
        for step in range(args.passos):
            is_semantic_step = (step + 1) % 4 == 0
            if is_semantic_step:
                if semantic_cursor + semantic_batch_size > len(semantic_order):
                    semantic_order = list(range(len(semantic_train_items)))
                    semantic_rng.shuffle(semantic_order)
                    semantic_cursor = 0
                indices = semantic_order[
                    semantic_cursor:semantic_cursor + semantic_batch_size]
                semantic_cursor += semantic_batch_size
                x, y = collate_semantic(
                    semantic_train_items, indices, semantic_context)
                x, y = x.to(device), y.to(device)
            else:
                x, y = batch(train_ids)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=amp):
                logits, aux = model(x, return_aux=True)
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    y.reshape(-1))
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
            semantic_losses = []
            for start in range(0, len(semantic_val_items), semantic_batch_size):
                indices = list(range(
                    start, min(len(semantic_val_items),
                               start + semantic_batch_size)))
                x, y = collate_semantic(
                    semantic_val_items, indices, semantic_context)
                logits = model(x.to(device))
                semantic_losses.append(
                    torch.nn.functional.cross_entropy(
                        logits.reshape(-1, tokenizer.vocab_size).float(),
                        y.to(device).reshape(-1),
                        ignore_index=-100,
                    ).item()
                )
            semantic_val = sum(semantic_losses) / len(semantic_losses)
            semantic_result = run_lm_condition(
                cases=semantic_cases,
                lm_callback=semantic_lm_callback(
                    model, tokenizer, device, spec.context),
            )
        eff = args.eff_weight * math.log10(max(2, spec.params_total))
        fitness = (
            val
            + args.peso_perda_semantica * semantic_val
            - args.peso_prova * prova["nota"]
            - args.peso_semantica * semantic_result["accuracy"]
            + eff
        )
        record = {
            "gen": generation,
            "genome_id": genome.genome_id(),
            "parents": parent_ids,
            "fitness": round(fitness, 4),
            "val_loss": round(val, 4),
            "prova": round(prova["nota"], 4),
            "semantic_val_loss": round(semantic_val, 4),
            "semantic_accuracy": semantic_result["accuracy"],
            "semantic_passed": semantic_result["passed"],
            "semantic_total": semantic_result["total"],
            "semantic_case_ids": [case.id for case in semantic_cases],
            "eff_penalty": round(eff, 4),
            "params_total": spec.params_total,
            "params_active": spec.params_active,
            "spec": spec.describe(),
            "signature": signature(spec),
        }
        with lineage_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        print(
            f"  {spec.describe()} | val {val:.3f} "
            f"sem-val {semantic_val:.3f} "
            f"sem {semantic_result['accuracy']:.0%} "
            f"prova {prova['nota']:.0%} fitness {fitness:.3f}"
        )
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
