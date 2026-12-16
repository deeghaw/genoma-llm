"""Evolução do corpo da Maria: seleção do genoma do transformer.

População de genomas, cada um nasce num transformer do mesmo orçamento,
treina poucos passos no acervo e é avaliado por:
  fitness = loss de validação - peso_prova * nota da prova
(menor é melhor; a prova usa a mesma semente para todos os indivíduos
de uma geração — comparação pareada — e semente nova na geração
seguinte, para ninguém decorar o exame). O batch se ajusta ao contexto
para todos lerem o mesmo número de tokens por passo: com batch fixo,
contexto 1024 lia 8x mais que contexto 128 nos mesmos passos, e a
seleção premiava quem comeu mais. Os melhores cruzam e mutam. O genoma
vencedor vai para data/genome-evoluido.json e o run_v4.py passa a usá-lo.

Uso:
    py run_evolve.py                 (população 6, 3 gerações, leve)
    py run_evolve.py --populacao 8 --geracoes 5 --passos 200
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.reasoning import make_questions, score_questions
from genoma_llm.transformer_genome import (batch_for_context, crossover,
                                           develop, mutate, random_genome)
from genoma_llm.wiki_forager import WikiForager
from run_v4 import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--populacao", type=int, default=6)
    parser.add_argument("--geracoes", type=int, default=3)
    parser.add_argument("--passos", type=int, default=150)
    parser.add_argument("--orcamento-kib", type=int, default=8192)
    parser.add_argument("--cache", default="data/wiki")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--peso-prova", type=float, default=1.5,
                        help="peso da nota da prova no fitness")
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5, 0)
    print(f"backend: {device}")

    text = WikiForager(cache_dir=args.cache).corpus_text()
    tok_path = Path("data/tokenizer-4096.json")
    if not tok_path.exists():
        tok_path = Path("data/tokenizer-2048.json")
    if tok_path.exists():
        tokenizer = BPETokenizer.load(tok_path)
    else:
        # Ambiente novo (ex.: Colab): treina o tokenizer do acervo.
        print("tokenizer não encontrado; treinando BPE 2048 do acervo...")
        tokenizer = BPETokenizer.train(text, vocab_size=2048)
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(tok_path)
    ids = tokenizer.encode(text[:3_000_000])
    split = int(len(ids) * 0.95)
    train_ids = torch.tensor(ids[:split], dtype=torch.long)
    val_ids = torch.tensor(ids[split:], dtype=torch.long)
    print(f"acervo: {len(text)} caracteres, {len(ids)} tokens, vocab {tokenizer.vocab_size}")

    rng = random.Random(args.seed)
    population = [random_genome(rng) for _ in range(args.populacao)]
    saved = Path("data/genome-evoluido.json")
    if saved.exists():
        population[0] = json.loads(saved.read_text(encoding="utf-8"))["genome"]
        print("campeão anterior entra na população")

    def evaluate(genome, generation, proof_seed):
        shape = develop(genome, args.orcamento_kib, tokenizer.vocab_size)
        torch.manual_seed(args.seed + generation)
        model = build_model(shape, tokenizer.vocab_size).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=shape.learning_rate,
                                      weight_decay=0.01)
        gen = torch.Generator().manual_seed(args.seed)
        # Tokens por passo constantes entre contextos (ver docstring):
        # contexto 128 -> batch 64, 256 -> 32, 512 -> 16, 1024 -> 8.
        batch_size = batch_for_context(shape.context)

        def batch(data, size=batch_size):
            starts = torch.randint(0, len(data) - shape.context - 1, (size,),
                                   generator=gen)
            x = torch.stack([data[s:s + shape.context] for s in starts])
            y = torch.stack([data[s + 1:s + shape.context + 1] for s in starts])
            return x.to(device), y.to(device)

        model.train()
        for _ in range(args.passos):
            x, y = batch(train_ids)
            loss = torch.nn.functional.cross_entropy(
                model(x).view(-1, tokenizer.vocab_size), y.view(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = sum(torch.nn.functional.cross_entropy(
                model(x).view(-1, tokenizer.vocab_size), y.view(-1)).item()
                for x, y in (batch(val_ids) for _ in range(8))) / 8

            def logprob(prompt, continuation):
                p_ids = tokenizer.encode(prompt)
                c_ids = tokenizer.encode(continuation)
                seq = (p_ids + c_ids)[-shape.context:]
                logits = model(torch.tensor([seq], device=device))[0]
                logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
                start = len(seq) - len(c_ids)
                return sum(logp[start - 1 + i, t].item()
                           for i, t in enumerate(c_ids)) / max(1, len(c_ids))

            prova = score_questions(
                make_questions(seed=proof_seed, per_kind=20), logprob)
        fitness = val - args.peso_prova * prova["nota"]
        print(f"  {shape.describe()} batch={batch_size} | val {val:.3f} "
              f"prova {prova['nota']:.0%} fitness {fitness:.3f}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        return fitness

    best_genome, best_fitness = None, float("inf")
    for generation in range(args.geracoes):
        # Mesma prova para toda a geração (pareada); semente nova na
        # próxima, para o elite não decorar o exame ao ser reavaliado.
        proof_seed = rng.randint(0, 10**9)
        print(f"geração {generation} (semente da prova: {proof_seed}):")
        started = time.time()
        scored = sorted(((evaluate(g, generation, proof_seed), g)
                         for g in population),
                        key=lambda pair: pair[0])
        print(f"  melhor fitness {scored[0][0]:.3f} ({time.time() - started:.0f}s)")
        if scored[0][0] < best_fitness:
            best_fitness, best_genome = scored[0]
        parents = [g for _f, g in scored[: max(2, args.populacao // 2)]]
        population = [scored[0][1]]  # elitismo
        while len(population) < args.populacao:
            child = crossover(rng.choice(parents), rng.choice(parents), rng)
            population.append(mutate(child, rng))

    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps({"genome": best_genome, "fitness": best_fitness},
                                indent=2), encoding="utf-8")
    shape = develop(best_genome, args.orcamento_kib, tokenizer.vocab_size)
    print(f"\ngenoma vencedor salvo em {saved} (fitness {best_fitness:.3f})")
    print(shape.describe())
    print("o run_v4.py passa a usar esse genoma nas próximas rodadas")


if __name__ == "__main__":
    main()
