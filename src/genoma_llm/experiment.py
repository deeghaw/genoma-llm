"""O teste de viabilidade.

Tres perguntas, tres medicoes:

1. Um genoma de dezenas de bytes consegue gerar uma rede que aprende
   linguagem melhor que o acaso?            -> loss de validacao vs ln(vocab)
2. O MESMO genoma, com mais memoria, vira uma rede melhor (escala)?
                                              -> loss caindo com o orcamento
3. Evoluir o genoma bate uma arquitetura fixa desenhada a mao, com o
   mesmo orcamento?                          -> genoma evoluido vs baseline

Se as tres respostas forem "sim", a ideia merece a versao seria
(transformer gerado por genoma, GPU, corpus de verdade). Se nao, o
experimento mostra onde ela quebra -- que tambem e um resultado.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

from .data import Dataset, load_dataset, normalize
from .develop import Architecture, develop, develop_baseline
from .genome import Genome
from .model import NeuralLM

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "data" / "corpus.txt"


def train_and_evaluate(
    arch: Architecture,
    dataset: Dataset,
    epochs: int,
    seed: int = 0,
    max_samples_per_epoch: int = 1600,
) -> tuple[NeuralLM, float, float]:
    model = NeuralLM(arch, seed=seed)
    train = dataset.samples(arch.context, "train")
    val = dataset.samples(arch.context, "val")
    rng = random.Random(seed + 999)
    start = time.time()
    for _ in range(epochs):
        order = train[:]
        rng.shuffle(order)
        for context, target in order[:max_samples_per_epoch]:
            model.train_one(context, target)
    return model, model.loss(val), time.time() - start


def evaluate_genome(
    genome: Genome, budget_bytes: int, dataset: Dataset, epochs: int, seed: int = 0
) -> float:
    arch = develop(genome, budget_bytes, dataset.vocab_size)
    _, val_loss, _ = train_and_evaluate(arch, dataset, epochs, seed)
    return val_loss


def evolve(
    dataset: Dataset,
    budget_bytes: int,
    population_size: int = 10,
    generations: int = 4,
    epochs: int = 3,
    seed: int = 0,
) -> tuple[Genome, list[dict]]:
    rng = random.Random(seed)
    population = [Genome.default()] + [
        Genome.random(rng) for _ in range(population_size - 1)
    ]
    history: list[dict] = []
    best_genome, best_loss = population[0], float("inf")

    for generation in range(generations):
        scored = sorted(
            (
                (evaluate_genome(g, budget_bytes, dataset, epochs, seed), g)
                for g in population
            ),
            key=lambda pair: pair[0],
        )
        losses = [loss for loss, _ in scored]
        if losses[0] < best_loss:
            best_loss, best_genome = losses[0], scored[0][1]
        history.append(
            {
                "generation": generation,
                "best_val_loss": round(losses[0], 4),
                "mean_val_loss": round(sum(losses) / len(losses), 4),
            }
        )
        elites = [g for _, g in scored[:2]]
        children = elites[:]
        while len(children) < population_size:
            parent_a = rng.choice([g for _, g in scored[: max(3, population_size // 2)]])
            parent_b = rng.choice([g for _, g in scored[: max(3, population_size // 2)]])
            children.append(parent_a.crossover(parent_b, rng).mutate(rng))
        population = children

    return best_genome, history


def run_experiment(quick: bool = False, seed: int = 0) -> dict:
    dataset = load_dataset(DEFAULT_CORPUS)
    budgets = [4 * 1024, 16 * 1024] if quick else [4 * 1024, 16 * 1024, 64 * 1024]
    evolve_budget = 16 * 1024
    pop, gens, evo_epochs = (6, 2, 1) if quick else (8, 3, 2)
    final_epochs = 3 if quick else 5

    print(f"corpus: {len(dataset.train_ids) + len(dataset.val_ids)} caracteres, "
          f"vocabulario de {dataset.vocab_size} simbolos")
    print(f"loss do acaso (chutar sempre): {math.log(dataset.vocab_size):.3f}\n")

    print(f"[1/2] evoluindo o genoma com orcamento de {evolve_budget // 1024} KiB "
          f"(populacao {pop}, {gens} geracoes)...")
    evolved, history = evolve(dataset, evolve_budget, pop, gens, evo_epochs, seed)
    for row in history:
        print(f"  geracao {row['generation']}: melhor loss {row['best_val_loss']:.3f} "
              f"(media {row['mean_val_loss']:.3f})")
    print(f"  genoma vencedor: {evolved.size_bytes} bytes -> {evolved.to_dict()}\n")

    random_genome = Genome.random(random.Random(seed + 12345))
    contenders = [
        ("baseline fixa (a mao)", None),
        ("genoma aleatorio", random_genome),
        ("genoma evoluido", evolved),
    ]

    print("[2/2] mesmo genoma, orcamentos crescentes (teste de escala)...")
    rows: list[dict] = []
    best_model: NeuralLM | None = None
    for budget in budgets:
        for name, genome in contenders:
            arch = (
                develop_baseline(budget, dataset.vocab_size)
                if genome is None
                else develop(genome, budget, dataset.vocab_size)
            )
            model, val_loss, seconds = train_and_evaluate(
                arch, dataset, final_epochs, seed
            )
            rows.append(
                {
                    "budget_kib": budget // 1024,
                    "model": name,
                    "architecture": arch.describe(),
                    "params": arch.param_count,
                    "val_loss": round(val_loss, 4),
                    "perplexity": round(math.exp(min(val_loss, 20)), 2),
                    "seconds": round(seconds, 1),
                }
            )
            print(f"  {budget // 1024:>3} KiB  {name:<22} loss {val_loss:.3f}  "
                  f"[{arch.describe()}]")
            if name == "genoma evoluido" and budget == budgets[-1]:
                best_model = model

    chance = math.log(dataset.vocab_size)
    evolved_rows = [r for r in rows if r["model"] == "genoma evoluido"]
    baseline_rows = [r for r in rows if r["model"] == "baseline fixa (a mao)"]
    verdict = {
        "aprende_melhor_que_acaso": evolved_rows[-1]["val_loss"] < chance,
        "escala_com_memoria": evolved_rows[-1]["val_loss"] < evolved_rows[0]["val_loss"],
        "bate_baseline_no_maior_orcamento": (
            evolved_rows[-1]["val_loss"] <= baseline_rows[-1]["val_loss"]
        ),
    }

    sample = ""
    if best_model is not None:
        prompt = normalize("o dna ")
        stoi = dataset.stoi
        prompt_ids = [stoi[c] for c in prompt if c in stoi]
        generated = best_model.generate(prompt_ids, length=140, seed=seed)
        sample = "".join(dataset.vocab[i] for i in generated)

    print("\nveredito:")
    for key, ok in verdict.items():
        print(f"  {'SIM' if ok else 'NAO'}  {key}")
    print(f"\namostra gerada pela maior rede do genoma evoluido:\n  {sample!r}")

    return {
        "seed": seed,
        "quick": quick,
        "vocab_size": dataset.vocab_size,
        "chance_loss": round(chance, 4),
        "genome_bytes": evolved.size_bytes,
        "evolved_genome": evolved.to_dict(),
        "evolution_history": history,
        "rows": rows,
        "verdict": verdict,
        "sample": sample,
    }


def write_results(results: dict, out_dir: Path | None = None) -> tuple[Path, Path]:
    out_dir = out_dir or (ROOT / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Resultados do teste de viabilidade",
        "",
        f"- Genoma evoluido: **{results['genome_bytes']} bytes** "
        f"(12 genes em float32)",
        f"- Loss do acaso: **{results['chance_loss']:.3f}** "
        f"(vocabulario de {results['vocab_size']} simbolos)",
        "",
        "## Evolucao do genoma",
        "",
        "| Geracao | Melhor loss | Loss media |",
        "|---|---|---|",
    ]
    for row in results["evolution_history"]:
        lines.append(
            f"| {row['generation']} | {row['best_val_loss']:.3f} | {row['mean_val_loss']:.3f} |"
        )
    lines += [
        "",
        "## Escala: mesmo genoma, mais memoria",
        "",
        "| Orcamento | Modelo | Parametros | Loss val | Perplexidade | Arquitetura |",
        "|---|---|---|---|---|---|",
    ]
    for row in results["rows"]:
        lines.append(
            f"| {row['budget_kib']} KiB | {row['model']} | {row['params']} | "
            f"{row['val_loss']:.3f} | {row['perplexity']:.2f} | {row['architecture']} |"
        )
    lines += ["", "## Veredito", ""]
    for key, ok in results["verdict"].items():
        lines.append(f"- {'**SIM**' if ok else '**NAO**'} — {key.replace('_', ' ')}")
    lines += [
        "",
        "## Amostra gerada (maior rede do genoma evoluido)",
        "",
        f"> {results['sample']}",
        "",
        "## Genoma vencedor",
        "",
        "```json",
        json.dumps(results["evolved_genome"], indent=2),
        "```",
        "",
    ]
    md_path = ROOT / "RESULTS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
