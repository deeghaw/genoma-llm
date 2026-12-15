"""v3: o genoma gera os pesos (CPPN).

Arquitetura fixa na receita vencedora da rodada local (rasa, larga,
relu), para isolar a variavel nova: de onde vem os pesos?

  1. init aleatorio + treino      (o metodo das v1/v2)
  2. CPPN puro, sem treino        (so evolucao do genoma)
  3. CPPN-init + treino           (pesos gerados, depois gradiente)

A evolucao da CPPN usa como fitness o loss apos um treino curto no
orcamento de fitness; o CPPN puro do vencedor tambem e medido.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

from .cppn import CPPNGenome, generate_weights
from .data import normalize
from .develop import develop
from .experiment_local import make_model, pick_device, train_model
from .experiment_v2 import CorpusV2
from .genome import Genome

ROOT = Path(__file__).resolve().parents[2]

# Receita de arquitetura vencedora na RTX 5060 (preset metade, semente 1).
ARCH_GENOME = Genome.from_dict(
    {
        "depth": 0.134364, "context": 0.002106, "embedding_share": 0.445387,
        "width_ratio": 0.799116, "density": 0.515561, "locality": 0.449491,
        "act_tanh": 0.563604, "act_relu": 0.943587, "act_sigmoid": 0.176749,
        "init_scale": 0.541412, "learning_rate": 0.939149,
        "weight_decay": 0.381204,
    }
)

PRESETS_V3 = {
    "leve": {
        "train_chars": 200_000, "val_chars": 24_000,
        "population": 8, "generations": 3,
        "fitness_budget_kib": 64, "fitness_steps": 150,
        "budgets_kib_cpu": [16, 64, 256], "budgets_kib_gpu": [16, 64, 256],
        "final_steps": 600, "batch_size": 64,
    },
    "metade": {
        "train_chars": 1_200_000, "val_chars": 80_000,
        "population": 12, "generations": 6,
        "fitness_budget_kib": 256, "fitness_steps": 400,
        "budgets_kib_cpu": [64, 256, 1024, 4096],
        "budgets_kib_gpu": [64, 256, 1024, 4096, 16384],
        "final_steps": 2000, "batch_size": 128,
    },
}


def _arch(budget_kib: int, vocab_size: int):
    return develop(ARCH_GENOME, budget_kib * 1024, vocab_size, profile="v2")


def cppn_only_loss(
    genome: CPPNGenome, budget_kib: int, corpus: CorpusV2, backend: str, seed: int
) -> float:
    arch = _arch(budget_kib, corpus.vocab_size)
    model = make_model(arch, backend, seed)
    model.load_weights(generate_weights(genome, arch))
    val_c, val_t = corpus.val_subset(arch.context)
    return model.loss(val_c, val_t)


def fitness_cppn(
    genome: CPPNGenome, preset: dict, corpus: CorpusV2, backend: str, seed: int
) -> float:
    arch = _arch(preset["fitness_budget_kib"], corpus.vocab_size)
    _, val_loss, _, _ = train_model(
        arch, corpus, preset["fitness_steps"], backend, seed,
        preset["batch_size"], init_weights=generate_weights(genome, arch),
    )
    return val_loss


def evolve_cppn(
    preset: dict, corpus: CorpusV2, backend: str, seed: int
) -> tuple[CPPNGenome, list[dict]]:
    rng = random.Random(seed)
    population = [CPPNGenome.random(rng) for _ in range(preset["population"])]
    history: list[dict] = []
    best, best_loss = population[0], float("inf")
    for generation in range(preset["generations"]):
        scored = sorted(
            ((fitness_cppn(g, preset, corpus, backend, seed), g) for g in population),
            key=lambda pair: pair[0],
        )
        losses = [loss for loss, _ in scored]
        if losses[0] < best_loss:
            best_loss, best = losses[0], scored[0][1]
        history.append(
            {
                "generation": generation,
                "best_fitness": round(losses[0], 4),
                "mean_fitness": round(sum(losses) / len(losses), 4),
            }
        )
        print(f"  geracao {generation}: melhor fitness {losses[0]:.3f} "
              f"(media {sum(losses) / len(losses):.3f})", flush=True)
        elites = [g for _, g in scored[:2]]
        children = elites[:]
        pool = [g for _, g in scored[: max(3, preset["population"] // 2)]]
        while len(children) < preset["population"]:
            children.append(
                rng.choice(pool).crossover(rng.choice(pool), rng).mutate(rng)
            )
        population = children
    return best, history


def run_v3(preset_name: str = "leve", device: str = "auto", seed: int = 1) -> dict:
    preset = PRESETS_V3[preset_name]
    backend, backend_desc = pick_device(device)
    corpus = CorpusV2(
        train_chars=preset["train_chars"], val_chars=preset["val_chars"]
    )
    budgets_kib = (
        preset["budgets_kib_gpu"] if backend == "cuda"
        else preset["budgets_kib_cpu"]
    )
    print(f"v3 preset '{preset_name}' | backend: {backend_desc} | semente {seed}")
    print(f"corpus: {len(corpus.train_ids)} caracteres, "
          f"vocabulario {corpus.vocab_size}, loss do acaso "
          f"{math.log(corpus.vocab_size):.3f}\n", flush=True)

    print(f"[1/2] evoluindo a CPPN (fitness: treino curto em "
          f"{preset['fitness_budget_kib']} KiB)...", flush=True)
    evolved, history = evolve_cppn(preset, corpus, backend, seed)
    print(f"  genoma CPPN vencedor: {evolved.size_bytes} bytes "
          f"({len(evolved.weights)} pesos)\n", flush=True)

    print("[2/2] comparando origens dos pesos por orcamento...", flush=True)
    rows: list[dict] = []
    best_model = None
    for budget_kib in budgets_kib:
        arch = _arch(budget_kib, corpus.vocab_size)
        generated = generate_weights(evolved, arch)

        pure_loss = cppn_only_loss(evolved, budget_kib, corpus, backend, seed)
        rows.append(
            {"budget_kib": budget_kib, "model": "cppn puro (sem treino)",
             "params": arch.param_count, "val_loss": round(pure_loss, 4),
             "perplexity": round(math.exp(min(pure_loss, 20)), 2), "seconds": 0.0}
        )
        print(f"  {budget_kib:>6} KiB  cppn puro (sem treino)   loss {pure_loss:.3f}",
              flush=True)

        for name, init in (
            ("init aleatorio + treino", None),
            ("cppn-init + treino", generated),
        ):
            model, val_loss, seconds, _ = train_model(
                arch, corpus, preset["final_steps"], backend, seed,
                preset["batch_size"], init_weights=init,
            )
            rows.append(
                {"budget_kib": budget_kib, "model": name,
                 "params": arch.param_count, "val_loss": round(val_loss, 4),
                 "perplexity": round(math.exp(min(val_loss, 20)), 2),
                 "seconds": round(seconds, 1)}
            )
            print(f"  {budget_kib:>6} KiB  {name:<24} loss {val_loss:.3f}  "
                  f"({seconds:.0f}s)", flush=True)
            if name == "cppn-init + treino" and budget_kib == budgets_kib[-1]:
                best_model = model

    chance = math.log(corpus.vocab_size)
    pure = [r for r in rows if r["model"] == "cppn puro (sem treino)"]
    cppn_init = [r for r in rows if r["model"] == "cppn-init + treino"]
    random_init = [r for r in rows if r["model"] == "init aleatorio + treino"]
    verdict = {
        "cppn_puro_melhor_que_acaso": pure[-1]["val_loss"] < chance,
        "cppn_init_bate_aleatorio_no_maior_orcamento": (
            cppn_init[-1]["val_loss"] <= random_init[-1]["val_loss"]
        ),
        "cppn_init_escala_com_memoria": (
            cppn_init[-1]["val_loss"] < cppn_init[0]["val_loss"]
        ),
        "evolucao_melhorou_a_cppn": (
            history[-1]["best_fitness"] < history[0]["best_fitness"]
        ),
    }
    sample = ""
    if best_model is not None:
        prompt = normalize("maria vive em curitiba e trabalha como professora. ")
        prompt_ids = [corpus.stoi[c] for c in prompt if c in corpus.stoi]
        generated_ids = best_model.generate(prompt_ids, length=220, seed=seed)
        sample = "".join(corpus.vocab[i] for i in generated_ids)

    print("\nveredito:")
    for key, ok in verdict.items():
        print(f"  {'SIM' if ok else 'NAO'}  {key}")
    print(f"\namostra (cppn-init, maior orcamento):\n  {sample!r}")

    results = {
        "preset": preset_name, "backend": backend_desc, "seed": seed,
        "train_chars": int(len(corpus.train_ids)),
        "vocab_size": corpus.vocab_size, "chance_loss": round(chance, 4),
        "cppn_genome_bytes": evolved.size_bytes,
        "cppn_genome_weights": [round(w, 6) for w in evolved.weights],
        "evolution_history": history, "rows": rows,
        "verdict": verdict, "sample": sample,
    }
    write_results_v3(results, preset_name)
    return results


def write_results_v3(results: dict, preset_name: str) -> tuple[Path, Path]:
    suffix = "" if preset_name == "leve" else "_local"
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"results_v3{suffix}.json"
    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        f"# Resultados v3 — genoma CPPN gera os pesos (preset {preset_name})",
        "",
        f"- Backend: {results['backend']}; semente {results['seed']}",
        f"- Corpus: {results['train_chars']} caracteres; "
        f"loss do acaso: {results['chance_loss']:.3f}",
        f"- Genoma CPPN: **{results['cppn_genome_bytes']} bytes** gerando "
        "todos os pesos da rede",
        "",
        "## Evolucao da CPPN",
        "",
        "| Geracao | Melhor fitness | Fitness media |",
        "|---|---|---|",
    ]
    for row in results["evolution_history"]:
        lines.append(
            f"| {row['generation']} | {row['best_fitness']:.3f} | "
            f"{row['mean_fitness']:.3f} |"
        )
    lines += [
        "",
        "## Origem dos pesos por orcamento",
        "",
        "| Orcamento | Modelo | Parametros | Loss val | Perplexidade |",
        "|---|---|---|---|---|",
    ]
    for row in results["rows"]:
        lines.append(
            f"| {row['budget_kib']} KiB | {row['model']} | {row['params']} | "
            f"{row['val_loss']:.3f} | {row['perplexity']:.2f} |"
        )
    lines += ["", "## Veredito", ""]
    for key, ok in results["verdict"].items():
        lines.append(f"- {'**SIM**' if ok else '**NAO**'} — {key.replace('_', ' ')}")
    lines += ["", "## Amostra gerada", "", f"> {results['sample']}", ""]
    md_path = ROOT / f"RESULTS_V3{suffix.upper()}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nresultados salvos em {json_path} e {md_path}")
    return json_path, md_path
