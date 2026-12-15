"""Preset local: rodar na sua maquina, usando metade dela.

Inclui a correcao da v2.1: o fitness da evolucao e medido em DOIS
orcamentos (64 + 256 KiB), porque a replicacao da v2 mostrou que
evoluir num tamanho so nao garante que a receita escale.

Presets:
  leve   -- teste de fumaca, poucos minutos em CPU
  metade -- 50% da maquina: metade das threads da CPU, metade da VRAM
            (se houver GPU), corpus de 1,2M caracteres, orcamentos de
            16 KiB a 4 MiB em CPU ou 16 MiB em GPU
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np

from .data import normalize
from .develop import Architecture, develop, develop_baseline
from .experiment_v2 import CorpusV2
from .genome import Genome

ROOT = Path(__file__).resolve().parents[2]

PRESETS = {
    "leve": {
        "train_chars": 200_000, "val_chars": 24_000,
        "population": 6, "generations": 2,
        "fitness_budgets_kib": [64, 256], "fitness_steps": [150, 150],
        "budgets_kib_cpu": [16, 64, 256], "budgets_kib_gpu": [16, 64, 256],
        "final_steps": 600, "batch_size": 64,
    },
    "metade": {
        "train_chars": 1_200_000, "val_chars": 80_000,
        "population": 10, "generations": 4,
        "fitness_budgets_kib": [64, 256, 1024], "fitness_steps": [300, 300, 300],
        "budgets_kib_cpu": [16, 64, 256, 1024, 4096],
        "budgets_kib_gpu": [16, 64, 256, 1024, 4096, 16384],
        "final_steps": 2000, "batch_size": 128,
    },
}


def pick_device(requested: str) -> tuple[str, str]:
    """Retorna (backend, descricao). backend: 'cuda', 'torch-cpu' ou 'numpy'."""
    from .torch_model import torch_cuda_available

    if requested in ("auto", "cuda") and torch_cuda_available():
        import torch

        return "cuda", f"GPU {torch.cuda.get_device_name(0)} (PyTorch/CUDA)"
    if requested == "cuda":
        print("AVISO: CUDA nao disponivel (torch sem suporte a GPU ou nao "
              "instalado). Caindo para CPU/numpy.")
    return "numpy", "CPU (numpy)"


def make_model(arch: Architecture, backend: str, seed: int):
    if backend == "cuda":
        from .torch_model import TorchLM

        return TorchLM(arch, seed=seed, device="cuda", vram_fraction=0.5)
    from .fast_model import NumpyLM

    return NumpyLM(arch, seed=seed)


def effective_lr(base_lr: float, budget_kib: float) -> float:
    """LR cai com o orcamento: receita boa em 64 KiB explode em 16 MiB.

    Na rodada da RTX 5060, o genoma vencedor tinha lr ~0,0079 e a rede
    de 16 MiB divergiu (loss 3,872, pior que o acaso). Escalar o lr por
    sqrt(256/orcamento) mantem o passo proporcional ao tamanho da rede.
    """
    factor = min(1.0, math.sqrt(256.0 / max(1.0, budget_kib)))
    return base_lr * max(0.2, factor)


def train_model(
    arch: Architecture, corpus: CorpusV2, steps: int, backend: str,
    seed: int = 0, batch_size: int = 64, checkpoints: bool = False,
    init_weights: dict | None = None,
):
    budget_kib = arch.budget_bytes / 1024
    base_lr = effective_lr(arch.learning_rate, budget_kib)
    arch = dataclasses.replace(arch, learning_rate=base_lr)
    model = make_model(arch, backend, seed)
    if init_weights is not None:
        model.load_weights(init_weights)
    contexts, targets = corpus.train_windows(arch.context)
    val_c, val_t = corpus.val_subset(arch.context)
    rng = np.random.default_rng(seed + 777)
    curve: list[dict] = []
    marks = {steps // 4, steps // 2, steps} if checkpoints else {steps}
    start = time.time()
    for step in range(1, steps + 1):
        # Cosine decay ate 10% do lr: rede grande nao termina divergindo.
        decay = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        model.set_lr(base_lr * decay)
        idx = rng.integers(0, len(targets), size=batch_size)
        model.train_batch(contexts[idx], targets[idx])
        if step in marks:
            curve.append({"step": step, "val_loss": round(model.loss(val_c, val_t), 4)})
    return model, curve[-1]["val_loss"], time.time() - start, curve


def fitness_multi_budget(
    genome: Genome, corpus: CorpusV2, budgets_kib: list[int],
    steps_list: list[int], backend: str, seed: int, batch_size: int,
) -> float:
    """Fitness v2.1: media do loss em varios orcamentos (prova a escala)."""
    losses = []
    for budget_kib, steps in zip(budgets_kib, steps_list):
        arch = develop(genome, budget_kib * 1024, corpus.vocab_size, profile="v2")
        _, val_loss, _, _ = train_model(
            arch, corpus, steps, backend, seed, batch_size
        )
        losses.append(val_loss)
    return sum(losses) / len(losses)


def evolve_local(
    corpus: CorpusV2, preset: dict, backend: str, seed: int
) -> tuple[Genome, list[dict]]:
    rng = random.Random(seed)
    population = [Genome.default()] + [
        Genome.random(rng) for _ in range(preset["population"] - 1)
    ]
    history: list[dict] = []
    best_genome, best_loss = population[0], float("inf")
    for generation in range(preset["generations"]):
        scored = sorted(
            (
                (
                    fitness_multi_budget(
                        g, corpus, preset["fitness_budgets_kib"],
                        preset["fitness_steps"], backend, seed,
                        preset["batch_size"],
                    ),
                    g,
                )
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
    return best_genome, history


def run_local(preset_name: str = "metade", device: str = "auto", seed: int = 1) -> dict:
    preset = PRESETS[preset_name]
    backend, backend_desc = pick_device(device)
    threads = os.environ.get("GENOMA_THREADS", "?")
    print(f"preset '{preset_name}' | backend: {backend_desc} | "
          f"threads CPU: {threads} | semente {seed}", flush=True)

    corpus = CorpusV2(
        train_chars=preset["train_chars"], val_chars=preset["val_chars"]
    )
    budgets_kib = (
        preset["budgets_kib_gpu"] if backend == "cuda"
        else preset["budgets_kib_cpu"]
    )
    print(f"corpus: {len(corpus.train_ids)} caracteres de treino, "
          f"{len(corpus.val_ids)} de validacao, vocabulario {corpus.vocab_size}")
    print(f"loss do acaso: {math.log(corpus.vocab_size):.3f}\n", flush=True)

    print(f"[1/2] evoluindo com fitness em {preset['fitness_budgets_kib']} KiB "
          f"(populacao {preset['population']}, {preset['generations']} geracoes)...",
          flush=True)
    evolved, history = evolve_local(corpus, preset, backend, seed)
    print(f"  genoma vencedor: {evolved.size_bytes} bytes -> {evolved.to_dict()}\n",
          flush=True)

    print(f"[2/2] escala ate {budgets_kib[-1]} KiB, "
          f"{preset['final_steps']} passos por rede...", flush=True)
    rows: list[dict] = []
    best_model = None
    for budget_kib in budgets_kib:
        contenders = [("baseline fixa (a mao)", None), ("genoma evoluido", evolved)]
        if budget_kib == 256:
            contenders.insert(
                1, ("genoma aleatorio", Genome.random(random.Random(seed + 12345)))
            )
        for name, genome in contenders:
            arch = (
                develop_baseline(budget_kib * 1024, corpus.vocab_size, profile="v2")
                if genome is None
                else develop(genome, budget_kib * 1024, corpus.vocab_size, profile="v2")
            )
            print(f"  treinando {budget_kib} KiB {name} [{arch.describe()}]...",
                  flush=True)
            model, val_loss, seconds, curve = train_model(
                arch, corpus, preset["final_steps"], backend, seed,
                preset["batch_size"], checkpoints=(name == "genoma evoluido"),
            )
            rows.append(
                {
                    "budget_kib": budget_kib, "model": name,
                    "architecture": arch.describe(), "context": arch.context,
                    "params": arch.param_count, "val_loss": round(val_loss, 4),
                    "perplexity": round(math.exp(min(val_loss, 20)), 2),
                    "seconds": round(seconds, 1), "curve": curve,
                }
            )
            print(f"  {budget_kib:>6} KiB  {name:<22} loss {val_loss:.3f}  "
                  f"({seconds:.0f}s)", flush=True)
            if name == "genoma evoluido" and budget_kib == budgets_kib[-1]:
                best_model = model

    chance = math.log(corpus.vocab_size)
    evolved_rows = [r for r in rows if r["model"] == "genoma evoluido"]
    baseline_rows = [r for r in rows if r["model"] == "baseline fixa (a mao)"]
    verdict = {
        "aprende_melhor_que_acaso": evolved_rows[-1]["val_loss"] < chance,
        "escala_com_memoria": evolved_rows[-1]["val_loss"] < evolved_rows[0]["val_loss"],
        "escala_monotona": all(
            b["val_loss"] <= a["val_loss"] + 0.01
            for a, b in zip(evolved_rows, evolved_rows[1:])
        ),
        "bate_baseline_no_maior_orcamento": (
            evolved_rows[-1]["val_loss"] <= baseline_rows[-1]["val_loss"]
        ),
        "evolucao_melhorou_o_genoma": (
            history[-1]["best_fitness"] < history[0]["best_fitness"]
        ),
    }
    sample = ""
    if best_model is not None:
        prompt = normalize("maria vive em curitiba e trabalha como professora. ")
        prompt_ids = [corpus.stoi[c] for c in prompt if c in corpus.stoi]
        generated = best_model.generate(prompt_ids, length=220, seed=seed)
        sample = "".join(corpus.vocab[i] for i in generated)

    print("\nveredito:")
    for key, ok in verdict.items():
        print(f"  {'SIM' if ok else 'NAO'}  {key}")
    print(f"\namostra gerada pela maior rede:\n  {sample!r}")

    results = {
        "preset": preset_name, "backend": backend_desc, "seed": seed,
        "train_chars": int(len(corpus.train_ids)),
        "val_chars": int(len(corpus.val_ids)),
        "vocab_size": corpus.vocab_size,
        "chance_loss": round(chance, 4),
        "genome_bytes": evolved.size_bytes,
        "evolved_genome": evolved.to_dict(),
        "evolution_history": history,
        "rows": rows, "verdict": verdict, "sample": sample,
    }
    write_results_local(results)
    return results


def write_results_local(results: dict) -> tuple[Path, Path]:
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results_local.json"
    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        f"# Resultados locais — preset {results['preset']} (semente {results['seed']})",
        "",
        f"- Backend: {results['backend']}",
        f"- Corpus: {results['train_chars']} caracteres de treino, "
        f"{results['val_chars']} de validacao",
        f"- Genoma: {results['genome_bytes']} bytes; "
        f"loss do acaso: {results['chance_loss']:.3f}",
        "",
        "| Orcamento | Modelo | Contexto | Parametros | Loss val | Perplexidade | Tempo |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in results["rows"]:
        lines.append(
            f"| {row['budget_kib']} KiB | {row['model']} | {row['context']} | "
            f"{row['params']} | {row['val_loss']:.3f} | {row['perplexity']:.2f} | "
            f"{row['seconds']:.0f}s |"
        )
    lines += ["", "## Veredito", ""]
    for key, ok in results["verdict"].items():
        lines.append(f"- {'**SIM**' if ok else '**NAO**'} — {key.replace('_', ' ')}")
    lines += ["", "## Amostra gerada", "", f"> {results['sample']}", ""]
    md_path = ROOT / "RESULTS_LOCAL.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nresultados salvos em {json_path} e {md_path}")
    return json_path, md_path
