"""Teste de viabilidade v2: corpus maior, contexto longo, treino longo.

A v1 saturou por falta de dado e contexto curto. A v2 corrige os dois:
corpus sintetico estruturado de ~400 mil caracteres (validacao de outra
semente), contexto de 16-64 caracteres codificado no genoma, treino em
numpy com Adam e orcamentos de 16 KiB a 512 KiB.

A pergunta continua a mesma: o MESMO genoma, com mais memoria, vira uma
rede melhor?
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .corpus_v2 import generate_text
from .data import normalize
from .develop import Architecture, develop, develop_baseline
from .genome import Genome
from .fast_model import NumpyLM

ROOT = Path(__file__).resolve().parents[2]
TRAIN_CHARS = 400_000
VAL_CHARS = 40_000


class CorpusV2:
    def __init__(self, train_chars: int = TRAIN_CHARS, val_chars: int = VAL_CHARS):
        train_text = normalize(generate_text(train_chars, seed=1001))
        val_text = normalize(generate_text(val_chars, seed=2002))
        self.vocab = sorted(set(train_text) | set(val_text))
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.train_ids = np.array([self.stoi[c] for c in train_text], dtype=np.int32)
        self.val_ids = np.array([self.stoi[c] for c in val_text], dtype=np.int32)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def _windows(ids: np.ndarray, context: int):
        windows = np.lib.stride_tricks.sliding_window_view(ids, context)
        return windows[:-1], ids[context:]

    def train_windows(self, context: int):
        return self._windows(self.train_ids, context)

    def val_subset(self, context: int, size: int = 6000):
        contexts, targets = self._windows(self.val_ids, context)
        if len(targets) > size:
            idx = np.linspace(0, len(targets) - 1, size).astype(int)
            return contexts[idx], targets[idx]
        return contexts, targets


def train_fast(
    arch: Architecture,
    corpus: CorpusV2,
    steps: int,
    seed: int = 0,
    batch_size: int = 64,
    checkpoints: bool = False,
) -> tuple[NumpyLM, float, float, list[dict]]:
    model = NumpyLM(arch, seed=seed)
    contexts, targets = corpus.train_windows(arch.context)
    val_c, val_t = corpus.val_subset(arch.context)
    rng = np.random.default_rng(seed + 777)
    curve: list[dict] = []
    marks = {steps // 4, steps // 2, steps} if checkpoints else {steps}
    start = time.time()
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(targets), size=batch_size)
        model.train_batch(contexts[idx], targets[idx])
        if step in marks:
            curve.append({"step": step, "val_loss": round(model.loss(val_c, val_t), 4)})
    return model, curve[-1]["val_loss"], time.time() - start, curve


def evaluate_genome_v2(
    genome: Genome, budget_bytes: int, corpus: CorpusV2, steps: int, seed: int = 0
) -> float:
    arch = develop(genome, budget_bytes, corpus.vocab_size, profile="v2")
    _, val_loss, _, _ = train_fast(arch, corpus, steps, seed)
    return val_loss


def evolve_v2(
    corpus: CorpusV2,
    budget_bytes: int,
    population_size: int = 8,
    generations: int = 3,
    steps: int = 700,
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
                (evaluate_genome_v2(g, budget_bytes, corpus, steps, seed), g)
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
        print(f"  geracao {generation}: melhor loss {losses[0]:.3f} "
              f"(media {sum(losses) / len(losses):.3f})")
        elites = [g for _, g in scored[:2]]
        children = elites[:]
        pool = [g for _, g in scored[: max(3, population_size // 2)]]
        while len(children) < population_size:
            children.append(
                rng.choice(pool).crossover(rng.choice(pool), rng).mutate(rng)
            )
        population = children
    return best_genome, history


def run_experiment_v2(quick: bool = False, seed: int = 0) -> dict:
    corpus = CorpusV2(
        train_chars=80_000 if quick else TRAIN_CHARS,
        val_chars=16_000 if quick else VAL_CHARS,
    )
    budgets = [16 * 1024, 64 * 1024] if quick else [
        16 * 1024, 64 * 1024, 256 * 1024, 512 * 1024
    ]
    evolve_budget = 64 * 1024
    pop, gens, evo_steps = (6, 2, 300) if quick else (8, 3, 600)
    final_steps = 800 if quick else 2500

    print(f"corpus v2: {len(corpus.train_ids)} caracteres de treino, "
          f"{len(corpus.val_ids)} de validacao, vocabulario {corpus.vocab_size}")
    print(f"loss do acaso: {math.log(corpus.vocab_size):.3f}\n")
    print(f"[1/2] evoluindo o genoma com orcamento de {evolve_budget // 1024} KiB...")
    evolved, history = evolve_v2(corpus, evolve_budget, pop, gens, evo_steps, seed)
    print(f"  genoma vencedor: {evolved.size_bytes} bytes -> {evolved.to_dict()}\n")

    print(f"[2/2] escala: mesmo genoma, {final_steps} passos de treino por rede...")
    rows: list[dict] = []
    best_model: NumpyLM | None = None
    for budget in budgets:
        contenders = [("baseline fixa (a mao)", None), ("genoma evoluido", evolved)]
        if budget == evolve_budget:
            contenders.insert(
                1, ("genoma aleatorio", Genome.random(random.Random(seed + 12345)))
            )
        for name, genome in contenders:
            arch = (
                develop_baseline(budget, corpus.vocab_size, profile="v2")
                if genome is None
                else develop(genome, budget, corpus.vocab_size, profile="v2")
            )
            model, val_loss, seconds, curve = train_fast(
                arch, corpus, final_steps, seed,
                checkpoints=(name == "genoma evoluido"),
            )
            rows.append(
                {
                    "budget_kib": budget // 1024,
                    "model": name,
                    "architecture": arch.describe(),
                    "context": arch.context,
                    "params": arch.param_count,
                    "val_loss": round(val_loss, 4),
                    "perplexity": round(math.exp(min(val_loss, 20)), 2),
                    "seconds": round(seconds, 1),
                    "curve": curve,
                }
            )
            print(f"  {budget // 1024:>4} KiB  {name:<22} loss {val_loss:.3f}  "
                  f"[{arch.describe()}]  ({seconds:.0f}s)")
            if name == "genoma evoluido" and budget == budgets[-1]:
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
            history[-1]["best_val_loss"] < history[0]["best_val_loss"]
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
    print(f"\namostra gerada pela maior rede do genoma evoluido:\n  {sample!r}")

    return {
        "seed": seed,
        "quick": quick,
        "train_chars": int(len(corpus.train_ids)),
        "val_chars": int(len(corpus.val_ids)),
        "vocab_size": corpus.vocab_size,
        "chance_loss": round(chance, 4),
        "genome_bytes": evolved.size_bytes,
        "evolved_genome": evolved.to_dict(),
        "evolution_history": history,
        "final_steps": final_steps,
        "rows": rows,
        "verdict": verdict,
        "sample": sample,
    }


def write_results_v2(results: dict) -> tuple[Path, Path]:
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results_v2.json"
    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Resultados v2 — corpus maior, contexto longo, treino longo",
        "",
        f"- Corpus: **{results['train_chars']} caracteres** de treino, "
        f"{results['val_chars']} de validacao (sementes diferentes), "
        f"vocabulario de {results['vocab_size']} simbolos",
        f"- Genoma evoluido: **{results['genome_bytes']} bytes**; "
        f"loss do acaso: **{results['chance_loss']:.3f}**",
        f"- Treino final: {results['final_steps']} passos de batch 64 por rede (Adam)",
        "",
        "## Evolucao do genoma (orcamento de 64 KiB)",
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
        "| Orcamento | Modelo | Contexto | Parametros | Loss val | Perplexidade | Arquitetura |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in results["rows"]:
        lines.append(
            f"| {row['budget_kib']} KiB | {row['model']} | {row['context']} | "
            f"{row['params']} | {row['val_loss']:.3f} | {row['perplexity']:.2f} | "
            f"{row['architecture']} |"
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
    md_path = ROOT / "RESULTS_V2.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
