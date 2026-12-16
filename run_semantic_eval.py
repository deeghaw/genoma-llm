"""Avaliação comparativa da camada semântica e do SFT semântico.

Compara quatro condições no mesmo benchmark inédito:

    base_lm           transformer base (checkpoint de diálogo)
    base_lm+agente    agente semântico com fallback no transformer base
    semantic_lm       transformer após SFT semântico
    semantic_lm+agente agente semântico com fallback no LM semântico

Também mede a acurácia hold-out do classificador de intenções e salva o
relatório JSON em `results/`.

Uso:
    py run_semantic_eval.py                     (completo)
    py run_semantic_eval.py --pular-lm          (só agente, sem GPU)
    py run_semantic_eval.py --saida results/x.json
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from genoma_llm.semantic_benchmark import (evaluate_intents, format_report,
                                           run_agent_condition,
                                           run_lm_condition, save_report)
from genoma_llm.semantic_text import fold


def build_lm_callback(checkpoint: str | Path, preset: str = "metade",
                      max_new: int = 48):
    """Carrega um checkpoint e devolve callback determinístico de geração."""
    import torch
    from genoma_llm.bpe import BPETokenizer
    from genoma_llm.transformer_genome import develop
    from run_v4 import PRESETS, build_model

    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint não encontrado: {path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5, 0)
    saved = torch.load(path, map_location=device, weights_only=False)
    vocab_size = saved["vocab_size"]
    tokenizer = BPETokenizer.load(
        Path(f"data/tokenizer-{vocab_size}.json"))
    used_preset = saved.get("preset") or preset
    if used_preset not in PRESETS:
        used_preset = preset
    shape = develop(
        saved["genome"], PRESETS[used_preset]["budget_kib"], vocab_size)
    model = build_model(shape, vocab_size).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    parameters = sum(p.numel() for p in model.parameters())

    def generate(prompt: str) -> str:
        ids = tokenizer.encode(prompt)
        generated: list[int] = []
        for _ in range(max_new):
            window = torch.tensor(
                [(ids + generated)[-shape.context:]], device=device)
            with torch.inference_mode():
                nxt = int(model(window)[0, -1].argmax().item())
            generated.append(nxt)
            text = tokenizer.decode(generated)
            if "\nUsuário:" in text or "\nMaria:" in text:
                break
        text = tokenizer.decode(generated)
        for marker in ("\nUsuário:", "\nMaria:"):
            if marker in text:
                text = text.split(marker)[0]
        return text.strip()

    generate.info = {  # type: ignore[attr-defined]
        "checkpoint": str(path),
        "preset": used_preset,
        "device": device,
        "parameters": parameters,
        "max_new": max_new,
        "origem": saved.get("origem"),
        "semantic_val_loss": saved.get("semantic_val_loss"),
        "semantic_passos": saved.get("semantic_passos"),
    }
    return generate


def _release(callback) -> None:
    try:
        del callback
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-base", default="data/checkpoint-dialogo.pt")
    parser.add_argument("--checkpoint-semantico",
                        default="data/checkpoint-semantico.pt")
    parser.add_argument("--preset", default="metade")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--saida", default="results/semantic-benchmark.json")
    parser.add_argument("--pular-lm", action="store_true",
                        help="mede apenas o agente sem carregar checkpoints")
    parser.add_argument("--apenas-base", action="store_true",
                        help="compara o transformer base com e sem agente")
    args = parser.parse_args()
    if args.pular_lm and args.apenas_base:
        parser.error("--pular-lm e --apenas-base não podem ser usados juntos")

    results: dict[str, dict] = {}
    metadata: dict = {
        "data": datetime.now().astimezone().isoformat(),
        "checkpoint_base": args.checkpoint_base,
        "checkpoint_semantico": args.checkpoint_semantico,
        "preset": args.preset,
        "modo": (
            "agente_sem_lm" if args.pular_lm
            else "base_com_agente" if args.apenas_base
            else "completo"
        ),
    }
    intents = evaluate_intents()
    metadata["intents_held_out"] = {
        "acuracia": intents["acuracia"],
        "corretos": intents["corretos"],
        "total": intents["total"],
    }

    if args.pular_lm:
        results["agente"] = run_agent_condition(use_fallback=False)
        print(format_report(results, intents))
        path = save_report(args.saida, results, metadata, intents)
        print(f"relatório salvo em {path}")
        return

    checkpoints = [("base", args.checkpoint_base)]
    if not args.apenas_base:
        checkpoints.append(("semantic", args.checkpoint_semantico))
    for label, checkpoint in checkpoints:
        callback = build_lm_callback(
            checkpoint, preset=args.preset, max_new=args.max_tokens)
        info = callback.info  # type: ignore[attr-defined]
        metadata[f"{label}_info"] = info
        print(
            f"[{label}] {checkpoint} | {info['device']} | "
            f"{info['parameters']} parâmetros | max_new={args.max_tokens}"
        )
        lm_name = "base_lm" if label == "base" else "semantic_lm"
        agent_name = f"{lm_name}+agente"
        results[lm_name] = run_lm_condition(lm_callback=callback)
        print(f"  {lm_name}: {results[lm_name]['accuracy']:.4f}")
        results[agent_name] = run_agent_condition(
            fallback_lm=callback, use_fallback=True)
        print(f"  {agent_name}: {results[agent_name]['accuracy']:.4f} "
              f"(fallbacks: {results[agent_name].get('fallback_cases', 0)})")
        _release(callback)

    print()
    print(format_report(results, intents))
    path = save_report(args.saida, results, metadata, intents)
    print(f"\nrelatório salvo em {path}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
