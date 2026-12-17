"""Avaliação comparável de checkpoints V4 e V5.

Mesma régua para os dois corpos: mesma divisão 95/5 do acervo,
mesmo token-budget por lote e a mesma prova de raciocínio com seed
fixa. É o instrumento do benchmark justo — sem ele, 'a V5 é pior'
é só impressão.

Uso:
    py eval_checkpoint.py --checkpoint data/checkpoint-metade.pt
    py eval_checkpoint.py --checkpoint data/checkpoint-v5-grown.pt \
        --json results/eval-v5-grown.json
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.organism import batch_for_context
from genoma_llm.reasoning import make_questions, score_questions


def load_body(ckpt_path: Path, device: str):
    """Devolve (model, shape_ou_spec, saved, descricao)."""
    import torch

    saved = torch.load(ckpt_path, map_location=device,
                       weights_only=False)
    vocab_size = saved["vocab_size"]
    if "spec" in saved:
        from genoma_llm.organism import OrganismSpec
        from genoma_llm.organism_torch import OrganismV5
        spec = OrganismSpec.from_dict(saved["spec"])
        model = OrganismV5(spec, seed=0).to(device)
        model.load_state_dict(saved["model"])
        return model, spec, saved, f"V5 {spec.describe()}"

    from genoma_llm.transformer_genome import develop
    from run_v4 import PRESETS, build_model
    preset = saved.get("preset") or "metade"
    shape = develop(saved["genome"],
                    PRESETS[preset]["budget_kib"], vocab_size)
    model = build_model(shape, vocab_size).to(device)
    model.load_state_dict(saved["model"])
    return model, shape, saved, f"V4 {shape.describe()} preset={preset}"


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=12345,
                        help="seed fixa da prova e dos lotes de validação")
    parser.add_argument("--val-batches", type=int, default=10)
    parser.add_argument("--prova-per-kind", type=int, default=20)
    parser.add_argument("--token-budget", type=int, default=16384)
    parser.add_argument("--json", help="grava o resultado em JSON")
    parser.add_argument("--amostras", type=int, default=0,
                        help="quantas continuações greedy imprimir")
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.9, 0)

    ckpt_path = Path(args.checkpoint)
    model, shape, saved, descricao = load_body(ckpt_path, device)
    model.eval()
    context = shape.context
    vocab_size = saved["vocab_size"]
    tokenizer = BPETokenizer.load(
        Path(f"data/tokenizer-{vocab_size}.json"))

    ids = torch.load(f"data/corpus-tokens-{vocab_size}.pt",
                     map_location="cpu", weights_only=True)
    split = int(len(ids) * 0.95)
    val_ids = ids[split:].clone()
    del ids

    # ---- validação: lotes com a mesma régua do run_v5 -------------------
    batch_size = batch_for_context(context, args.token_budget)
    gen = torch.Generator().manual_seed(args.seed)

    def batch(data):
        starts = torch.randint(0, len(data) - context - 1,
                               (batch_size,), generator=gen)
        x = torch.stack([data[s:s + context] for s in starts])
        y = torch.stack([data[s + 1:s + context + 1] for s in starts])
        return x.long().to(device), y.long().to(device)

    losses = []
    with torch.no_grad():
        for _ in range(args.val_batches):
            x, y = batch(val_ids)
            logits = model(x)
            losses.append(torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)).float(),
                y.view(-1)).item())
    val_loss = sum(losses) / len(losses)

    # ---- prova de raciocínio: seed fixa para todos os corpos -----------
    def logprob(prompt_text, continuation):
        prompt_ids = tokenizer.encode(prompt_text)
        cont_ids = tokenizer.encode(continuation)
        seq = (prompt_ids + cont_ids)[-context:]
        with torch.no_grad():
            logits = model(torch.tensor([seq], device=device))[0]
        logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
        start = len(seq) - len(cont_ids)
        return sum(logp[start - 1 + i, t].item()
                   for i, t in enumerate(cont_ids)) / max(1, len(cont_ids))

    prova = score_questions(
        make_questions(seed=args.seed, per_kind=args.prova_per_kind),
        logprob)

    result = {
        "checkpoint": str(ckpt_path),
        "corpo": descricao,
        "steps_done": saved.get("steps_done"),
        "val_loss": round(val_loss, 4),
        "acaso": round(math.log(vocab_size), 4),
        "prova": prova,
        "params_total": saved.get("params_total") or sum(
            p.numel() for p in model.parameters()),
        "params_active": saved.get("params_active"),
        "seed": args.seed,
    }

    print(f"checkpoint: {ckpt_path}")
    print(f"corpo:       {descricao}")
    print(f"passos:      {saved.get('steps_done')}")
    print(f"params:      total {result['params_total']:,}"
          + (f" | ativos {result['params_active']:,}"
             if result["params_active"] else ""))
    print(f"val_loss:    {val_loss:.4f}  (acaso {math.log(vocab_size):.3f})")
    print(f"prova:       {prova['acertos']}/{prova['total']} "
          f"({prova['nota']:.0%}, p_chute={prova['p_chute']:.3f})")
    for kind, note in sorted(prova["por_tipo"].items()):
        print(f"  {kind}: {note:.0%}")

    if args.amostras:
        prompts = [
            "Usuário: Oi!\nMaria:",
            "Usuário: Quanto é 12 + 7?\nMaria:",
            "Maria:",
        ][:args.amostras]
        for prompt in prompts:
            ids_prompt = tokenizer.encode(prompt)
            window = torch.tensor(
                [ids_prompt[-context:]], device=device)
            with torch.no_grad():
                for _ in range(40):
                    nxt = int(model(window)[0, -1].argmax().item())
                    window = torch.cat(
                        [window, torch.tensor([[nxt]], device=device)],
                        dim=1)[:, -context:]
                    text = tokenizer.decode(window[0].tolist()[
                        len(ids_prompt[-context:]):])
                    if "\n" in text:
                        break
            print(f"\namostra [{prompt.splitlines()[-1] if prompt else 'Maria'}]:")
            print("  " + (prompt + text).replace("\n", " | ")[:300])

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\nresultado em {out}")


if __name__ == "__main__":
    main()
