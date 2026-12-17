"""Poda (apoptose) de experts ociosos de um organismo V5.

Mede a carga de roteamento no conjunto de validação, escolhe os experts
mais usados de cada bloco MoE e salva um NOVO checkpoint com o corpo
podado. O checkpoint de origem nunca é sobrescrito (use --out para
escolher outro destino; --forcar só é necessário para sobrescrever
explicitamente a origem).

Uso:
    py run_prune.py --checkpoint data/checkpoint-v5-moe16-ciclo.pt \
        --target-experts 8 --out data/checkpoint-v5-moe16-podado.pt
    py run_prune.py --checkpoint data/checkpoint-v5.pt --min-share 0.02
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.apoptosis import (
    collect_expert_loads,
    plan_expert_pruning,
    prune_experts_model,
)
from genoma_llm.organism import OrganismSpec, batch_for_context
from genoma_llm.organism_torch import OrganismV5


def _make_batches(val_ids, context: int, token_budget: int,
                  count: int, seed: int):
    import torch

    batch_size = batch_for_context(context, token_budget)
    gen = torch.Generator().manual_seed(seed)

    def batches():
        for _ in range(count):
            starts = torch.randint(
                0, len(val_ids) - context - 1, (batch_size,),
                generator=gen)
            x = torch.stack([val_ids[s:s + context] for s in starts])
            y = torch.stack([val_ids[s + 1:s + context + 1]
                             for s in starts])
            yield x.long(), y.long()

    return batches


def _evaluate_loss(model, batches_factory, device) -> float | None:
    import torch

    batches = batches_factory()
    losses = []
    model.eval()
    with torch.no_grad():
        for x, y in batches:
            logits = model(x.to(device))
            losses.append(torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)).float(),
                y.to(device).view(-1)).item())
    return sum(losses) / len(losses) if losses else None


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None,
                        help="checkpoint de saída (padrão: "
                             "<origem>-poda.pt; nunca sobrescreve a origem "
                             "sem --forcar)")
    parser.add_argument("--target-experts", type=int, default=None,
                        help="força o novo número uniforme de experts")
    parser.add_argument("--min-share", type=float, default=0.01,
                        help="carga mínima (fração do bloco) para manter "
                             "o expert; usado quando não há --target-experts")
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sem-avaliacao", action="store_true",
                        help="pula a comparação de validação antes/depois")
    parser.add_argument("--forcar", action="store_true",
                        help="permite sobrescrever o checkpoint de origem")
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.9, 0)

    ckpt_path = Path(args.checkpoint)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "spec" not in saved:
        print("checkpoint sem 'spec' — a poda só funciona em organismos V5")
        return
    spec = OrganismSpec.from_dict(saved["spec"])
    print(f"origem: {spec.describe()}")
    model = OrganismV5(spec, seed=0).to(device)
    model.load_state_dict(saved["model"])
    model.eval()

    cache_path = Path(f"data/corpus-tokens-{saved['vocab_size']}.pt")
    val_ids = None
    if cache_path.exists():
        ids = torch.load(cache_path, map_location="cpu", weights_only=True)
        split = int(len(ids) * 0.95)
        val_ids = ids[split:].clone()
        del ids
    else:
        print(f"aviso: cache {cache_path} não encontrado; "
              "usando carga uniforme para planejar a poda")

    loads: dict[int, list[float]] = {}
    batches_factory = None
    if val_ids is not None:
        batches_factory = _make_batches(
            val_ids, spec.context, args.token_budget,
            args.val_batches, args.seed)

        def id_batches():
            for x, _y in batches_factory():
                yield x

        loads = collect_expert_loads(model, id_batches(), device=device)

    new_spec, keep_by_block = plan_expert_pruning(
        spec, loads, target_experts=args.target_experts,
        min_share=args.min_share)
    if new_spec == spec:
        print("nenhuma apoptose necessária: o organismo já está no "
              "tamanho pedido (ou os experts estão todos ativos).")
        return
    print(f"poda: experts {spec.n_experts} -> {new_spec.n_experts} | "
          f"params {spec.params_total:,} -> {new_spec.params_total:,} "
          f"(ativos {spec.params_active:,} -> {new_spec.params_active:,})")
    for block, keep in sorted(keep_by_block.items()):
        print(f"  bloco {block}: mantém experts {keep}")

    val_before = None
    if batches_factory is not None and not args.sem_avaliacao:
        val_before = _evaluate_loss(model, batches_factory, device)

    model_cpu = model.cpu()
    pruned, new_spec = prune_experts_model(
        model_cpu, spec, keep_by_block, new_spec=new_spec)
    del model, model_cpu
    if device == "cuda":
        torch.cuda.empty_cache()

    val_after = None
    if batches_factory is not None and not args.sem_avaliacao:
        pruned_device = pruned.to(device)
        val_after = _evaluate_loss(pruned_device, batches_factory, device)
        pruned = pruned_device.cpu()
        del pruned_device
        print(f"validação: antes {val_before:.4f} -> depois {val_after:.4f} "
              f"(acaso {math.log(saved['vocab_size']):.3f})")

    out = (Path(args.out) if args.out
           else ckpt_path.with_name(ckpt_path.stem + "-poda.pt"))
    if out.resolve() == ckpt_path.resolve() and not args.forcar:
        print("recusado: --out aponta para o próprio checkpoint de origem; "
              "use outro nome ou --forcar")
        return
    core_keys = {"model", "optimizer", "spec", "params_total",
                 "params_active", "pruned_from", "prune",
                 "old_experts_by_block"}
    payload = {key: value for key, value in saved.items()
               if key not in core_keys}
    if isinstance(payload.get("growth"), dict):
        # a poda reordena os experts; metadados antigos de "experts
        # novos" não valem mais para este corpo
        growth = dict(payload["growth"])
        growth.pop("old_experts_by_block", None)
        payload["growth"] = growth
    payload.update({
        "model": {key: value.detach().cpu()
                  for key, value in pruned.state_dict().items()},
        "spec": new_spec.to_dict(),
        "params_total": new_spec.params_total,
        "params_active": new_spec.params_active,
        "pruned_from": str(ckpt_path),
        "prune": {
            "old_experts": spec.n_experts,
            "new_experts": new_spec.n_experts,
            "keep_by_block": {str(k): v for k, v in keep_by_block.items()},
            "loads": {str(k): [round(float(x), 6) for x in v]
                      for k, v in loads.items()},
            "val_loss_before": val_before,
            "val_loss_after": val_after,
            "min_share": args.min_share,
            "target_experts": args.target_experts,
        },
    })
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(out)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"organismo podado salvo em {out}")
    print(f"treine com: py run_v5.py --resume --checkpoint {out} "
          "--steps N")


if __name__ == "__main__":
    main()
