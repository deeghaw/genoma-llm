"""Crescimento do organismo V5: expande um checkpoint vivo.

Pega um checkpoint V5 (pesos + spec + passos), desenvolve um fenótipo
maior com grow_spec (mais blocos, mais experts, mais contexto),
transplanta os pesos compatíveis com inherit_weights e salva um
NOVO checkpoint — o original nunca é sobrescrito.

O genoma guardado continua sendo o do pai: o crescimento é uma
mutação fenotípica registrada em "grown_from", não uma mutação
genotípica. A próxima geração pode usar esse corpo como ponto de
partida para treinar de onde o pai parou.

Uso:
    py run_grow.py --checkpoint data/checkpoint-v5.pt \
        --add-layers 4 --add-experts 1 --out data/checkpoint-v5-grown.pt
    py run_v5.py --genome data/genome-v5.json --resume \
        --checkpoint data/checkpoint-v5-grown.pt --steps 500
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.genome_v5 import GenomeV5
from genoma_llm.organism import (grow_spec, inherit_weights, moeify_spec)
from genoma_llm.organism_torch import OrganismV5
from genoma_llm.organism import OrganismSpec


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--add-layers", type=int, default=0)
    parser.add_argument("--add-experts", type=int, default=0,
                        help="1 = dobra experts dos blocos MoE")
    parser.add_argument("--add-context", type=int, default=0,
                        help="soma tokens à janela (múltiplos de 128)")
    parser.add_argument("--moe-experts", type=int, default=0,
                        help="converte FFNs densas em MoE com N experts "
                             "(o corpo denso atual não tem experts)")
    parser.add_argument("--moe-topk", type=int, default=1,
                        help="experts ativos por token nos blocos MoE")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch

    ckpt_path = Path(args.checkpoint)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "spec" not in saved:
        print("checkpoint não tem 'spec' — só funciona com checkpoints V5")
        return
    spec_parent = OrganismSpec.from_dict(saved["spec"])
    spec_base = spec_parent
    if args.moe_experts:
        spec_base = moeify_spec(spec_parent, args.moe_experts,
                                top_k=args.moe_topk)
        print(f"após moeify: {spec_base.describe()}")
    spec_new = grow_spec(spec_base, add_layers=args.add_layers,
                         add_experts=args.add_experts,
                         add_context=args.add_context,
                         rng=__import__("random").Random(args.seed))
    print(f"pai:  {spec_parent.describe()}")
    print(f"filho: {spec_new.describe()}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    parent = OrganismV5(spec_parent, seed=0).to(device)
    parent.load_state_dict(saved["model"])
    child = OrganismV5(spec_new, seed=args.seed).to(device)
    copied = inherit_weights(parent, child)
    n_real = sum(p.numel() for p in child.parameters())
    print(f"pesos herdados: {len(copied)} chaves | "
          f"parâmetros reais do filho: {n_real:,} "
          f"(spec previa {spec_new.params_total:,})")
    if n_real != spec_new.params_total:
        print("AVISO: contagem real difere do spec — verifique o builder")

    old_experts_by_block: dict[int, int] = {}
    if args.moe_experts and spec_new.n_experts > 1:
        # a FFN densa herdada vira o expert 0; os demais nascem cópias
        # treináveis dele (o "novo" é o que pode divergir no treino)
        for index, moe in enumerate(spec_new.moe_mask):
            if moe:
                old_experts_by_block[index] = 1
    elif spec_parent.n_experts < spec_new.n_experts:
        for index, moe in enumerate(spec_parent.moe_mask):
            if moe:
                old_experts_by_block[index] = spec_parent.n_experts

    core_keys = {"model", "optimizer", "spec", "params_total",
                 "params_active", "grown_from", "parent_spec", "growth",
                 "old_experts_by_block"}
    payload = {key: value for key, value in saved.items()
               if key not in core_keys}
    payload.update({
        "model": {k: v.cpu() for k, v in child.state_dict().items()},
        "genome": saved.get("genome"),
        "genome_id": saved.get("genome_id"),
        "spec": spec_new.to_dict(),
        "vocab_size": saved.get("vocab_size"),
        "tokenizer_chars": saved.get("tokenizer_chars"),
        "steps_done": saved.get("steps_done", 0),
        "params_total": spec_new.params_total,
        "params_active": spec_new.params_active,
        "grown_from": str(ckpt_path),
        "parent_spec": spec_parent.to_dict(),
        "old_experts_by_block": old_experts_by_block,
        "growth": {"add_layers": args.add_layers,
                   "add_experts": args.add_experts,
                   "add_context": args.add_context,
                   "old_experts_by_block": old_experts_by_block},
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    print(f"filho salvo em {out} — treine com:")
    print(f"  py run_v5.py --genome data/genome-v5.json --resume "
          f"--checkpoint {out} --steps N")


if __name__ == "__main__":
    main()
