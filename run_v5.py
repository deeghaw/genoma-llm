"""V5: treina o organismo desenvolvido pelo genoma regulador.

Infraestrutura escalável em cima do pipeline V4 (mesmo acervo,
tokenizer, cache de tokens, prova de raciocínio):

  - BF16 autocast na GPU (--sem-amp desliga);
  - acumulação de gradientes (--accum) para batch efetivo maior que
    a VRAM permite;
  - estimativa de memória ANTES de alocar o modelo: imprime o
    orçamento e aborta se a estimativa passar de --vram-frac;
  - checkpoint completo: pesos + otimizador + genoma + spec + passos,
    com --resume que retoma exatamente de onde parou;
  - plasticidade: embeddings/cabeça podem ter lr diferente do corpo
    (gene 'plasticity' do genoma).

Uso:
    py run_v5.py --genome data/genome-v5.json --budget-mib 64 --steps 500
    py run_v5.py --genome data/genome-v5.json --resume data/checkpoint-v5.pt
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# Antes de qualquer import do torch: segmentos expandíveis reduzem
# a fragmentação que causa OOM falso no fim de sequências longas.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.cppn_v5 import cppn_seed_from_genome
from genoma_llm.corpus_cache import tokenize_corpus
from genoma_llm.generation import DEFAULT_STOP_STRINGS, generate
from genoma_llm.genome_v5 import GenomeV5
from genoma_llm.organism import (OrganismSpec, batch_for_context,
                                 develop_v5, estimate_training_bytes)
from genoma_llm.organism_torch import (OrganismV5, configure_trainable,
                                       freeze_old_experts,
                                       offload_moe_experts_to_cpu)
from genoma_llm.reasoning import make_questions, score_questions, \
    should_early_stop, should_retrain_tokenizer
from genoma_llm.wiki_forager import WikiForager


def build_optimizer(model, spec):
    """Dois grupos de lr: corpo na lr do genoma, tok/head na lr
    multiplicada pela plasticidade — a 'juventude' do organismo pode
    ser mais ou menos plástica que o corpo. Só parâmetros treináveis
    entram no otimizador (respeita o plano de módulos congelados)."""
    import torch
    embed_ids = {id(p) for p in list(model.tok.parameters())
                 + list(model.pos.parameters())
                 + list(model.head.parameters())}
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("nenhum parâmetro treinável no plano de módulos")
    body = [p for p in trainable if id(p) not in embed_ids]
    head_side = [p for p in trainable if id(p) in embed_ids]
    groups = []
    if body:
        groups.append({"params": body, "lr": spec.learning_rate,
                       "base_lr": spec.learning_rate})
    if head_side:
        groups.append({
            "params": head_side,
            "lr": spec.learning_rate * spec.embed_lr_mult,
            "base_lr": spec.learning_rate * spec.embed_lr_mult})
    return torch.optim.AdamW(groups, weight_decay=spec.weight_decay)


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genome", help="JSON do GenomeV5 "
                        "({'genes': {...}} ou lista)")
    parser.add_argument("--budget-mib", type=float, default=64.0,
                        help="orçamento de parâmetros em MiB (float32)")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--token-budget", type=int, default=16384,
                        help="tokens por micro-passo (batch*contexto)")
    parser.add_argument("--accum", type=int, default=1,
                        help="micro-passos acumulados por passo otimizador")
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cache", default="data/wiki")
    parser.add_argument("--checkpoint", default="data/checkpoint-v5.pt")
    parser.add_argument("--resume", action="store_true",
                        help="retoma pesos+otimizador+passos do checkpoint")
    parser.add_argument("--out", help="checkpoint de saída "
                        "(padrão: --checkpoint)")
    parser.add_argument("--vram-frac", type=float, default=0.9,
                        help="fatia máxima de VRAM estimada permitida")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="recomputa blocos no backward: menos VRAM "
                             "de ativação, ~15%% mais lento")
    parser.add_argument("--treinar-modulos", default=None,
                        help="lista separada por vírgula de módulos a "
                             "treinar (all,body,embeddings,tok,pos,head,"
                             "norms,attention,ffn,router,experts,"
                             "block:N,block:N-M ou glob)")
    parser.add_argument("--congelar-modulos", default=None,
                        help="lista de módulos a congelar (mesmos "
                             "seletores de --treinar-modulos)")
    parser.add_argument("--treinar-experts-novos", action="store_true",
                        help="em checkpoint crescido, treina só os "
                             "experts adicionados no crescimento")
    parser.add_argument("--offload-experts", action="store_true",
                        help="mantém experts MoE na CPU e traz só os "
                             "eleitos por token para a GPU")
    parser.add_argument("--cppn-init", action="store_true",
                        help="inicializa pesos 2-D+ pela CPPN V5 "
                             "derivada do genoma (init indireto)")
    parser.add_argument("--cppn-seed", type=int, default=None,
                        help="semente explícita da CPPN V5")
    parser.add_argument("--cppn-strength", type=float, default=1.0,
                        help="mistura CPPN [0..1], padrão 1.0")
    parser.add_argument("--sem-amp", action="store_true",
                        help="desliga BF16 autocast")
    parser.add_argument("--sem-prova", action="store_true")
    parser.add_argument("--novo", action="store_true",
                        help="ignora checkpoint existente")
    args = parser.parse_args()

    # ---- genoma -> fenótipo -------------------------------------------
    if args.genome:
        raw = json.loads(Path(args.genome).read_text(encoding="utf-8"))
        genome = GenomeV5.from_dict(raw.get("genome", raw))
    else:
        genome = GenomeV5.default()
    budget_bytes = int(args.budget_mib * 1024 * 1024)
    spec = develop_v5(genome, budget_bytes, args.vocab)
    print(f"genoma {genome.genome_id()} -> {spec.describe()}")

    # ---- dados ----------------------------------------------------------
    forager = WikiForager(cache_dir=args.cache)
    text = forager.corpus_text()
    if len(text) < 20_000:
        print(f"acervo pequeno demais ({len(text)} caracteres). "
              "Forrageia primeiro: py run_forage.py --categoria Biologia")
        return
    print(f"acervo: {forager.read_count} textos, {len(text)} caracteres")

    tok_path = Path(f"data/tokenizer-{args.vocab}.json")
    meta_path = Path(f"data/tokenizer-{args.vocab}.meta.json")
    trained_chars = (json.loads(meta_path.read_text()).get("corpus_chars")
                     if meta_path.exists() else None)
    if tok_path.exists() and not should_retrain_tokenizer(
            trained_chars, len(text)):
        tokenizer = BPETokenizer.load(tok_path)
    else:
        print("treinando tokenizer BPE no acervo...")
        tokenizer = BPETokenizer.train(text, vocab_size=args.vocab)
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(tok_path)
        meta_path.write_text(json.dumps({"corpus_chars": len(text)}))
        trained_chars = len(text)
    print(f"tokenizer: vocab {tokenizer.vocab_size}")

    ids = tokenize_corpus(
        text, tokenizer,
        cache_path=Path(f"data/corpus-tokens-{args.vocab}.pt"), log=print)
    split = int(len(ids) * 0.95)
    train_ids = ids[:split].clone()
    val_ids = ids[split:].clone()
    del ids

    # ---- dispositivo e estimativa de memória ----------------------------
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not args.sem_amp
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_frac, 0)
        free, total = torch.cuda.mem_get_info(0)
        vram = total / 2**30
    else:
        vram = 0.0
    print(f"backend: {device}" + (f" ({vram:.1f} GiB VRAM)" if vram else ""))

    ckpt_path = Path(args.checkpoint)
    out_path = Path(args.out) if args.out else ckpt_path
    saved = None
    # --resume com checkpoint que guarda 'spec' (ex.: organismo
    # crescido por run_grow.py): o corpo é o do checkpoint, não o que
    # o genoma desenvolveria hoje.
    if args.resume and ckpt_path.exists() and not args.novo:
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if saved.get("spec") and saved["spec"] != spec.to_dict():
            spec = OrganismSpec.from_dict(saved["spec"])
            print(f"corpo retomado do checkpoint: {spec.describe()}")

    est = estimate_training_bytes(spec, args.token_budget,
                                  grad_checkpoint=args.grad_checkpoint)
    if args.offload_experts:
        # experts ficam na CPU; a VRAM guarda só o corpo ativo/router
        expert_params = 0
        for index, moe in enumerate(spec.moe_mask):
            if not moe:
                continue
            expert = (2 * spec.d_model * spec.ffn_dim
                      + spec.ffn_dim + spec.d_model)
            expert_params += spec.n_experts * expert
        est["pesos"] = max(0, est["pesos"] - expert_params * 4)
        est["gradientes"] = max(0, est["gradientes"] - expert_params * 4)
        est["otimizador"] = max(0, est["otimizador"] - expert_params * 8)
        est["total"] = (est["pesos"] + est["gradientes"]
                        + est["otimizador"] + est["ativacoes"])
    est_total_gib = est["total"] / 2**30
    print(f"estimativa/step: pesos {est['pesos']/2**30:.2f} GiB | "
          f"grads {est['gradientes']/2**30:.2f} | AdamW "
          f"{est['otimizador']/2**30:.2f} | ativações~ "
          f"{est['ativacoes']/2**30:.2f} => ~{est_total_gib:.2f} GiB")
    if vram and est_total_gib > vram * args.vram_frac:
        print(f"ESTIMATIVA ({est_total_gib:.1f} GiB) PASSA DE "
              f"{args.vram_frac:.0%} da VRAM ({vram * args.vram_frac:.1f} GiB). "
              "Reduza --budget-mib, --token-budget ou --accum, ou suba "
              "--vram-frac.")
        return

    # ---- modelo ----------------------------------------------------------
    cppn_seed = args.cppn_seed
    if args.cppn_init and cppn_seed is None:
        cppn_seed = cppn_seed_from_genome(genome)
    torch.manual_seed(args.seed)
    model = OrganismV5(
        spec, seed=args.seed, grad_checkpoint=args.grad_checkpoint,
        cppn_seed=cppn_seed if (args.cppn_init or args.cppn_seed is not None)
        else None,
        cppn_strength=args.cppn_strength,
    ).to(device)
    real_params = model.num_params()
    print(f"parâmetros reais: {real_params:,} "
          f"(spec previa {spec.params_total:,}; "
          f"ativos/token {spec.params_active:,})")
    if cppn_seed is not None and (args.cppn_init
                                  or args.cppn_seed is not None):
        print(f"init CPPN V5: seed {cppn_seed}, força {args.cppn_strength:.2f}")

    # Offload antes de carregar o checkpoint: evita trazer todos os
    # experts para a GPU só para depois movê-los de volta à CPU.
    if args.offload_experts:
        moved = offload_moe_experts_to_cpu(model, enabled=True)
        print(f"offload CPU: {moved:,} experts mantidos na CPU "
              "(só os eleitos por token vão para a GPU)")

    steps_done = 0
    resumed_optimizer = None
    if args.resume and saved is not None:
        same_body = (saved.get("spec") == spec.to_dict()
                     or saved.get("genome_id") == genome.genome_id())
        if same_body and saved.get("vocab_size") == tokenizer.vocab_size:
            model.load_state_dict(saved["model"])
            if "optimizer" in saved:
                resumed_optimizer = saved["optimizer"]
            steps_done = saved.get("steps_done", 0)
            print(f"retomada: {steps_done} passos já estudados"
                  + (", otimizador incluído" if resumed_optimizer
                     else ", otimizador novo (corpo cresceu)"))
        else:
            print("checkpoint de outro genoma/vocab; começando do zero")
            saved = None
    elif ckpt_path.exists() and not args.novo:
        print("checkpoint existe mas --resume não foi passado; "
              "começando do zero (use --resume para continuar)")

    # ---- plano de módulos / offload / experts novos ----------------------
    if args.treinar_modulos or args.congelar_modulos:
        plan = configure_trainable(
            model, include=args.treinar_modulos,
            exclude=args.congelar_modulos)
        print(f"plano de módulos: {plan['trainable_params']:,} treináveis "
              f"({plan['trainable_tensors']} tensores), "
              f"{plan['frozen_params']:,} congelados")
    if args.treinar_experts_novos:
        growth = (saved or {}).get("growth") or {}
        raw_counts = (growth.get("old_experts_by_block")
                      or (saved or {}).get("old_experts_by_block") or {})
        old_counts = {int(k): int(v) for k, v in raw_counts.items()}
        if not old_counts:
            parser.error(
                "--treinar-experts-novos requer um checkpoint crescido "
                "com metadados de experts antigos (run_grow.py)")
        hooks = freeze_old_experts(model, old_counts)
        print(f"experts novos: gradiente dos antigos mascarado em "
              f"{hooks} tensores ({len(old_counts)} blocos)")

    optimizer = build_optimizer(model, spec)
    if resumed_optimizer is not None:
        saved_groups = resumed_optimizer.get("param_groups", [])
        same_groups = (
            len(saved_groups) == len(optimizer.param_groups)
            and all(
                len(saved_group.get("params", [])) == len(new_group["params"])
                for saved_group, new_group
                in zip(saved_groups, optimizer.param_groups)
            )
        )
        if same_groups:
            optimizer.load_state_dict(resumed_optimizer)
        else:
            print("otimizador novo (plano de módulos mudou o conjunto "
                  "de parâmetros treináveis)")
            resumed_optimizer = None
    elif args.resume and saved is not None:
        print("otimizador novo (corpo cresceu ou checkpoint sem estado)")

    # ---- batches ----------------------------------------------------------
    batch_size = batch_for_context(spec.context, args.token_budget)
    gen = torch.Generator().manual_seed(args.seed)

    def batch(data):
        starts = torch.randint(0, len(data) - spec.context - 1,
                               (batch_size,), generator=gen)
        x = torch.stack([data[s:s + spec.context] for s in starts])
        y = torch.stack([data[s + 1:s + spec.context + 1] for s in starts])
        return x.long().to(device), y.long().to(device)

    def forward_loss(x, y):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=amp):
            logits, aux = model(x, return_aux=True)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)).float(), y.view(-1))
            if aux is not None:
                loss = loss + 0.01 * aux
        return loss

    def evaluate():
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(10):
                x, y = batch(val_ids)
                logits = model(x)
                losses.append(torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)).float(),
                    y.view(-1)).item())
        model.train()
        return sum(losses) / len(losses)

    print(f"batch: {batch_size} x contexto {spec.context} "
          f"= {batch_size * spec.context} tokens/micro-passo, "
          f"accum {args.accum}")
    print(f"loss inicial (validação): {evaluate():.3f} "
          f"| acaso: {math.log(tokenizer.vocab_size):.3f}")

    # ---- treino -----------------------------------------------------------
    started = time.time()
    best_val = float("inf")
    best_state = None
    best_step = steps_done
    model.train()
    total_steps = args.steps
    tokens_seen = 0
    for step in range(1, total_steps + 1):
        frac = step / max(1, total_steps)
        cosine = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac))
        for group in optimizer.param_groups:
            group["lr"] = max(group["base_lr"] * cosine,
                              group["base_lr"] * 0.02)
        loss_acc = 0.0
        for micro in range(args.accum):
            x, y = batch(train_ids)
            loss = forward_loss(x, y) / args.accum
            loss.backward()
            loss_acc += loss.item()
            tokens_seen += x.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % max(1, total_steps // 30) == 0 or step == total_steps:
            val = evaluate()
            if val < best_val:
                best_val, best_step = val, steps_done + step
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            elapsed = time.time() - started
            print(f"  passo {step}/{total_steps} loss {loss_acc:.3f} "
                  f"val {val:.3f} | {tokens_seen/1e6:.1f}M tokens "
                  f"({tokens_seen/elapsed/1e3:.0f}k tok/s) "
                  f"VRAM {torch.cuda.memory_allocated()/2**30:.2f} GiB"
                  if device == "cuda" else
                  f"  passo {step}/{total_steps} loss {loss_acc:.3f} "
                  f"val {val:.3f}")
            if should_early_stop(step, best_step - steps_done,
                                 max(20, total_steps // 6)):
                print(f"  parada antecipada: validação não melhora "
                      f"desde o passo {best_step}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"melhor validação {best_val:.3f} no passo {best_step}")

    steps_done = best_step if best_state is not None else steps_done + total_steps

    # ---- checkpoint completo ----------------------------------------------
    payload = dict(saved) if saved is not None else {}
    payload.pop("optimizer", None)
    genome_dict = (saved.get("genome")
                   if saved is not None and saved.get("genome") is not None
                   else genome.to_dict())
    genome_id = (saved.get("genome_id")
                 if saved is not None and saved.get("genome") is not None
                 else genome.genome_id())
    payload.update({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "genome": genome_dict,
        "genome_id": genome_id,
        "spec": spec.to_dict(),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_chars": trained_chars,
        "steps_done": steps_done,
        "val_loss": best_val,
        "params_total": spec.params_total,
        "params_active": spec.params_active,
    })
    if cppn_seed is not None:
        payload["cppn_seed"] = cppn_seed
    if args.offload_experts:
        payload["expert_offload"] = True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(out_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"memória salva em {out_path} ({steps_done} passos acumulados)")

    # ---- prova de raciocínio ----------------------------------------------
    if not args.sem_prova:
        def logprob(prompt_text, continuation):
            prompt_ids = tokenizer.encode(prompt_text)
            cont_ids = tokenizer.encode(continuation)
            seq = (prompt_ids + cont_ids)[-spec.context:]
            with torch.no_grad():
                logits = model(torch.tensor([seq], device=device))[0]
            logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
            start = len(seq) - len(cont_ids)
            total = sum(logp[start - 1 + i, t].item()
                        for i, t in enumerate(cont_ids))
            return total / max(1, len(cont_ids))

        model.eval()
        prova_seed = random.Random().randint(0, 10**9)
        print(f"\nsemente da prova: {prova_seed}")
        result = score_questions(make_questions(seed=prova_seed,
                                                per_kind=40), logprob)
        print(f"prova de raciocínio: {result['acertos']}/{result['total']} "
              f"({result['nota']:.0%})")
        for kind, note in result["por_tipo"].items():
            print(f"  {kind}: {note:.0%}")

    # ---- amostra ------------------------------------------------------------
    model.eval()

    def sample(prompt, max_new=120, temperature=0.8,
               stop_strings=()):
        return generate(
            model, tokenizer, prompt, max_new_tokens=max_new,
            temperature=temperature, top_k=40, top_p=0.95,
            repetition_penalty=1.1, context=spec.context,
            stop_strings=stop_strings, device=device,
        )["text"]

    print("\namostra:")
    print(tokenizer.decode(tokenizer.encode("A biologia é"))
          + sample("A biologia é"))
    reply = sample("Usuário: Oi!\nMaria:", max_new=32, temperature=0.6,
                   stop_strings=DEFAULT_STOP_STRINGS)
    print(f"conversa: Usuário: Oi! | Maria:{reply}")


if __name__ == "__main__":
    main()
