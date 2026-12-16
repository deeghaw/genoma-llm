"""V4: treina o transformer do genoma no acervo forrageado da Wikipedia.

Uso:
    py run_forage.py --categoria Biologia --limite 50   (alimenta o acervo)
    py run_curriculum.py                                (gera aula + diálogos)
    py run_v4.py --preset leve                          (smoke test)
    py run_v4.py --preset metade                        (metade da máquina)

O corpus vem de data/wiki/ (cache local, fora do git). O tokenizer BPE
é treinado no próprio acervo e salvo em data/tokenizer-<vocab>.json.
Currículo e diálogos sintéticos entram só no treino, misturados ao
acervo; a validação continua Wikipedia pura e a prova de raciocínio
continua intocada.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.bpe import BPETokenizer, token_id_map
from genoma_llm.corpus_cache import tokenize_corpus
from genoma_llm.reasoning import (make_questions, score_questions,
                                  should_early_stop, should_retrain_tokenizer)
from genoma_llm.transformer_genome import develop, random_genome
from genoma_llm.wiki_forager import WikiForager

PRESETS = {
    # vocab, orçamento KiB, passos, batch
    "leve": {"vocab": 2048, "budget_kib": 4096, "steps": 300, "batch": 16},
    "metade": {"vocab": 4096, "budget_kib": 65536, "steps": 3000, "batch": 32},
    "crescimento": {"vocab": 4096, "budget_kib": 131072, "steps": 6000, "batch": 32},
}


def build_model(shape, vocab_size):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(shape.d_model)
            self.qkv = nn.Linear(shape.d_model, 3 * shape.d_model)
            self.proj = nn.Linear(shape.d_model, shape.d_model)
            self.attn_dropout = nn.Dropout(shape.dropout)
            self.ln2 = nn.LayerNorm(shape.d_model)
            self.mlp = nn.Sequential(
                nn.Linear(shape.d_model, shape.ffn_dim),
                nn.GELU(),
                nn.Linear(shape.ffn_dim, shape.d_model),
                nn.Dropout(shape.dropout),
            )

        def forward(self, x):
            # SDPA (flash attention): nao materializa a matriz
            # contexto x contexto que explodia a VRAM em contexto 1024.
            batch, seq, dim = x.shape
            head_dim = dim // shape.n_head
            qkv = self.qkv(self.ln1(x)).view(batch, seq, 3, shape.n_head, head_dim)
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
            attn = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=shape.dropout if self.training else 0.0)
            attn = attn.transpose(1, 2).reshape(batch, seq, dim)
            x = x + self.attn_dropout(self.proj(attn))
            return x + self.mlp(self.ln2(x))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(vocab_size, shape.d_model)
            self.pos = nn.Embedding(shape.context, shape.d_model)
            self.blocks = nn.Sequential(*[Block() for _ in range(shape.n_layer)])
            self.ln = nn.LayerNorm(shape.d_model)
            self.head = nn.Linear(shape.d_model, vocab_size)

        def forward(self, idx):
            pos = torch.arange(idx.size(1), device=idx.device)
            x = self.tok(idx) + self.pos(pos)
            return self.head(self.ln(self.blocks(x)))

    return GPT()


def load_extra_training_ids(path: Path, tokenizer, corpus_chars: int,
                            fraction: float, label: str, enabled: bool = True):
    """Lê um arquivo didático (currículo/diálogo) e o repete até `fraction`."""
    import torch

    if not enabled or not path.exists():
        return torch.empty(0, dtype=torch.int32), 0
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return torch.empty(0, dtype=torch.int32), 0
    repetitions = max(1, int(corpus_chars * fraction / max(1, len(text))))
    from array import array

    encoded = array("I", tokenizer.encode(text))
    base = torch.frombuffer(encoded, dtype=torch.int32).clone()
    ids = base.repeat(repetitions) if repetitions > 1 else base
    print(f"{label} no treino: {len(text)} caracteres x{repetitions} "
          f"({len(ids)} tokens)")
    return ids, repetitions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="leve")
    parser.add_argument("--cache", default="data/wiki")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--novo", action="store_true",
                        help="começa do zero, ignorando o checkpoint salvo")
    parser.add_argument("--checkpoint",
                        help="checkpoint de entrada e saída (padrão: preset)")
    parser.add_argument("--manter-corpo", action="store_true",
                        help="continua o genoma guardado no checkpoint selecionado")
    parser.add_argument("--sem-prova", action="store_true",
                        help="pula a prova de raciocínio no fim")
    parser.add_argument("--sem-dialogo", action="store_true",
                        help="não mistura data/dialogo.txt no treino")
    parser.add_argument("--vram-frac", type=float, default=0.9,
                        help="fatia máxima de VRAM permitida")
    args = parser.parse_args()
    cfg = PRESETS[args.preset]
    if args.manter_corpo and args.novo:
        parser.error("--manter-corpo não pode ser combinado com --novo")

    forager = WikiForager(cache_dir=args.cache)
    text = forager.corpus_text()
    if len(text) < 20_000:
        print(f"acervo pequeno demais ({len(text)} caracteres, "
              f"{forager.read_count} artigos). Forrageia mais primeiro:")
        print("  py run_forage.py --categoria Biologia --limite 50")
        return
    print(f"acervo: {forager.read_count} textos, {len(text)} caracteres")

    tok_path = Path(f"data/tokenizer-{cfg['vocab']}.json")
    meta_path = Path(f"data/tokenizer-{cfg['vocab']}.meta.json")
    trained_chars = None
    if meta_path.exists():
        trained_chars = json.loads(meta_path.read_text()).get("corpus_chars")
    if tok_path.exists() and not should_retrain_tokenizer(trained_chars, len(text)):
        tokenizer = BPETokenizer.load(tok_path)
        print(f"tokenizer carregado: vocab {tokenizer.vocab_size}")
    else:
        if tok_path.exists():
            print("acervo cresceu: retreinando o tokenizer "
                  "(a memória será transplantada pelos tokens iguais)")
            # Guarda o tokenizer antigo: é a chave para transplantar
            # embedding/head do checkpoint para os ids novos.
            old_tok_path = tok_path.with_suffix(".old.json")
            old_tok_path.write_text(tok_path.read_text(encoding="utf-8"),
                                    encoding="utf-8")
        print("treinando tokenizer BPE no acervo...")
        tokenizer = BPETokenizer.train(text, vocab_size=cfg["vocab"])
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(tok_path)
        meta_path.write_text(json.dumps({"corpus_chars": len(text)}))
        trained_chars = len(text)
        print(f"tokenizer pronto: vocab {tokenizer.vocab_size}")

    ids = tokenize_corpus(
        text, tokenizer,
        cache_path=Path(f"data/corpus-tokens-{cfg['vocab']}.pt"),
        log=print,
    )
    aula_ids, aula_repeticoes = load_extra_training_ids(
        Path("data/curriculo.txt"), tokenizer, len(text), 0.05, "currículo")
    dialogo_ids, dialogo_repeticoes = load_extra_training_ids(
        Path("data/dialogo.txt"), tokenizer, len(text), 0.03, "diálogo",
        enabled=not args.sem_dialogo)
    print(f"corpus tokenizado: {len(ids)} tokens "
          f"({len(text) / max(1, len(ids)):.2f} caracteres/token)")

    import torch

    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(
        f"data/checkpoint-{args.preset}.pt")
    saved_checkpoint = None
    if ckpt_path.exists() and not args.novo:
        saved_checkpoint = torch.load(ckpt_path, map_location="cpu",
                                      weights_only=False)
    if args.manter_corpo and saved_checkpoint is None:
        parser.error(f"checkpoint não encontrado: {ckpt_path}")
    if saved_checkpoint is not None:
        saved_preset = saved_checkpoint.get("preset")
        if saved_preset is None and ckpt_path.name.startswith("checkpoint-"):
            candidate = ckpt_path.stem.removeprefix("checkpoint-")
            saved_preset = candidate if candidate in PRESETS else None
        if saved_preset is not None and saved_preset != args.preset:
            parser.error(
                f"o checkpoint pertence ao preset {saved_preset!r}, "
                f"não {args.preset!r}"
            )

    rng = random.Random(args.seed)
    genome_path = Path("data/genome-evoluido.json")
    if args.manter_corpo and saved_checkpoint is not None:
        genome = saved_checkpoint["genome"]
        print(f"genoma preservado do checkpoint {ckpt_path}")
    elif genome_path.exists() and not args.novo:
        genome = json.loads(genome_path.read_text(encoding="utf-8"))["genome"]
        print("genoma evoluído carregado de data/genome-evoluido.json")
    else:
        genome = random_genome(rng)
    if (saved_checkpoint is not None
            and saved_checkpoint.get("genome") != genome):
        print("AVISO: o genoma do checkpoint difere do genoma que será "
              "desenvolvido — a memória acumulada não será retomada. "
              "Use --manter-corpo para continuar o corpo que já estudou, "
              "ou ajuste data/genome-evoluido.json.")
    shape = develop(genome, cfg["budget_kib"], tokenizer.vocab_size)
    print(f"genoma -> {shape.describe()}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_frac, 0)
        print(f"backend: GPU {torch.cuda.get_device_name(0)} "
              f"({args.vram_frac:.0%} da VRAM)")
    else:
        print("backend: CPU")
    torch.manual_seed(args.seed)

    split = int(len(ids) * 0.95)
    extras = [part for part in (aula_ids, dialogo_ids) if part.numel()]
    if extras:
        train_ids = torch.cat([ids[:split], *extras])
    else:
        train_ids = ids[:split].clone()
    val_ids = ids[split:].clone()
    del ids
    model = build_model(shape, tokenizer.vocab_size).to(device)
    print(f"parametros reais: {sum(p.numel() for p in model.parameters()):,}")
    # Memória: a criatura não recomeça do zero a cada rodada. O
    # checkpoint (fora do git, em data/) guarda pesos, genoma e
    # quantos passos ela já estudou; só retoma se forma e tokenizer
    # forem os mesmos, senão avisa e começa limpa.
    steps_done = 0
    if saved_checkpoint is not None:
        saved = saved_checkpoint
        same_shape = (saved.get("genome") == genome
                      and saved.get("vocab_size") == tokenizer.vocab_size)
        if same_shape and saved.get("tokenizer_chars") == trained_chars:
            model.load_state_dict(saved["model"])
            steps_done = saved.get("steps_done", 0)
            print(f"memória retomada: ela já estudou {steps_done} passos "
                  f"antes; continua daí")
        elif same_shape and tok_path.with_suffix(".old.json").exists():
            # Tokenizer novo, ids novos — mas a Maria não esquece:
            # copia o corpo inteiro e transplanta embedding/head das
            # linhas cujo token tem os mesmos bytes nos dois BPEs.
            old_tok = BPETokenizer.load(tok_path.with_suffix(".old.json"))
            mapping = token_id_map(old_tok, tokenizer)
            state = saved["model"]
            with torch.no_grad():
                for key in ("tok.weight", "head.weight"):
                    fresh = model.state_dict()[key].clone()
                    for new_id, old_id in mapping.items():
                        fresh[new_id] = state[key][old_id]
                    state[key] = fresh
                fresh_bias = model.state_dict()["head.bias"].clone()
                for new_id, old_id in mapping.items():
                    fresh_bias[new_id] = state["head.bias"][old_id]
                state["head.bias"] = fresh_bias
            model.load_state_dict(state)
            steps_done = saved.get("steps_done", 0)
            print(f"memória transplantada pro tokenizer novo: "
                  f"{len(mapping)}/{tokenizer.vocab_size} tokens "
                  f"reconhecidos, {steps_done} passos de estudo preservados")
        else:
            print("checkpoint de outra forma/tokenizer ignorado; "
                  "começando do zero (use --novo para nem olhar)")
    optimizer = torch.optim.AdamW(model.parameters(), lr=shape.learning_rate,
                                  weight_decay=0.01)
    gen = torch.Generator().manual_seed(args.seed)

    batch_size = max(4, min(cfg["batch"], 16384 // shape.context))
    print(f"batch: {batch_size} (ajustado ao contexto {shape.context})")

    def batch(data):
        starts = torch.randint(0, len(data) - shape.context - 1,
                               (batch_size,), generator=gen)
        x = torch.stack([data[s:s + shape.context] for s in starts])
        y = torch.stack([data[s + 1:s + shape.context + 1] for s in starts])
        return x.long().to(device), y.long().to(device)

    def evaluate():
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(10):
                x, y = batch(val_ids)
                logits = model(x)
                losses.append(torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), y.view(-1)).item())
        model.train()
        return sum(losses) / len(losses)

    print(f"loss inicial (validacao): {evaluate():.3f} "
          f"| acaso: {math.log(tokenizer.vocab_size):.3f}")
    started = time.time()
    best_val = float("inf")
    best_state = None
    best_step = 0
    for step in range(1, cfg["steps"] + 1):
        lr_now = shape.learning_rate * 0.5 * (1 + math.cos(math.pi * step / cfg["steps"]))
        for group in optimizer.param_groups:
            group["lr"] = max(lr_now, shape.learning_rate * 0.05)
        x, y = batch(train_ids)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % max(1, cfg["steps"] // 30) == 0:
            val = evaluate()
            if val < best_val:
                best_val, best_step = val, step
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            print(f"  passo {step}/{cfg['steps']} loss treino {loss.item():.3f} "
                  f"validacao {val:.3f} ({time.time() - started:.0f}s)")
            if should_early_stop(step, best_step, cfg["steps"] // 6):
                print(f"  parada antecipada: validação não melhora desde "
                      f"o passo {best_step}; não vai decorar o acervo")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"melhor validacao {best_val:.3f} no passo {best_step}; "
              "memoria guarda esse estado (nao o sobreajustado)")

    steps_done += best_step if best_state is not None else cfg["steps"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "genome": genome,
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_chars": trained_chars,
        "steps_done": steps_done,
        "preset": args.preset,
        "val_loss": best_val if best_state is not None else None,
        "origem": str(ckpt_path) if saved_checkpoint is not None else "",
        "curriculo_repeticoes": aula_repeticoes,
        "dialogo_repeticoes": dialogo_repeticoes,
    }
    if saved_checkpoint is not None:
        for key in ("diario_experiencia", "experiencia_formato",
                    "dialogo_passos", "dialogo_val_loss"):
            if key in saved_checkpoint:
                payload[key] = saved_checkpoint[key]
    torch.save(payload, ckpt_path)
    print(f"memória salva em {ckpt_path} ({steps_done} passos acumulados)")

    if not args.sem_prova:
        def logprob(prompt_text, continuation):
            prompt_ids = tokenizer.encode(prompt_text)
            cont_ids = tokenizer.encode(continuation)
            ids_probe = (prompt_ids + cont_ids)[-shape.context:]
            with torch.no_grad():
                logits = model(torch.tensor([ids_probe], device=device))[0]
            logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
            start = len(ids_probe) - len(cont_ids)
            total = sum(logp[start - 1 + i, token].item()
                        for i, token in enumerate(cont_ids))
            return total / max(1, len(cont_ids))

        model.eval()
        prova_seed = random.Random().randint(0, 10**9)
        print(f"\nsemente da prova: {prova_seed} (nova a cada rodada)")
        result = score_questions(make_questions(seed=prova_seed, per_kind=40), logprob)
        print(f"\nprova de raciocínio: {result['acertos']}/{result['total']} "
              f"({result['nota']:.0%}; chute entre 2 = 50%, "
              f"p_chute={result['p_chute']:.3f})")
        for kind, note in result["por_tipo"].items():
            print(f"  {kind}: {note:.0%}")

    model.eval()

    def sample(prompt, max_new=120, temperature=0.8):
        sample_ids = tokenizer.encode(prompt)
        start = len(sample_ids)
        with torch.no_grad():
            for _ in range(max_new):
                window = torch.tensor([sample_ids[-shape.context:]], device=device)
                next_logits = model(window)[0, -1] / temperature
                probs = torch.softmax(next_logits, dim=-1)
                sample_ids.append(torch.multinomial(probs, 1).item())
        return tokenizer.decode(sample_ids[start:])

    print("\namostra:")
    print(tokenizer.decode(tokenizer.encode("A biologia é")) + sample("A biologia é"))
    if aula_ids.numel() or dialogo_ids.numel() or (ckpt_path.name == "checkpoint-dialogo.pt"):
        reply = sample("Usuário: Oi!\nMaria:", max_new=32, temperature=0.6)
        for marker in ("\nUsuário:", "\nMaria:"):
            if marker in reply:
                reply = reply.split(marker)[0]
        print(f"conversa: Usuário: Oi! | Maria:{reply}")


if __name__ == "__main__":
    main()
