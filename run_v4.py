"""V4: treina o transformer do genoma no acervo forrageado da Wikipedia.

Uso:
    py run_forage.py --categoria Biologia --limite 50   (alimenta o acervo)
    py run_v4.py --preset leve                          (smoke test)
    py run_v4.py --preset metade                        (metade da máquina)

O corpus vem de data/wiki/ (cache local, fora do git). O tokenizer BPE
é treinado no próprio acervo e salvo em data/tokenizer.json.
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.transformer_genome import develop, random_genome
from genoma_llm.wiki_forager import WikiForager

PRESETS = {
    # vocab, orçamento KiB, passos, batch
    "leve": {"vocab": 2048, "budget_kib": 4096, "steps": 300, "batch": 16},
    "metade": {"vocab": 4096, "budget_kib": 65536, "steps": 3000, "batch": 32},
}


def build_model(shape, vocab_size):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(shape.d_model)
            self.attn = nn.MultiheadAttention(
                shape.d_model, shape.n_head, dropout=shape.dropout, batch_first=True
            )
            self.ln2 = nn.LayerNorm(shape.d_model)
            self.mlp = nn.Sequential(
                nn.Linear(shape.d_model, shape.ffn_dim),
                nn.GELU(),
                nn.Linear(shape.ffn_dim, shape.d_model),
                nn.Dropout(shape.dropout),
            )

        def forward(self, x):
            h = self.ln1(x)
            mask = torch.triu(
                torch.full((x.size(1), x.size(1)), float("-inf"), device=x.device),
                diagonal=1,
            )
            attn, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
            x = x + attn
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="leve")
    parser.add_argument("--cache", default="data/wiki")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    cfg = PRESETS[args.preset]

    forager = WikiForager(cache_dir=args.cache)
    text = forager.corpus_text()
    if len(text) < 20_000:
        print(f"acervo pequeno demais ({len(text)} caracteres, "
              f"{forager.read_count} artigos). Forrageia mais primeiro:")
        print("  py run_forage.py --categoria Biologia --limite 50")
        return
    print(f"acervo: {forager.read_count} artigos, {len(text)} caracteres")

    tok_path = Path(f"data/tokenizer-{cfg['vocab']}.json")
    if tok_path.exists():
        tokenizer = BPETokenizer.load(tok_path)
        print(f"tokenizer carregado: vocab {tokenizer.vocab_size}")
    else:
        print("treinando tokenizer BPE no acervo...")
        tokenizer = BPETokenizer.train(text, vocab_size=cfg["vocab"])
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(tok_path)
        print(f"tokenizer pronto: vocab {tokenizer.vocab_size}")

    ids = tokenizer.encode(text)
    print(f"corpus tokenizado: {len(ids)} tokens "
          f"({len(text) / max(1, len(ids)):.2f} caracteres/token)")

    rng = random.Random(args.seed)
    genome = random_genome(rng)
    shape = develop(genome, cfg["budget_kib"], tokenizer.vocab_size)
    print(f"genoma -> {shape.describe()}")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5, 0)
        print(f"backend: GPU {torch.cuda.get_device_name(0)} (metade da VRAM)")
    else:
        print("backend: CPU")
    torch.manual_seed(args.seed)

    split = int(len(ids) * 0.95)
    train_ids = torch.tensor(ids[:split], dtype=torch.long)
    val_ids = torch.tensor(ids[split:], dtype=torch.long)
    model = build_model(shape, tokenizer.vocab_size).to(device)
    print(f"parametros reais: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=shape.learning_rate,
                                  weight_decay=0.01)
    gen = torch.Generator().manual_seed(args.seed)

    def batch(data):
        starts = torch.randint(0, len(data) - shape.context - 1,
                               (cfg["batch"],), generator=gen)
        x = torch.stack([data[s:s + shape.context] for s in starts])
        y = torch.stack([data[s + 1:s + shape.context + 1] for s in starts])
        return x.to(device), y.to(device)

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
        if step % max(1, cfg["steps"] // 10) == 0:
            print(f"  passo {step}/{cfg['steps']} loss treino {loss.item():.3f} "
                  f"validacao {evaluate():.3f} ({time.time() - started:.0f}s)")

    model.eval()
    prompt = "A biologia é"
    sample_ids = tokenizer.encode(prompt)
    with torch.no_grad():
        for _ in range(120):
            window = torch.tensor([sample_ids[-shape.context:]], device=device)
            next_logits = model(window)[0, -1] / 0.8
            probs = torch.softmax(next_logits, dim=-1)
            sample_ids.append(torch.multinomial(probs, 1).item())
    print("\namostra:")
    print(tokenizer.decode(sample_ids))


if __name__ == "__main__":
    main()
