"""Ensina a Maria a conversar: formato pergunta -> resposta curta.

Diagnóstico das sessões de experiência: ela escolhe bem entre duas
continuações (prova ~55%), mas gerando livre não responde — nunca viu
diálogo, só enciclopédia. Antes de aprender com a própria experiência,
precisa aprender a FORMA de responder. Este treino curto (SFT) usa
perguntas e respostas geradas por regra em formatos variados; a prova
de raciocínio continua intocada.

Uso: py run_dialogue.py [--passos 400]
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.experience import make_task
from genoma_llm.transformer_genome import develop
from run_v4 import build_model


def dialogue_text(rng: random.Random, count: int = 4000) -> str:
    lines = []
    for _ in range(count):
        task = make_task(rng, difficulty=rng.choice([0, 0, 1]))
        question = task.prompt.split("\n", 1)[0].strip()
        lines.append(f"Usuário: {question}\nMaria: {task.answer}")
    rng.shuffle(lines)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passos", type=int, default=400)
    parser.add_argument("--preset", default="metade")
    parser.add_argument("--checkpoint",
                        help="checkpoint de origem (padrão: preset)")
    parser.add_argument("--saida", default="data/checkpoint-dialogo.pt",
                        help="checkpoint de saída")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5, 0)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(
        f"data/checkpoint-{args.preset}.pt")
    saved = torch.load(ckpt_path, map_location=device, weights_only=False)
    if saved.get("preset") not in (None, args.preset):
        parser.error(
            f"o checkpoint pertence ao preset {saved['preset']!r}, "
            f"não {args.preset!r}"
        )
    genome = saved["genome"]
    tokenizer = BPETokenizer.load(Path(f"data/tokenizer-{saved['vocab_size']}.json"))
    budget = {"leve": 4096, "metade": 65536, "crescimento": 131072}[args.preset]
    shape = develop(genome, budget, tokenizer.vocab_size)
    model = build_model(shape, tokenizer.vocab_size).to(device)
    model.load_state_dict(saved["model"])
    print(f"Maria carregada: {shape.describe()} | backend {device}")

    rng = random.Random(args.seed)
    text = dialogue_text(rng)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"diálogo de treino: {len(ids)} tokens")
    gen = torch.Generator().manual_seed(args.seed)
    batch_size = 16
    context = min(shape.context, 128)

    def batch():
        starts = torch.randint(0, len(ids) - context - 1, (batch_size,),
                               generator=gen)
        x = torch.stack([ids[s:s + context] for s in starts])
        y = torch.stack([ids[s + 1:s + context + 1] for s in starts])
        return x.to(device), y.to(device)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=shape.learning_rate / 2, weight_decay=0.01)
    for step in range(1, args.passos + 1):
        x, y = batch()
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0:
            print(f"  passo {step}/{args.passos} loss {loss.item():.3f}")

    # Ela responde agora?
    model.eval()
    for prompt in ["Usuário: Problema: quanto é 4 mais 5?\nMaria:",
                   "Usuário: Problema: entre 3 e 8, qual é o maior?\nMaria:",
                   "Usuário: Problema: 2, 4, 6, qual é o próximo?\nMaria:"]:
        sample = tokenizer.encode(prompt)
        with torch.no_grad():
            for _ in range(12):
                window = torch.tensor([sample[-shape.context:]], device=device)
                nxt = model(window)[0, -1].argmax().item()
                sample.append(nxt)
        print("conversa:", tokenizer.decode(sample).replace("\n", " | "))

    out = Path(args.saida)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "genome": genome,
                "vocab_size": tokenizer.vocab_size,
                "tokenizer_chars": saved.get("tokenizer_chars"),
                "steps_done": saved.get("steps_done", 0),
                "preset": args.preset}, out)
    note = ("checkpoint de origem atualizado"
            if out.resolve() == ckpt_path.resolve()
            else "checkpoint original intacto")
    print(f"memória do diálogo salva em {out} ({note})")


if __name__ == "__main__":
    main()
