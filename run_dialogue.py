"""Ensina a Maria a conversar: SFT em diálogos sintéticos.

O treino cobre iniciar conversa (a Maria puxando assunto), cumprimentar,
dizer o nome, explicar o que sabe fazer, manter alguns turnos, agradecer,
despedir-se e responder problemas em formato de diálogo. A perda é
calculada só nos turnos da Maria (os turnos do Usuário são máscara), com
validação em conversas reservadas. A prova de raciocínio continua
intocada.

Uso: py run_dialogue.py [--passos 400] [--exemplos 4000]
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.dialogue import dialogue_examples
from genoma_llm.dialogue import dialogue_text as _dialogue_text
from genoma_llm.transformer_genome import develop
from run_v4 import build_model


def dialogue_text(rng: random.Random, count: int = 4000) -> str:
    """Mantém o nome histórico usado nos testes e no currículo."""
    return _dialogue_text(rng, count)


def encode_with_mask(tokenizer: BPETokenizer, example: str) -> tuple[list[int], list[int]]:
    """Tokeniza uma conversa e marca só os tokens da Maria para a perda."""
    text = example.rstrip("\n") + "\n"
    ids = tokenizer.encode(text)
    labels = [-100] * len(ids)
    raw_lines = text.splitlines(keepends=True)
    spans: list[tuple[int, int]] = []
    offset = 0
    for line in raw_lines:
        line_start = offset
        line_bytes = line.encode("utf-8")
        offset += len(line_bytes)
        if line.startswith("Maria:"):
            # Depois de "Maria:" (o espaço/continuação já conta como resposta).
            spans.append((line_start + len(b"Maria:"), offset))
    token_start = 0
    for index, token in enumerate(ids):
        token_len = len(tokenizer.token_bytes(token))
        token_end = token_start + token_len
        for start, end in spans:
            if token_start >= start and token_end <= end:
                labels[index] = token
                break
        token_start = token_end
    return ids, labels


def _collate(items, indices, context, pad_id=0):
    import torch

    xs, ys = [], []
    for index in indices:
        ids, labels = items[index]
        ids = ids[:context]
        labels = labels[:context]
        xs.append(ids)
        ys.append(labels)
    max_len = max(len(seq) for seq in xs)
    x = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    y = torch.full((len(ys), max_len), -100, dtype=torch.long)
    for row, (seq, lab) in enumerate(zip(xs, ys)):
        x[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        y[row, :len(lab)] = torch.tensor(lab, dtype=torch.long)
    return x[:, :-1], y[:, 1:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passos", type=int, default=400)
    parser.add_argument("--exemplos", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--taxa", type=float, default=None,
                        help="lr opcional (padrão: lr do corpo / 2)")
    parser.add_argument("--preset", default="metade",
                        help="preset V4; ignorado se o checkpoint for V5")
    parser.add_argument("--checkpoint",
                        help="checkpoint de origem V4 ou V5 "
                             "(padrão: checkpoint-<preset>.pt)")
    parser.add_argument("--saida", default=None,
                        help="checkpoint de saída (padrão: checkpoint de origem)")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.9, 0)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(
        f"data/checkpoint-{args.preset}.pt")
    saved = torch.load(ckpt_path, map_location=device, weights_only=False)
    is_v5 = "spec" in saved
    tokenizer = BPETokenizer.load(Path(f"data/tokenizer-{saved['vocab_size']}.json"))
    if is_v5:
        from genoma_llm.organism import OrganismSpec
        from genoma_llm.organism_torch import OrganismV5
        shape = OrganismSpec.from_dict(saved["spec"])
        genome = saved.get("genome")
        model = OrganismV5(shape, seed=args.seed).to(device)
        model.load_state_dict(saved["model"])
    else:
        if saved.get("preset") not in (None, args.preset):
            parser.error(
                f"o checkpoint pertence ao preset {saved['preset']!r}, "
                f"não {args.preset!r}"
            )
        genome = saved["genome"]
        budget = {"leve": 4096, "metade": 65536,
                  "crescimento": 131072}[args.preset]
        shape = develop(genome, budget, tokenizer.vocab_size)
        model = build_model(shape, tokenizer.vocab_size).to(device)
        model.load_state_dict(saved["model"])
    print(f"Maria carregada: {shape.describe()} | backend {device}"
          + (" | corpo V5" if is_v5 else ""))

    rng = random.Random(args.seed)
    examples = dialogue_examples(rng, count=args.exemplos)
    rng.shuffle(examples)
    val_size = max(1, len(examples) // 10) if len(examples) >= 10 else 0
    val_texts = examples[:val_size]
    train_texts = examples[val_size:]
    train_items = [encode_with_mask(tokenizer, text) for text in train_texts]
    val_items = [encode_with_mask(tokenizer, text) for text in val_texts]
    total_tokens = sum(len(ids) for ids, _ in train_items)
    supervised = sum(sum(1 for label in labels if label != -100)
                     for _, labels in train_items)
    print(f"diálogo de treino: {len(train_texts)} conversas, "
          f"{total_tokens} tokens ({supervised} supervisionados), "
          f"validação {len(val_texts)}")
    context = min(shape.context, 192)

    def forward_loss(x, y):
        if is_v5:
            logits, aux = model(x, return_aux=True)
        else:
            logits, aux = model(x), None
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1),
            ignore_index=-100)
        if aux is not None:
            loss = loss + 0.01 * aux
        return loss

    def val_loss():
        if not val_items:
            return float("nan")
        model.eval()
        losses = []
        with torch.no_grad():
            for start in range(0, len(val_items), args.batch):
                x, y = _collate(val_items, list(range(start, min(
                    len(val_items), start + args.batch))), context)
                x, y = x.to(device), y.to(device)
                logits = model(x)
                losses.append(torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), y.view(-1),
                    ignore_index=-100).item())
        model.train()
        return sum(losses) / len(losses)

    lr = args.taxa if args.taxa is not None else shape.learning_rate / 2
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    order: list[int] = []
    cursor = 0
    best_val = float("inf")
    best_state = None
    warmup = max(1, min(30, args.passos // 10))
    model.train()
    for step in range(1, args.passos + 1):
        if args.passos <= 1:
            lr_now = lr
        elif step <= warmup:
            lr_now = lr * step / warmup
        else:
            progress = (step - warmup) / max(1, args.passos - warmup)
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        if cursor + args.batch > len(order):
            order = list(range(len(train_items)))
            rng.shuffle(order)
            cursor = 0
        batch_idx = order[cursor:cursor + args.batch]
        cursor += args.batch
        x, y = _collate(train_items, batch_idx, context)
        x, y = x.to(device), y.to(device)
        loss = forward_loss(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        check_every = max(25, args.passos // 8)
        if step % check_every == 0 or step == args.passos:
            val = val_loss()
            if val == val and val < best_val:
                best_val = val
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            print(f"  passo {step}/{args.passos} loss {loss.item():.3f} "
                  f"validação {val:.3f} lr {lr_now:.2e}")
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"melhor validação de diálogo: {best_val:.3f}")

    model.eval()

    def reply(prompt: str, max_new: int = 32) -> str:
        ids = tokenizer.encode(prompt)
        generated: list[int] = []
        for _ in range(max_new):
            window = torch.tensor([(ids + generated)[-shape.context:]],
                                  device=device)
            with torch.no_grad():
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

    for prompt in [
        "Maria:",
        "Usuário: Oi!\nMaria:",
        "Usuário: Qual é o seu nome?\nMaria:",
        "Usuário: O que você sabe fazer?\nMaria:",
        "Usuário: Quanto é 4 mais 5?\nMaria:",
        "Usuário: Problema: quanto é 4 mais 5?\nMaria:",
    ]:
        print("conversa:", (prompt + reply(prompt)).replace("\n", " | "))

    out = Path(args.saida) if args.saida else ckpt_path
    out.parent.mkdir(parents=True, exist_ok=True)
    core_keys = {"model", "optimizer", "spec", "dialogo_passos",
                 "dialogo_val_loss"}
    payload = {key: value for key, value in saved.items()
               if key not in core_keys}
    payload.update({
        "model": model.state_dict(),
        "genome": genome if genome is not None else saved.get("genome"),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_chars": saved.get("tokenizer_chars"),
        "steps_done": saved.get("steps_done", 0),
        "preset": saved.get("preset", args.preset),
        "origem": str(ckpt_path),
        "dialogo_passos": args.passos,
        "dialogo_val_loss": best_val,
    })
    if is_v5:
        payload["spec"] = shape.to_dict()
    temporary = out.with_name(out.name + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(out)
    finally:
        if temporary.exists():
            temporary.unlink()
    diary = {
        "exemplos": len(examples),
        "passos": args.passos,
        "val_loss": best_val,
        "checkpoint_origem": str(ckpt_path),
        "seed": args.seed,
    }
    (out.parent / "diario-dialogo.json").write_text(
        json.dumps(diary, ensure_ascii=False, indent=2), encoding="utf-8")
    note = ("checkpoint de origem atualizado"
            if out.resolve() == ckpt_path.resolve()
            else "checkpoint original intacto")
    print(f"memória do diálogo salva em {out} ({note})")


if __name__ == "__main__":
    main()
