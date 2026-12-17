"""SFT semântico da Maria: currículo grounded no transformer existente.

Carrega um checkpoint V4 (por padrão `data/checkpoint-dialogo.pt`) ou V5
(`checkpoint-v5*.pt`, detectado pela chave `spec`), treina em diálogos
gerados pelo agente semântico com máscara apenas nos turnos da Maria e
valida em molduras/conceitos reservados. A arquitetura neural não muda:
só os pesos do corpo são ajustados.

O checkpoint de saída pode ser o próprio de origem (gravação atômica com
backup `.bak` antes de sobrescrever). A saída padrão é
`data/checkpoint-semantico.pt` para V4 e `<nome>-semantico.pt` para V5.

Uso:
    py run_semantic.py [--passos 300] [--exemplos 3000]
    py run_semantic.py --checkpoint data/checkpoint-v5.pt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.semantic_benchmark import build_cases
from genoma_llm.semantic_curriculum import curriculum_examples
from genoma_llm.transformer_genome import develop
from run_v4 import build_model

SEMANTIC_OUTPUT = "data/checkpoint-semantico.pt"


def encode_with_mask(tokenizer: BPETokenizer, example: str
                     ) -> tuple[list[int], list[int]]:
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


def make_backup(path: str | Path) -> Path | None:
    """Copia um alvo existente com carimbo de tempo (rollback seguro)."""
    target = Path(path)
    if not target.is_file():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = target.with_name(f"{target.name}.bak-{stamp}")
    counter = 1
    while backup.exists():
        backup = target.with_name(f"{target.name}.bak-{stamp}-{counter}")
        counter += 1
    shutil.copy2(target, backup)
    return backup


def save_checkpoint_atomic(payload: dict, out: str | Path) -> Path | None:
    """Faz backup do alvo existente e salva o novo checkpoint de forma atômica."""
    import torch

    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = make_backup(target)
    temp = target.with_name(target.name + ".tmp")
    torch.save(payload, temp)
    temp.replace(target)
    return backup


def resolve_source(checkpoint: str | None, preset: str) -> Path:
    if checkpoint:
        source = Path(checkpoint)
    else:
        preferred = Path("data/checkpoint-dialogo.pt")
        source = preferred if preferred.is_file() else Path(
            f"data/checkpoint-{preset}.pt")
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint de origem não encontrado: {source}")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passos", type=int, default=300)
    parser.add_argument("--exemplos", type=int, default=3000)
    parser.add_argument("--validacao", type=int, default=None,
                        help="exemplos de validação (padrão: exemplos // 8)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--taxa", type=float, default=None,
                        help="lr opcional (padrão: lr do corpo / 2)")
    parser.add_argument("--preset", default="metade",
                        help="preset V4; ignorado se o checkpoint for V5")
    parser.add_argument("--checkpoint", default=None,
                        help="checkpoint de origem V4 ou V5 "
                             "(padrão: dialogo ou preset)")
    parser.add_argument("--saida", default=None,
                        help="checkpoint de saída (padrão: "
                             "checkpoint-semantico.pt para V4, "
                             "<nome>-semantico.pt para V5)")
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()

    try:
        source = resolve_source(args.checkpoint, args.preset)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.9, 0)
    saved = torch.load(source, map_location=device, weights_only=False)
    is_v5 = "spec" in saved
    tokenizer = BPETokenizer.load(
        Path(f"data/tokenizer-{saved['vocab_size']}.json"))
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
    if args.saida:
        out = Path(args.saida)
    elif is_v5:
        out = source.with_name(f"{source.stem}-semantico.pt")
    else:
        out = Path(SEMANTIC_OUTPUT)
    print(f"Maria carregada: {shape.describe()} | backend {device}"
          + (" | corpo V5" if is_v5 else ""))
    print(f"origem: {source} | saída: {out}")

    val_count = args.validacao if args.validacao is not None else max(
        32, args.exemplos // 8)
    reserved_turns = {
        turn for case in build_cases() for turn in case.turns
    }
    train_texts = curriculum_examples(
        split="train", count=args.exemplos, seed=args.seed,
        exclude_user_turns=reserved_turns)
    val_texts = curriculum_examples(
        split="val", count=val_count, seed=args.seed,
        exclude_user_turns=reserved_turns)
    overlap = set(train_texts) & set(val_texts)
    if overlap:
        parser.error(f"vazamento treino/validação: {len(overlap)} exemplos")
    # Embaralha o split de treino de forma reprodutível.
    random.Random(args.seed).shuffle(train_texts)

    train_items = [encode_with_mask(tokenizer, text) for text in train_texts]
    val_items = [encode_with_mask(tokenizer, text) for text in val_texts]
    total_tokens = sum(len(ids) for ids, _ in train_items)
    supervised = sum(
        sum(1 for label in labels if label != -100)
        for _, labels in train_items
    )
    print(
        f"currículo semântico: {len(train_texts)} conversas de treino, "
        f"{len(val_texts)} de validação, {total_tokens} tokens "
        f"({supervised} supervisionados)"
    )
    context = min(shape.context, 192)

    def val_loss() -> float:
        if not val_items:
            return float("nan")
        model.eval()
        losses = []
        with torch.no_grad():
            for start in range(0, len(val_items), args.batch):
                x, y = _collate(
                    val_items,
                    list(range(start, min(len(val_items),
                                           start + args.batch))),
                    context,
                )
                logits = model(x.to(device))
                losses.append(torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.to(device).view(-1), ignore_index=-100).item())
        model.train()
        return sum(losses) / len(losses)

    lr = args.taxa if args.taxa is not None else shape.learning_rate / 2
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(args.seed)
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
            lr_now = lr * (0.1 + 0.9 * 0.5 * (
                1 + math.cos(math.pi * progress)))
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
        if is_v5:
            logits, auxiliary = model(x, return_aux=True)
        else:
            logits, auxiliary = model(x), None
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1),
            ignore_index=-100)
        if auxiliary is not None:
            loss = loss + 0.01 * auxiliary
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        check_every = max(25, args.passos // 8)
        if step % check_every == 0 or step == args.passos:
            val = val_loss()
            if val == val and val < best_val:
                best_val = val
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
            print(
                f"  passo {step}/{args.passos} loss {loss.item():.3f} "
                f"validação {val:.3f} lr {lr_now:.2e}"
            )
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"melhor validação semântica: {best_val:.3f}")

    model.eval()

    def reply(prompt: str, max_new: int = 48) -> str:
        ids = tokenizer.encode(prompt)
        generated: list[int] = []
        for _ in range(max_new):
            window = torch.tensor(
                [(ids + generated)[-shape.context:]], device=device)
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
        "Usuário: O que é um mamífero?\nMaria:",
        "Usuário: O gato é um mamífero?\nMaria:",
        "Usuário: O pinguim voa?\nMaria:",
        "Usuário: Quanto é 4 mais 5?\nMaria:",
    ]:
        print("amostra:", (prompt + " " + reply(prompt)).replace("\n", " | "))

    core_keys = {"model", "optimizer", "spec", "semantic_passos",
                 "semantic_val_loss", "semantic_exemplos",
                 "semantic_validacao"}
    payload = {key: value for key, value in saved.items()
               if key not in core_keys}
    payload.update({
        "model": model.state_dict(),
        "genome": genome if genome is not None else saved.get("genome"),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_chars": saved.get("tokenizer_chars"),
        "steps_done": saved.get("steps_done", 0),
        "preset": saved.get("preset", args.preset),
        "origem": str(source),
        "semantic_passos": args.passos,
        "semantic_val_loss": best_val,
        "semantic_exemplos": args.exemplos,
        "semantic_validacao": val_count,
    })
    if is_v5:
        payload["spec"] = shape.to_dict()
    backup = save_checkpoint_atomic(payload, out)
    diary = {
        "exemplos": args.exemplos,
        "validacao": val_count,
        "passos": args.passos,
        "val_loss": best_val,
        "checkpoint_origem": str(source),
        "checkpoint_saida": str(out),
        "backup": str(backup) if backup else None,
        "seed": args.seed,
    }
    (out.parent / "diario-semantico.json").write_text(
        json.dumps(diary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if backup:
        print(f"backup do checkpoint anterior: {backup}")
    note = ("checkpoint de origem atualizado"
            if out.resolve() == source.resolve()
            else "checkpoint original intacto")
    print(f"checkpoint semântico salvo em {out} ({note})")


if __name__ == "__main__":
    main()
