"""Online fine-tuning helpers for the active V4/V5 classroom checkpoint."""
from __future__ import annotations


def checkpoint_version(payload: dict) -> str:
    if not isinstance(payload, dict):
        raise ValueError("O checkpoint precisa ser um objeto.")
    if "spec" in payload:
        return "v5"
    if "genome" in payload and "vocab_size" in payload:
        return "v4"
    raise ValueError("Não foi possível identificar a versão do checkpoint.")


def train_on_lessons(model, tokenizer, texts: list[str], *, version: str,
                     context: int, device: str, learning_rate: float,
                     weight_decay: float, embed_lr_mult: float = 1.0,
                     steps: int = 4) -> dict:
    import torch

    if version not in {"v4", "v5"}:
        raise ValueError("Versão de modelo inválida para o treino da aula.")
    if not texts:
        raise ValueError("Não há material aprovado para incorporar ao modelo.")
    if (context < 2 or not 1e-8 <= learning_rate <= 1e-2
            or not 0 <= weight_decay <= 1 or not 0.1 <= embed_lr_mult <= 10
            or not 1 <= steps <= 32):
        raise ValueError("Parâmetros inválidos para o treino da aula.")

    window = min(context, 256)
    datasets = []
    for text in texts:
        ids = tokenizer.encode(text)
        chunks = [
            ids[offset:offset + window]
            for offset in range(0, len(ids) - 1, window - 1)
            if len(ids[offset:offset + window]) >= 2
        ]
        if chunks:
            datasets.append(chunks)
    if not datasets:
        raise ValueError("O material aprovado não gerou sequências treináveis.")

    if version == "v5":
        embed_ids = {
            id(parameter)
            for module in (model.tok, model.pos, model.head)
            for parameter in module.parameters()
        }
        body = [
            parameter for parameter in model.parameters()
            if id(parameter) not in embed_ids
        ]
        head_side = [
            parameter for parameter in model.parameters()
            if id(parameter) in embed_ids
        ]
        groups = []
        if body:
            groups.append({"params": body, "lr": learning_rate})
        if head_side:
            groups.append({
                "params": head_side,
                "lr": learning_rate * embed_lr_mult,
            })
        optimizer = torch.optim.AdamW(
            groups, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate,
            weight_decay=weight_decay)

    model.train()
    losses = []
    try:
        for step in range(steps):
            chunks = datasets[step % len(datasets)]
            chunk = chunks[(step // len(datasets)) % len(chunks)]
            tokens = torch.tensor([chunk], dtype=torch.long, device=device)
            inputs, targets = tokens[:, :-1], tokens[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            if version == "v5":
                logits, auxiliary = model(inputs, return_aux=True)
            else:
                logits = model(inputs)
                auxiliary = None
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
            )
            if auxiliary is not None:
                loss = loss + 0.01 * auxiliary
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.detach().item())
    finally:
        model.eval()

    return {"steps": len(losses), "loss": sum(losses) / len(losses)}
