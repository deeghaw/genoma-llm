"""A Maria aprende com a própria experiência.

Loop STaR: ela tenta problemas novos (várias tentativas por problema, com
temperatura), um verificador confere a resposta final, e as resoluções que
ela mesma acertou viram treino. A dificuldade se adapta à taxa de acerto
(0 a 4), os tipos de problema são equilibrados e as vitórias antigas
entram num replay buffer para não esquecer o que já aprendeu.

O formato padrão é diálogo ("Usuário: Problema: ... / Maria: ..."), o
mesmo do chat; `--formato direto` usa "Problema: ... / Resposta: ...".
O checkpoint de origem é atualizado recursivamente; `--saida` permite
escolher explicitamente outro destino.

Uso: py run_experience.py [--rodadas 5] [--problemas 40] [--tentativas 8]
"""
import argparse
import json
import random
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.experience import (adapt_difficulty, few_shot, make_tasks,
                                   task_prompt, verify)
from genoma_llm.reasoning import make_questions, score_questions
from genoma_llm.transformer_genome import develop
from run_v4 import build_model


def train_on_traces(model, tokenizer, traces, shape, device, rng,
                    updates: int = 30, batch_size: int = 4):
    """Treina em mini-lotes das próprias resoluções verificadas."""
    import torch

    sequences = []
    for text in traces:
        ids = tokenizer.encode(text)[:shape.context]
        if len(ids) >= 2:
            sequences.append(ids)
    if not sequences:
        return None
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=shape.learning_rate / 10,
                                  weight_decay=0.01)
    last_loss = None
    for _ in range(updates):
        batch = [sequences[rng.randrange(len(sequences))]
                 for _ in range(min(batch_size, len(sequences)))]
        max_len = max(len(seq) for seq in batch)
        x = torch.zeros((len(batch), max_len - 1), dtype=torch.long,
                        device=device)
        y = torch.full((len(batch), max_len - 1), -100, dtype=torch.long,
                       device=device)
        for row, seq in enumerate(batch):
            x[row, :len(seq) - 1] = torch.tensor(seq[:-1], device=device)
            y[row, :len(seq) - 1] = torch.tensor(seq[1:], device=device)
        if hasattr(model, "spec"):
            logits, auxiliary = model(x, return_aux=True)
        else:
            logits, auxiliary = model(x), None
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        if auxiliary is not None:
            loss = loss + 0.01 * auxiliary
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = loss.item()
    return last_loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rodadas", type=int, default=5)
    parser.add_argument("--problemas", type=int, default=40)
    parser.add_argument("--tentativas", type=int, default=8)
    parser.add_argument("--max-novos", type=int, default=20,
                        help="máximo de tokens gerados por tentativa")
    parser.add_argument("--atualizacoes", type=int, default=30,
                        help="passos de treino por rodada")
    parser.add_argument("--formato", choices=("dialogo", "direto"),
                        default="dialogo")
    parser.add_argument("--preset", default="metade",
                        help="preset V4; ignorado se o checkpoint for V5")
    parser.add_argument("--checkpoint",
                        help="checkpoint de origem V4 ou V5 "
                             "(padrão: checkpoint-<preset>.pt)")
    parser.add_argument("--saida", default=None,
                        help="checkpoint de saída (padrão: checkpoint de origem)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.9, 0)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(
        f"data/checkpoint-{args.preset}.pt")
    saved = torch.load(ckpt_path, map_location=device, weights_only=False)
    is_v5 = "spec" in saved
    tok_path = Path(f"data/tokenizer-{saved['vocab_size']}.json")
    tokenizer = BPETokenizer.load(tok_path)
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
    print(f"Maria carregada: {shape.describe()} | backend {device} | "
          f"formação {args.formato}" + (" | corpo V5" if is_v5 else ""))

    def probe(label, probe_seed):
        model.eval()

        def logprob(prompt_text, continuation):
            prompt_ids = tokenizer.encode(prompt_text)
            cont_ids = tokenizer.encode(continuation)
            ids = (prompt_ids + cont_ids)[-shape.context:]
            with torch.no_grad():
                logits = model(torch.tensor([ids], device=device))[0]
            logp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
            start = len(ids) - len(cont_ids)
            total = sum(logp[start - 1 + i, token].item()
                        for i, token in enumerate(cont_ids))
            return total / max(1, len(cont_ids))

        result = score_questions(make_questions(seed=probe_seed, per_kind=40),
                                 logprob)
        print(f"prova {label}: {result['acertos']}/{result['total']} "
              f"({result['nota']:.0%}, p_chute={result['p_chute']:.3f}, "
              f"semente {probe_seed})")
        for kind, note in result["por_tipo"].items():
            print(f"  {kind}: {note:.0%}")
        return result

    probe_seed = random.Random().randint(0, 10**9)
    probe("antes da experiência", probe_seed)
    rng = random.Random(args.seed)
    difficulty = 0
    diary = []
    replay: deque[str] = deque(maxlen=240)
    for round_no in range(1, args.rodadas + 1):
        tasks = make_tasks(rng, difficulty, args.problemas)
        traces: list[str] = []
        solved = 0
        by_kind: dict[str, list[int]] = {}
        model.eval()
        for task in tasks:
            by_kind.setdefault(task.kind, [0, 0])[1] += 1
            prompt_prefix = few_shot(args.formato) + task_prompt(
                task, args.formato)
            prompt_ids = tokenizer.encode(prompt_prefix)
            prompt_ids = prompt_ids[-max(1, shape.context - args.max_novos - 1):]
            batch = torch.tensor([prompt_ids] * args.tentativas,
                                 device=device)
            with torch.no_grad():
                for _ in range(args.max_novos):
                    logits = model(batch[:, -shape.context:])[:, -1] / 0.9
                    probs = torch.softmax(logits, dim=-1)
                    nxt = torch.multinomial(probs, 1)
                    batch = torch.cat([batch, nxt], dim=1)
            found = None
            for row in batch.tolist():
                attempt = tokenizer.decode(row[len(prompt_ids):])
                if verify(task, attempt):
                    answer_line = attempt.strip().split("\n")[0].strip()
                    found = prompt_prefix + " " + answer_line + "\n"
                    break
            if found:
                solved += 1
                by_kind[task.kind][0] += 1
                traces.append(found)
        rate = solved / max(1, len(tasks))
        kind_summary = ", ".join(
            f"{kind} {hits}/{total}"
            for kind, (hits, total) in sorted(by_kind.items())
        )
        print(f"rodada {round_no}: dificuldade {difficulty}, resolveu "
              f"{solved}/{len(tasks)} ({rate:.0%}) com as próprias tentativas")
        print(f"  por tipo: {kind_summary}")
        diary.append({
            "rodada": round_no,
            "dificuldade": difficulty,
            "resolvidos": solved,
            "total": len(tasks),
            "por_tipo": {kind: f"{hits}/{total}" for kind, (hits, total)
                         in sorted(by_kind.items())},
            "formato": args.formato,
        })
        difficulty = adapt_difficulty(difficulty, rate)
        if not traces:
            print("  nenhuma resolução própria para treinar; segue tentando")
            continue
        replay_sample = list(replay)[-80:]
        training = traces + replay_sample
        last_loss = train_on_traces(
            model, tokenizer, training, shape, device, rng,
            updates=args.atualizacoes,
            batch_size=max(2, min(8, len(training))))
        replay.extend(traces)
        diary[-1]["loss"] = last_loss
        diary[-1]["replay"] = len(replay)
        print(f"  treinou em {len(training)} resoluções próprias "
              f"(lote de {len(traces)} novas + {len(replay_sample)} do replay; "
              f"loss final {last_loss:.3f})")

    probe("depois da experiência", probe_seed)
    out = Path(args.saida) if args.saida else ckpt_path
    out.parent.mkdir(parents=True, exist_ok=True)
    core_keys = {"model", "optimizer", "spec", "experiencia_formato",
                 "diario_experiencia"}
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
        "experiencia_formato": args.formato,
        "diario_experiencia": diary,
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
    (out.parent / "diario-experiencia.json").write_text(
        json.dumps(diary, ensure_ascii=False, indent=2), encoding="utf-8")
    note = ("checkpoint de origem atualizado"
            if out.resolve() == ckpt_path.resolve()
            else "checkpoint original intacto")
    print(f"memória da experiência salva em {out} ({note})")


if __name__ == "__main__":
    main()
