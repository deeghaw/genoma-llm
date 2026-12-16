"""A Maria aprende com a própria experiência.

Loop STaR: ela tenta problemas novos (várias tentativas por problema,
com temperatura), um verificador confere a resposta final, e as
resoluções que ela mesma acertou viram treino. A dificuldade se adapta
à taxa de acerto. O checkpoint de origem não é sobrescrito: o
resultado vai para data/checkpoint-experiencia.pt.

Uso: py run_experience.py [--rodadas 5] [--problemas 40] [--tentativas 8]
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.experience import FEW_SHOT, adapt_difficulty, make_task, verify
from genoma_llm.reasoning import make_questions, score_questions
from genoma_llm.transformer_genome import develop
sys.path.insert(0, str(Path(__file__).parent))
from run_v4 import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rodadas", type=int, default=5)
    parser.add_argument("--problemas", type=int, default=40)
    parser.add_argument("--tentativas", type=int, default=8)
    parser.add_argument("--preset", default="metade")
    parser.add_argument("--checkpoint",
                        help="checkpoint de origem (padrão: preset)")
    parser.add_argument("--saida", default="data/checkpoint-experiencia.pt",
                        help="checkpoint de saída")
    parser.add_argument("--seed", type=int, default=7)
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
    tok_path = Path(f"data/tokenizer-{saved['vocab_size']}.json")
    tokenizer = BPETokenizer.load(tok_path)
    budget = {"leve": 4096, "metade": 65536, "crescimento": 131072}[args.preset]
    shape = develop(genome, budget, tokenizer.vocab_size)
    model = build_model(shape, tokenizer.vocab_size).to(device)
    model.load_state_dict(saved["model"])
    print(f"Maria carregada: {shape.describe()} | backend {device}")

    def probe(label):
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
        seed = random.Random().randint(0, 10**9)
        result = score_questions(make_questions(seed=seed, per_kind=40), logprob)
        print(f"prova {label}: {result['acertos']}/{result['total']} "
              f"({result['nota']:.0%}, p_chute={result['p_chute']:.3f}, "
              f"semente {seed})")
        for kind, note in result["por_tipo"].items():
            print(f"  {kind}: {note:.0%}")
        return result

    probe("antes da experiência")
    rng = random.Random(args.seed)
    difficulty = 0
    diary = []
    for round_no in range(1, args.rodadas + 1):
        tasks = [make_task(rng, difficulty) for _ in range(args.problemas)]
        traces: list[str] = []
        solved = 0
        model.eval()
        for task in tasks:
            prompt_ids = tokenizer.encode(FEW_SHOT + task.prompt)
            batch = torch.tensor([prompt_ids] * args.tentativas,
                                 device=device)
            with torch.no_grad():
                for _ in range(48):
                    logits = model(batch[:, -shape.context:])[:, -1] / 0.9
                    probs = torch.softmax(logits, dim=-1)
                    nxt = torch.multinomial(probs, 1)
                    batch = torch.cat([batch, nxt], dim=1)
            found = None
            for row in batch.tolist():
                attempt = tokenizer.decode(row[len(prompt_ids):])
                if verify(task, attempt):
                    found = FEW_SHOT + task.prompt + attempt.split("\n")[0] + "\n"
                    break
            if found:
                solved += 1
                traces.append(found)
        if round_no == 1:
            print("  exemplos de tentativas dela:")
            for task in tasks[:3]:
                print(f"    {task.prompt!r} esperado {task.answer}")
        rate = solved / max(1, len(tasks))
        print(f"rodada {round_no}: dificuldade {difficulty}, resolveu "
              f"{solved}/{len(tasks)} ({rate:.0%}) com as próprias tentativas")
        diary.append({"rodada": round_no, "dificuldade": difficulty,
                      "resolvidos": solved, "total": len(tasks)})
        difficulty = adapt_difficulty(difficulty, rate)
        if not traces:
            print("  nenhuma resolução própria para treinar; segue tentando")
            continue
        # Treina só no que ela mesma acertou (replay das próprias vitórias).
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=shape.learning_rate / 10,
                                      weight_decay=0.01)
        sequences = [tokenizer.encode(t) for t in traces]
        for step in range(20):
            seq = sequences[step % len(sequences)]
            x = torch.tensor([seq[:-1]], device=device)
            y = torch.tensor([seq[1:]], device=device)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(f"  treinou em {len(traces)} resoluções próprias "
              f"(loss final {loss.item():.3f})")

    probe("depois da experiência")
    out = Path(args.saida)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "genome": genome,
                "vocab_size": tokenizer.vocab_size,
                "tokenizer_chars": saved.get("tokenizer_chars"),
                "steps_done": saved.get("steps_done", 0),
                "preset": args.preset,
                "diario_experiencia": diary}, out)
    Path("data/diario-experiencia.json").write_text(
        json.dumps(diary, ensure_ascii=False, indent=2), encoding="utf-8")
    note = ("checkpoint de origem atualizado"
            if out.resolve() == ckpt_path.resolve()
            else "checkpoint original intacto")
    print(f"memória da experiência salva em {out} ({note})")


if __name__ == "__main__":
    main()
