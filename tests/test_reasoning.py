import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.reasoning import (
    make_questions,
    score_questions,
    should_retrain_tokenizer,
)


def test_questions_are_deterministic_and_balanced():
    first = make_questions(seed=7, per_kind=10)
    assert first == make_questions(seed=7, per_kind=10)
    assert len(first) == 50
    assert {q.kind for q in first} == {
        "aritmetica", "sequencia", "comparacao", "silogismo", "duas_etapas"}
    assert all(q.correct != q.wrong for q in first)


def test_arithmetic_answers_are_right():
    for q in make_questions(seed=3, per_kind=30):
        if q.kind == "aritmetica":
            a, b = q.prompt.replace("Quanto é ", "").split(" + ")
            assert int(q.correct) == int(a) + int(b.split("?")[0])


def test_score_questions_with_oracle_and_anti_oracle():
    questions = make_questions(seed=7, per_kind=5)
    correct = {(q.prompt, q.correct) for q in questions}
    oracle = score_questions(
        questions, lambda p, c: 0.0 if (p, c) in correct else -1.0)
    assert oracle["nota"] == 1.0
    anti = score_questions(
        questions, lambda p, c: -1.0 if (p, c) in correct else 0.0)
    assert anti["nota"] == 0.0
    assert set(oracle["por_tipo"]) == {
        "aritmetica", "sequencia", "comparacao", "silogismo", "duas_etapas"}


def test_tokenizer_retrain_rule():
    assert not should_retrain_tokenizer(200_000, 250_000)
    assert should_retrain_tokenizer(200_000, 300_001)
    assert not should_retrain_tokenizer(None, 184_019)
    assert should_retrain_tokenizer(None, 400_000)


def test_p_chute_e_parada_antecipada():
    from genoma_llm.reasoning import should_early_stop
    questions = make_questions(seed=7, per_kind=20)
    correct = {(q.prompt, q.correct) for q in questions}
    oracle = score_questions(
        questions, lambda p, c: 0.0 if (p, c) in correct else -1.0)
    assert oracle["p_chute"] < 1e-20  # 80/80 não é chute
    assert should_early_stop(step=1700, best_step=1200, patience_steps=500)
    assert not should_early_stop(step=1500, best_step=1200, patience_steps=500)
    assert not should_early_stop(step=500, best_step=0, patience_steps=500)
