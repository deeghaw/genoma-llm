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
    assert len(first) == 40
    assert {q.kind for q in first} == {
        "aritmetica", "sequencia", "comparacao", "silogismo"}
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
        "aritmetica", "sequencia", "comparacao", "silogismo"}


def test_tokenizer_retrain_rule():
    assert not should_retrain_tokenizer(200_000, 250_000)
    assert should_retrain_tokenizer(200_000, 300_001)
    assert not should_retrain_tokenizer(None, 184_019)
    assert should_retrain_tokenizer(None, 400_000)
