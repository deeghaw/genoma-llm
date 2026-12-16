import random
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.curriculum import (KINDS, exercise_kinds, make_exercises,
                                   make_exercise)


class CurriculumTests(unittest.TestCase):
    def test_make_exercises_is_deterministic_and_balanced(self):
        count = len(KINDS) * 2
        first = make_exercises(seed=99, count=count)
        second = make_exercises(seed=99, count=count)

        self.assertEqual(first, second)
        lines = first.strip().splitlines()
        self.assertEqual(len(lines), count)
        self.assertTrue(all("Resposta:" in line for line in lines))
        self.assertEqual(set(exercise_kinds()), set(KINDS))

    def test_each_kind_has_steps_and_answer(self):
        rng = random.Random(5)
        for kind in KINDS:
            with self.subTest(kind=kind):
                line = make_exercise(rng, kind)
                self.assertTrue(line)
                self.assertIn("Resposta:", line)
                self.assertRegex(line, r"Resposta: .+\.")

    def test_arithmetic_answers_are_correct(self):
        rng = random.Random(11)
        for _ in range(20):
            match = re.search(r"Exercício: (\d+) \+ (\d+) = \?.*Resposta: (\d+)\.$",
                              make_exercise(rng, "adicao_decomposicao"))
            self.assertIsNotNone(match)
            a, b, answer = map(int, match.groups())
            self.assertEqual(a + b, answer)

            match = re.search(r"Exercício: (\d+) - (\d+) = \?.*Resposta: (\d+)\.$",
                              make_exercise(rng, "subtracao_decomposicao"))
            self.assertIsNotNone(match)
            a, b, answer = map(int, match.groups())
            self.assertEqual(a - b, answer)

            match = re.search(r"Exercício: (\d+) x (\d+) = \?.*Resposta: (\d+)\.$",
                              make_exercise(rng, "multiplicacao_distributiva"))
            self.assertIsNotNone(match)
            a, b, answer = map(int, match.groups())
            self.assertEqual(a * b, answer)

            match = re.search(
                r"Exercício: quanto é (\d+) dividido por (\d+)\?.*Resposta: (\d+)\.$",
                make_exercise(rng, "divisao_verificacao"))
            self.assertIsNotNone(match)
            n, d, answer = map(int, match.groups())
            self.assertEqual(answer * d, n)

            match = re.search(
                r"Exercício: quanto é \((\d+) \+ (\d+)\) x (\d+)\?.*Resposta: (\d+)\.$",
                make_exercise(rng, "parenteses_ordem"))
            self.assertIsNotNone(match)
            a, b, c, answer = map(int, match.groups())
            self.assertEqual((a + b) * c, answer)

            match = re.search(r"quanto é 10% de (\d+)\?.*Resposta: (\d+)\.$",
                              make_exercise(rng, "porcentagem_simples"))
            self.assertIsNotNone(match)
            n, answer = map(int, match.groups())
            self.assertEqual(n // 10, answer)


if __name__ == "__main__":
    unittest.main()
