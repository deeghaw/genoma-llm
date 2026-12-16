import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.experience import (ENTRY_KINDS, KINDS, MAX_DIFFICULTY, Task,
                                   adapt_difficulty, extract_answer, few_shot,
                                   make_task, make_tasks, task_prompt,
                                   trace_text, verify)


class ExperienceTests(unittest.TestCase):
    def test_all_kinds_cover_difficulties_zero_to_four(self):
        rng = random.Random(3)
        for difficulty in range(MAX_DIFFICULTY + 1):
            with self.subTest(difficulty=difficulty):
                tasks = make_tasks(rng, difficulty, count=len(KINDS) * 2)
                expected = set(ENTRY_KINDS) if difficulty == 0 else set(KINDS)
                self.assertEqual(len(tasks), len(KINDS) * 2)
                self.assertEqual({task.kind for task in tasks}, expected)
                self.assertTrue(all(task.difficulty == difficulty for task in tasks))
                self.assertTrue(all(task.prompt.startswith("Problema: ") for task in tasks))
                self.assertTrue(all(task.answer for task in tasks))

    def test_verify_reads_answer_in_direct_and_dialogue_forms(self):
        task = Task("soma", "Problema: quanto é 2 mais 3?\nResposta:", "5", 0)
        self.assertTrue(verify(task, "5"))
        self.assertTrue(verify(task, "Resposta: 5."))
        self.assertTrue(verify(task, "Maria: 5"))
        self.assertFalse(verify(task, "6"))
        self.assertFalse(verify(task, ""))

        logic = Task("silogismo", "Problema: ...", "ave", 1)
        self.assertTrue(verify(logic, "É uma ave."))
        self.assertTrue(verify(logic, "ave."))
        self.assertFalse(verify(logic, "mamífero."))
        self.assertEqual(extract_answer("Resposta: 42"), "42")

    def test_prompt_formats_few_shot_and_adaptation(self):
        task = Task("soma", "Problema: quanto é 2 mais 3?\nResposta:", "5", 0)
        direct = task_prompt(task, "direto")
        dialogue = task_prompt(task, "dialogo")

        self.assertEqual(direct, "Problema: quanto é 2 mais 3?\nResposta:")
        self.assertIn("Usuário: Problema: quanto é 2 mais 3?", dialogue)
        self.assertTrue(dialogue.endswith("Maria:"))
        self.assertIn("Maria: 5", trace_text(task, "5", "dialogo"))
        self.assertIn("Resposta: 5", trace_text(task, "5", "direto"))
        self.assertIn("Usuário: Problema:", few_shot("dialogo"))
        self.assertIn("Resposta:", few_shot("direto"))
        with self.assertRaises(ValueError):
            few_shot("outro")

        self.assertEqual(adapt_difficulty(0, 0.8), 1)
        self.assertEqual(adapt_difficulty(0, 0.1), 0)
        self.assertEqual(adapt_difficulty(MAX_DIFFICULTY, 0.9), MAX_DIFFICULTY)
        self.assertEqual(adapt_difficulty(2, 0.9), 3)
        self.assertEqual(adapt_difficulty(2, 0.1), 1)

    def test_make_task_is_deterministic_for_seed(self):
        first = make_task(random.Random(9), difficulty=2)
        second = make_task(random.Random(9), difficulty=2)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
