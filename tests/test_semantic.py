import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from genoma_llm.semantic_agent import SemanticAgent
from genoma_llm.semantic_benchmark import (
    build_cases,
    evaluate_intents,
    run_agent_condition,
)
from genoma_llm.semantic_curriculum import curriculum_examples
from genoma_llm.semantic_text import fold


class SemanticUnderstandingTests(unittest.TestCase):
    def test_learns_novel_concept_inherits_and_corrects_episode(self):
        agent = SemanticAgent(use_fallback=False)
        agent.chat("Considere que o lumbo é um mamífero.")

        inherited = agent.chat("O lumbo tem pelo?")
        self.assertTrue(inherited.text.startswith("Sim,"))
        self.assertIn("pelo", fold(inherited.text))

        agent.chat("Na verdade, o lumbo é uma ave.")
        corrected = agent.chat("O lumbo tem pelo?")
        self.assertTrue(corrected.text.startswith("Não,"))
        self.assertIn("nao tem pelo", fold(corrected.text))

    def test_context_retains_user_name_across_turns(self):
        agent = SemanticAgent(use_fallback=False)
        agent.chat("Meu nome é Joana.")
        agent.chat("O pinguim voa?")

        answer = agent.chat("Qual é o meu nome?")
        self.assertIn("joana", fold(answer.text))

    def test_fallback_errors_are_not_silently_discarded(self):
        def broken_fallback(_prompt):
            raise RuntimeError("falha do modelo")

        agent = SemanticAgent(fallback_lm=broken_fallback)
        with self.assertRaisesRegex(RuntimeError, "falha do modelo"):
            agent.chat("Me conte uma curiosidade.")

    def test_reserved_benchmark_turns_are_excluded_from_sft_splits(self):
        reserved = {
            turn for case in build_cases() for turn in case.turns
        }
        reserved_folded = {fold(turn) for turn in reserved}
        train = curriculum_examples(
            "train", count=300, seed=17, exclude_user_turns=reserved)
        validation = curriculum_examples(
            "val", count=300, seed=17, exclude_user_turns=reserved)

        self.assertFalse(set(train) & set(validation))
        for example in train + validation:
            turns = [
                fold(line[len("Usuário:"):].strip())
                for line in example.splitlines()
                if line.startswith("Usuário:")
            ]
            self.assertTrue(reserved_folded.isdisjoint(turns), example)

    def test_held_out_semantic_benchmark_and_intents_meet_threshold(self):
        semantic = run_agent_condition(use_fallback=False)
        intents = evaluate_intents()

        self.assertGreaterEqual(semantic["accuracy"], 0.95)
        self.assertGreaterEqual(intents["acuracia"], 0.95)
        self.assertGreaterEqual(semantic["total"], 80)


if __name__ == "__main__":
    unittest.main()
