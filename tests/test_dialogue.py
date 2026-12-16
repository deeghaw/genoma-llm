import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.dialogue import (dialogue_examples, dialogue_text,
                                 starter_prompts)
from run_dialogue import encode_with_mask


class DialogueTests(unittest.TestCase):
    def test_examples_cover_conversation_skills(self):
        examples = dialogue_examples(random.Random(4), count=52)
        joined = "\n\n".join(examples)

        self.assertEqual(len(examples), 52)
        self.assertTrue(any(example.startswith("Maria:") for example in examples))
        self.assertIn("Usuário: Problema:", joined)
        self.assertIn("\nMaria: ", joined)
        self.assertTrue(any(example.count("Maria:") >= 2 for example in examples))
        self.assertTrue(any("O que você sabe fazer?" in example
                            or "O que você pode fazer?" in example
                            for example in examples))
        self.assertTrue(any("Qual é o seu nome?" in example
                            for example in examples))
        self.assertTrue(all(example.strip() for example in examples))

    def test_dialogue_text_is_deterministic_and_has_starters(self):
        first = dialogue_text(random.Random(1), count=5)
        second = dialogue_text(random.Random(1), count=5)

        self.assertEqual(first, second)
        self.assertIn("Usuário: Problema:", first)
        self.assertIn("\nMaria: ", first)
        self.assertTrue(starter_prompts())
        self.assertIn("Oi!", starter_prompts())

    def test_answer_mask_only_supervises_maria_turns(self):
        example = (
            "Usuário: Oi!\n"
            "Maria: Olá! Eu sou a Maria.\n"
            "Usuário: Tchau!\n"
            "Maria: Até logo!"
        )
        tokenizer = BPETokenizer.train((example + "\n") * 8, vocab_size=300)
        ids, labels = encode_with_mask(tokenizer, example)

        self.assertEqual(len(ids), len(labels))
        supervised = [token for token, label in zip(ids, labels) if label != -100]
        answer_ids = [token for token, label in zip(ids, labels) if label == token]
        self.assertTrue(answer_ids)
        self.assertEqual(supervised, answer_ids)
        supervised_text = tokenizer.decode(supervised)
        self.assertIn("Maria", supervised_text)
        self.assertIn("logo", supervised_text)
        self.assertNotIn("Usuário", supervised_text)
        self.assertNotIn("Tchau", supervised_text)


if __name__ == "__main__":
    unittest.main()
